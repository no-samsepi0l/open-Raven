"""Fast local optical OCR reader (RapidOCR PP-OCRv6 ONNX, free offline) for micro-text, signs, and reflections."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import threading
from typing import Any

from PIL import Image, ImageOps

from backend.tools.image_utils import crop_bbox_for_zoom

logger = logging.getLogger(__name__)

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    from rapidocr import RapidOCR
except Exception:  # pragma: no cover
    RapidOCR = None  # type: ignore[assignment]


def is_local_ocr_available() -> bool:
    """True if RapidOCR (ONNX) + NumPy are installed and not disabled via environment variable."""
    if os.environ.get("OPEN_RAVEN_DISABLE_OCR", "0") == "1":
        return False
    return RapidOCR is not None and np is not None


class _LocalOcrEngine:
    """Thread-safe lazy singleton for RapidOCR (PP-OCRv6 ONNX CPU)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._engine: Any | None = None

    def _ensure_engine(self) -> Any | None:
        if os.environ.get("OPEN_RAVEN_DISABLE_OCR", "0") == "1":
            return None
        if self._loaded:
            return self._engine
        with self._lock:
            if self._loaded:
                return self._engine
            self._loaded = True
            if RapidOCR is None or np is None:
                return None
            try:
                # Suppress verbose "[WARNING] The text detection result is empty" logs on text-free crops
                logging.getLogger("RapidOCR").setLevel(logging.ERROR)
                self._engine = RapidOCR()
                logger.info("Local OCR engine loaded: RapidOCR (PP-OCRv6 ONNX CPU)")
            except Exception as exc:
                logger.warning("Local RapidOCR unavailable (%s).", exc)
                self._engine = None
            return self._engine

    def status(self) -> dict[str, Any]:
        return {
            "available": is_local_ocr_available(),
            "loaded": self._engine is not None,
            "backend": "rapidocr_ppocrv6_onnx" if is_local_ocr_available() else "unavailable",
        }

    def _run_on_pil(
        self,
        pil_img: Image.Image,
        *,
        min_score: float,
        mirrored: bool,
    ) -> list[dict[str, Any]]:
        engine = self._ensure_engine()
        if engine is None or np is None:
            return []
        w, h = pil_img.size
        if w < 12 or h < 12:
            return []
        try:
            arr = np.asarray(pil_img, dtype=np.uint8)
            res = engine(arr)
        except Exception as exc:
            logger.debug("RapidOCR error on image (%dx%d): %s", w, h, exc)
            return []

        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)
        boxes = getattr(res, "boxes", None)
        if not txts or not scores:
            return []

        hits: list[dict[str, Any]] = []
        for idx, (raw_txt, raw_sc) in enumerate(zip(txts, scores, strict=False)):
            clean = " ".join(str(raw_txt or "").split()).strip()
            try:
                score = float(raw_sc)
            except Exception:
                score = 0.0
            if len(clean) < 2 or score < min_score:
                continue

            box_1000: list[int] | None = None
            if boxes is not None and idx < len(boxes):
                try:
                    pts = np.asarray(boxes[idx], dtype=np.float32)
                    if pts.ndim == 2 and pts.shape[1] >= 2:
                        xs = pts[:, 0]
                        ys = pts[:, 1]
                        if mirrored:
                            xs = float(w) - xs
                        xmin = max(0, min(999, int(round(float(xs.min()) / float(w) * 1000.0))))
                        xmax = max(xmin + 1, min(1000, int(round(float(xs.max()) / float(w) * 1000.0))))
                        ymin = max(0, min(999, int(round(float(ys.min()) / float(h) * 1000.0))))
                        ymax = max(ymin + 1, min(1000, int(round(float(ys.max()) / float(h) * 1000.0))))
                        box_1000 = [ymin, xmin, ymax, xmax]
                except Exception:
                    box_1000 = None

            hits.append(
                {
                    "text": clean,
                    "score": round(score, 3),
                    "mirrored": mirrored,
                    "box_0_1000": box_1000,
                }
            )
        return hits

    def extract_from_bytes(
        self,
        image_bytes: bytes,
        *,
        try_mirror: bool = False,
        min_score: float = 0.58,
        max_side: int = 1600,
    ) -> list[dict[str, Any]]:
        if not image_bytes or not is_local_ocr_available():
            return []
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                transposed = ImageOps.exif_transpose(img)
                rgb = (transposed if transposed is not None else img).convert("RGB")
                rgb.load()
        except Exception:
            return []

        w, h = rgb.size
        if max(w, h) > max_side:
            scale = float(max_side) / float(max(w, h))
            rgb = rgb.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BICUBIC)

        raw_hits = self._run_on_pil(rgb, min_score=min_score, mirrored=False)
        if try_mirror:
            mirrored_img = ImageOps.mirror(rgb)
            raw_hits.extend(self._run_on_pil(mirrored_img, min_score=min_score, mirrored=True))

        # Case-insensitive deduplication keeping the highest score
        best_by_key: dict[str, dict[str, Any]] = {}
        for h_item in raw_hits:
            key = h_item["text"].lower()
            prev = best_by_key.get(key)
            if prev is None or h_item["score"] > prev["score"]:
                best_by_key[key] = h_item

        ranked = sorted(best_by_key.values(), key=lambda x: x["score"], reverse=True)
        return ranked[:20]

    def extract_on_crops(
        self,
        full_res_bytes: bytes,
        boxes: list[tuple[str, int, int, int, int, bool]],
        *,
        min_score: float = 0.55,
        max_crops: int = 6,
    ) -> list[dict[str, Any]]:
        """
        Read priority boxes (road signs, plates, shop signs, window reflections) directly
        from the full-resolution original photo using RapidOCR.
        `boxes` format: [(label, ymin, xmin, ymax, xmax, is_reflection_mirror), ...] on [0..1000].
        """
        if not full_res_bytes or not boxes or not is_local_ocr_available():
            return []

        collected: dict[str, dict[str, Any]] = {}
        for label, ymin, xmin, ymax, xmax, is_mirror in boxes[:max_crops]:
            crop_b = crop_bbox_for_zoom(
                full_res_bytes,
                (ymin, xmin, ymax, xmax),
                flip_horizontal=is_mirror,
                enhance_contrast=True,
                max_size=800,
            )
            if not crop_b:
                continue
            hits = self.extract_from_bytes(
                crop_b,
                try_mirror=False,  # any horizontal flip was already applied by crop_bbox_for_zoom
                min_score=min_score,
                max_side=800,
            )
            for h_item in hits:
                key = h_item["text"].lower()
                entry = {
                    "text": h_item["text"],
                    "score": h_item["score"],
                    "source_label": label,
                    "mirrored": bool(is_mirror),
                }
                prev = collected.get(key)
                if prev is None or entry["score"] > prev["score"]:
                    collected[key] = entry

        return sorted(collected.values(), key=lambda x: x["score"], reverse=True)[:18]


_OCR_ENGINE = _LocalOcrEngine()


def get_local_ocr_status() -> dict[str, Any]:
    return _OCR_ENGINE.status()


def extract_ocr_from_image_bytes(
    image_bytes: bytes,
    *,
    try_mirror: bool = False,
    min_score: float = 0.58,
    max_side: int = 1600,
) -> list[dict[str, Any]]:
    return _OCR_ENGINE.extract_from_bytes(
        image_bytes,
        try_mirror=try_mirror,
        min_score=min_score,
        max_side=max_side,
    )


async def extract_ocr_from_image_async(
    image_bytes: bytes,
    *,
    try_mirror: bool = False,
    min_score: float = 0.58,
    max_side: int = 1600,
) -> list[dict[str, Any]]:
    if not is_local_ocr_available():
        return []
    return await asyncio.to_thread(
        _OCR_ENGINE.extract_from_bytes,
        image_bytes,
        try_mirror=try_mirror,
        min_score=min_score,
        max_side=max_side,
    )


async def extract_ocr_on_crops_async(
    full_res_bytes: bytes,
    boxes: list[tuple[str, int, int, int, int, bool]],
    *,
    min_score: float = 0.55,
    max_crops: int = 6,
) -> list[dict[str, Any]]:
    if not is_local_ocr_available():
        return []
    return await asyncio.to_thread(
        _OCR_ENGINE.extract_on_crops,
        full_res_bytes,
        boxes,
        min_score=min_score,
        max_crops=max_crops,
    )
