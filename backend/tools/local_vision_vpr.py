"""Local PyTorch vision engine for Cycle 3: MegaLoc (CVPR 2025) + XFeat/LighterGlue + ALIKED/LightGlue + MAGSAC + Cross-View."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# Optional PyTorch / OpenCV / Kornia dependencies: graceful degradation if missing
try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models as tv_models
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    tv_models = None  # type: ignore[assignment]

try:
    import kornia.feature as KF
except Exception:  # pragma: no cover
    KF = None  # type: ignore[assignment]


@dataclass
class LocalVisionCandidateInput:
    """Candidate image input for the local VPR + LightGlue engine."""

    item_id: str
    jpeg_bytes: bytes
    angle_tag: str = "direct"
    metadata: dict[str, Any] | None = None


@dataclass
class LocalVisionMatch:
    """Locally scored result (VPR cosine + LightGlue/MAGSAC geometric matching)."""

    item_id: str
    angle_tag: str
    vpr_cosine: float
    raw_matches: int
    inliers: int
    inlier_ratio: float
    spatial_spread: float
    composite_score: int
    vpr_backend: str
    matcher_backend: str
    metadata: dict[str, Any] | None = None


@dataclass
class LocalAerialCandidateInput:
    """Satellite orthophoto candidate for local cross-view re-ranking (without Street View)."""

    item_id: str
    lat: float
    lng: float
    ortho_bytes: bytes
    osm_geometry_score: int = 50
    road_bearing_deg: float | None = None
    label: str = ""


@dataclass
class LocalAerialMatch:
    """Ground <-> orthophoto cross-view score computed locally with PyTorch/OpenCV."""

    item_id: str
    lat: float
    lng: float
    visual_cosine: float
    orientation_agreement: float
    osm_geometry_score: int
    composite_score: int
    label: str = ""
    ortho_bytes: bytes = b""


def is_local_vision_available() -> bool:
    return torch is not None and tv_models is not None and np is not None


def is_lightglue_available() -> bool:
    return torch is not None and KF is not None and cv2 is not None and np is not None


def _pil_from_bytes(image_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(image_bytes)) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = (transposed if transposed is not None else img).convert("RGB")
        rgb.load()
        return rgb


_VPR_CALIBRATION: dict[str, tuple[float, float, float, float]] = {
    # (cosine_floor, cosine_span, lock_floor, cross_season_floor)
    "megaloc_dinov2_salad_8448": (0.12, 0.68, 0.28, 0.55),
    "eigenplaces_resnet50_512": (0.18, 0.68, 0.34, 0.62),
    "convnext_tiny_gem_768": (0.35, 0.55, 0.50, 0.74),
    "spatial_hog_hsv_offline": (0.55, 0.42, 0.68, 0.84),
    "histogram_fallback": (0.55, 0.42, 0.68, 0.84),
}


def compute_vpr_geometric_score(
    *,
    vpr_cosine: float,
    inliers: int,
    inlier_ratio: float,
    spatial_spread: float,
    vpr_backend: str = "",
) -> int:
    """
    Fuse global VPR similarity (MegaLoc/EigenPlaces/ConvNeXt/HOG) and RANSAC/MAGSAC geometric evidence
    onto [0, 100] (CVPRW 2025 "To Match or Not to Match" principle: fuse calibrated global score +
    4x4 grid-spread inliers). A score >= 75 requires genuine wide-spread 3D geometric consistency.
    """
    cos_floor, cos_span, lock_floor, cs_floor = _VPR_CALIBRATION.get(
        vpr_backend,
        (0.15, 0.72, 0.32, 0.62),
    )
    vpr_norm = max(0.0, min(1.0, (vpr_cosine - cos_floor) / max(1e-6, cos_span)))
    vpr_pts = vpr_norm * 100.0

    # Penalize tightly clustered keypoints (e.g., all inliers inside 1/16th of the image on a single logo)
    spread_factor = 1.0 if spatial_spread >= 0.125 else (0.78 if spatial_spread >= 0.06 else 0.55)
    eff_inliers = inliers * spread_factor

    if eff_inliers >= 45:
        geo_pts = min(99.0, 86.0 + (eff_inliers - 45.0) * 0.25 + min(5.0, inlier_ratio * 8.0))
    elif eff_inliers >= 25:
        geo_pts = 74.0 + (eff_inliers - 25.0) * 0.60 + min(4.0, inlier_ratio * 6.0)
    elif eff_inliers >= 12:
        geo_pts = 50.0 + (eff_inliers - 12.0) * 1.80
    else:
        geo_pts = eff_inliers * 3.6

    if inliers >= 28 and spatial_spread >= 0.12 and vpr_cosine >= lock_floor:
        combined = 0.70 * geo_pts + 0.30 * vpr_pts
        return max(0, min(99, int(round(combined))))

    # Cross-season consensus (capped at 79 < auto-lock threshold 80: surfaces to Gemini without false auto-lock)
    if inliers >= 22 and spatial_spread >= 0.12 and inlier_ratio >= 0.65 and vpr_cosine >= cs_floor:
        combined = 0.58 * geo_pts + 0.42 * vpr_pts
        return max(0, min(79, int(round(combined))))

    # Without strong geometric evidence, cap at 72 to prevent false locks
    combined = 0.42 * geo_pts + 0.58 * vpr_pts
    return max(0, min(72, int(round(combined))))


class _ConvNeXtGeM(nn.Module if nn is not None else object):
    """Robust local VPR fallback: ConvNeXt-Tiny + Generalized Mean Pooling (GeM p=3) + L2."""

    def __init__(self, backbone: Any, p: float = 3.0) -> None:
        super().__init__()
        self.features = backbone.features
        self.p = float(p)

    def forward(self, x: Any) -> Any:
        feat = self.features(x)  # [B, C, H, W]
        pooled = F.avg_pool2d(feat.clamp(min=1e-6).pow(self.p), (feat.size(-2), feat.size(-1))).pow(1.0 / self.p)
        flat = pooled.flatten(1)
        return F.normalize(flat, p=2, dim=1)


class _LocalVisionEngine:
    """Thread-safe lazy singleton hosting CPU PyTorch models in RAM (MegaLoc + XFeat/LighterGlue + ALIKED)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vpr_loaded = False
        self._vpr_model: Any | None = None
        self._vpr_backend: str = "uninitialized"
        self._matcher_loaded = False
        self._feature_model: Any | None = None
        self._lightglue_matcher: Any | None = None
        self._matcher_backend: str = "uninitialized"
        # Lazy high-precision confirmer (ALIKED + LightGlue) loaded only on borderline cases
        self._aliked_loaded = False
        self._aliked_model: Any | None = None
        self._aliked_matcher: Any | None = None
        self._configured_threads = False

    def _configure_cpu_threads(self) -> None:
        if self._configured_threads or torch is None:
            return
        self._configured_threads = True
        try:
            cpu_count = os.cpu_count() or 4
            # Use most physical threads without starving the FastAPI event loop
            target_threads = max(2, min(12, cpu_count // 2 if cpu_count >= 8 else cpu_count))
            torch.set_num_threads(target_threads)
        except Exception:
            pass

    def _ensure_vpr(self) -> tuple[Any | None, str]:
        if torch is None or tv_models is None:
            return None, "histogram_fallback"
        use_hub = os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") != "1"
        if not use_hub:
            return None, "spatial_hog_hsv_offline"
        if self._vpr_loaded:
            return self._vpr_model, self._vpr_backend
        with self._lock:
            if self._vpr_loaded:
                return self._vpr_model, self._vpr_backend
            self._configure_cpu_threads()

            # Priority 1: MegaLoc (CVPR 2025, DINOv2-B/14 + SALAD 8448-d — SOTA VPR for cross-season / extreme viewpoints)
            if os.environ.get("OPEN_RAVEN_DISABLE_MEGALOC", "0") != "1":
                try:
                    t0 = time.monotonic()
                    ml = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True)
                    ml.eval()
                    self._vpr_model = ml
                    self._vpr_backend = "megaloc_dinov2_salad_8448"
                    self._vpr_loaded = True
                    logger.info("Local VPR model loaded: MegaLoc DINOv2-B/14 + SALAD (%.2fs)", time.monotonic() - t0)
                    return self._vpr_model, self._vpr_backend
                except Exception as exc:
                    logger.warning("MegaLoc unavailable (%s) -> falling back to EigenPlaces ResNet50.", exc)

            # Priority 2: EigenPlaces (ResNet50 512d — proven lightweight VPR)
            try:
                t0 = time.monotonic()
                torch.hub.list("gmberton/cosplace", trust_repo=True)
                ep = torch.hub.load(
                    "gmberton/eigenplaces",
                    "get_trained_model",
                    backbone="ResNet50",
                    fc_output_dim=512,
                    trust_repo=True,
                )
                ep.eval()
                self._vpr_model = ep
                self._vpr_backend = "eigenplaces_resnet50_512"
                self._vpr_loaded = True
                logger.info("Local VPR model loaded: EigenPlaces ResNet50-512 (%.2fs)", time.monotonic() - t0)
                return self._vpr_model, self._vpr_backend
            except Exception as exc:
                logger.warning("EigenPlaces unavailable (%s) -> falling back to ConvNeXt-Tiny GeM.", exc)

            # Priority 3: ConvNeXt-Tiny + GeM Pooling (official torchvision, ~109 MB)
            try:
                t0 = time.monotonic()
                weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT
                backbone = tv_models.convnext_tiny(weights=weights)
                model = _ConvNeXtGeM(backbone, p=3.0)
                model.eval()
                self._vpr_model = model
                self._vpr_backend = "convnext_tiny_gem_768"
                self._vpr_loaded = True
                logger.info("Local VPR model loaded: ConvNeXt-Tiny GeM (%.2fs)", time.monotonic() - t0)
                return self._vpr_model, self._vpr_backend
            except Exception as exc:
                logger.warning("ConvNeXt-Tiny remote weights unavailable (%s) -> offline local descriptor.", exc)

            # Priority 4: offline spatial color/gradient descriptor (zero network required)
            self._vpr_model = None
            self._vpr_backend = "spatial_hog_hsv_offline"
            self._vpr_loaded = True
            return None, self._vpr_backend

    def _ensure_matcher(self) -> tuple[Any | None, Any | None, str]:
        use_hub = os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") != "1"
        if not use_hub:
            if cv2 is not None and np is not None:
                return None, None, "opencv_sift_magsac"
            return None, None, "unavailable"
        if self._matcher_loaded:
            return self._feature_model, self._lightglue_matcher, self._matcher_backend
        with self._lock:
            if self._matcher_loaded:
                return self._feature_model, self._lightglue_matcher, self._matcher_backend
            self._configure_cpu_threads()

            if torch is not None and KF is not None and cv2 is not None:
                # Priority 1: XFeat + LighterGlue (~90 ms/pair on CPU -> 10x faster than DISK, enables Top-20)
                if hasattr(KF, "XFeat") and os.environ.get("OPEN_RAVEN_DISABLE_XFEAT", "0") != "1":
                    try:
                        t0 = time.monotonic()
                        xfeat = KF.XFeat.from_pretrained(top_k=1024)
                        xfeat.eval()
                        lg = KF.LightGlueMatcher(feature_name="xfeat")
                        lg.eval()
                        self._feature_model = xfeat
                        self._lightglue_matcher = lg
                        self._matcher_backend = "kornia_xfeat_lighterglue_magsac"
                        self._matcher_loaded = True
                        logger.info("Geometric matcher loaded: Kornia XFeat + LighterGlue (%.2fs)", time.monotonic() - t0)
                        return xfeat, lg, self._matcher_backend
                    except Exception as exc:
                        logger.warning("Kornia XFeat+LighterGlue unavailable (%s) -> falling back to ALIKED+LightGlue.", exc)

                # Priority 2: ALIKED-n16 + LightGlue (highly robust to large viewpoint changes)
                if hasattr(KF, "ALIKED"):
                    try:
                        t0 = time.monotonic()
                        aliked = KF.ALIKED.from_pretrained("aliked-n16", max_num_keypoints=1024)
                        aliked.eval()
                        lg = KF.LightGlueMatcher(feature_name="aliked")
                        lg.eval()
                        self._feature_model = aliked
                        self._lightglue_matcher = lg
                        self._aliked_model = aliked
                        self._aliked_matcher = lg
                        self._aliked_loaded = True
                        self._matcher_backend = "kornia_aliked_lightglue_magsac"
                        self._matcher_loaded = True
                        logger.info("Geometric matcher loaded: Kornia ALIKED + LightGlue (%.2fs)", time.monotonic() - t0)
                        return aliked, lg, self._matcher_backend
                    except Exception as exc:
                        logger.warning("Kornia ALIKED+LightGlue unavailable (%s) -> falling back to DISK+LightGlue.", exc)

                # Priority 3: DISK + LightGlue
                try:
                    t0 = time.monotonic()
                    disk = KF.DISK.from_pretrained("depth")
                    disk.eval()
                    lg = KF.LightGlueMatcher(feature_name="disk")
                    lg.eval()
                    self._feature_model = disk
                    self._lightglue_matcher = lg
                    self._matcher_backend = "kornia_disk_lightglue_magsac"
                    self._matcher_loaded = True
                    logger.info("Geometric matcher loaded: Kornia DISK + LightGlue (%.2fs)", time.monotonic() - t0)
                    return disk, lg, self._matcher_backend
                except Exception as exc:
                    logger.warning("Kornia DISK+LightGlue unavailable (%s) -> falling back to OpenCV SIFT+MAGSAC.", exc)

            if cv2 is not None and np is not None:
                self._feature_model = None
                self._lightglue_matcher = None
                self._matcher_backend = "opencv_sift_magsac"
                self._matcher_loaded = True
                return None, None, self._matcher_backend

            self._matcher_backend = "unavailable"
            self._matcher_loaded = True
            return None, None, self._matcher_backend

    def _ensure_aliked_confirmer(self) -> tuple[Any | None, Any | None]:
        """Lazily load ALIKED-n16 + LightGlue to confirm borderline XFeat cases (10..39 inliers)."""
        if os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") == "1":
            return None, None
        if self._aliked_loaded:
            return self._aliked_model, self._aliked_matcher
        with self._lock:
            if self._aliked_loaded:
                return self._aliked_model, self._aliked_matcher
            self._aliked_loaded = True
            if torch is None or KF is None or cv2 is None or not hasattr(KF, "ALIKED"):
                return None, None
            try:
                t0 = time.monotonic()
                aliked = KF.ALIKED.from_pretrained("aliked-n16", max_num_keypoints=1024)
                aliked.eval()
                lg = KF.LightGlueMatcher(feature_name="aliked")
                lg.eval()
                self._aliked_model = aliked
                self._aliked_matcher = lg
                logger.info("Precision confirmer loaded: Kornia ALIKED-n16 + LightGlue (%.2fs)", time.monotonic() - t0)
            except Exception as exc:
                logger.warning("ALIKED confirmer unavailable (%s).", exc)
                self._aliked_model = None
                self._aliked_matcher = None
            return self._aliked_model, self._aliked_matcher

    def status(self) -> dict[str, Any]:
        use_hub = os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") != "1"
        disable_megaloc = os.environ.get("OPEN_RAVEN_DISABLE_MEGALOC", "0") == "1"
        disable_xfeat = os.environ.get("OPEN_RAVEN_DISABLE_XFEAT", "0") == "1"
        lg_capable = is_lightglue_available() and use_hub

        if torch is None or tv_models is None:
            vpr_backend = "histogram_fallback"
        elif not use_hub:
            vpr_backend = "spatial_hog_hsv_offline"
        elif self._vpr_loaded:
            vpr_backend = self._vpr_backend
        elif disable_megaloc:
            vpr_backend = "eigenplaces_resnet50_512 (lazy)"
        else:
            vpr_backend = "megaloc_dinov2_salad_8448 (lazy)"

        if not use_hub:
            matcher_backend = "opencv_sift_magsac" if (cv2 is not None and np is not None) else "unavailable"
        elif self._matcher_loaded:
            matcher_backend = self._matcher_backend
        elif lg_capable:
            if KF is not None and hasattr(KF, "XFeat") and not disable_xfeat:
                matcher_backend = "kornia_xfeat_lighterglue_magsac (lazy)"
            elif KF is not None and hasattr(KF, "ALIKED"):
                matcher_backend = "kornia_aliked_lightglue_magsac (lazy)"
            else:
                matcher_backend = "kornia_disk_lightglue_magsac (lazy)"
        elif cv2 is not None and np is not None:
            matcher_backend = "opencv_sift_magsac"
        else:
            matcher_backend = "unavailable"

        return {
            "available": is_local_vision_available(),
            "lightglue_capable": lg_capable,
            "vpr_backend": vpr_backend,
            "matcher_backend": matcher_backend,
            "device": "cpu",
            "torch_version": getattr(torch, "__version__", None),
            "cpu_threads": torch.get_num_threads() if torch is not None else 0,
        }

    # --- Batch VPR Encoding ---

    @staticmethod
    def _pil_to_vpr_tensor(pil_img: Image.Image, size: int = 256) -> Any:
        """Resize while strictly preserving aspect ratio via ImageNet-mean letterboxing (no squishing)."""
        assert torch is not None and np is not None
        w, h = pil_img.size
        if w <= 0 or h <= 0 or w == h:
            letterboxed = pil_img.resize((size, size), Image.Resampling.BILINEAR)
        else:
            scale = float(size) / float(max(w, h))
            nw = max(1, min(size, int(round(w * scale))))
            nh = max(1, min(size, int(round(h * scale))))
            resized = pil_img.resize((nw, nh), Image.Resampling.BILINEAR)
            # Fill letterbox borders with ImageNet mean RGB so normalized padding equals ~0.0
            letterboxed = Image.new("RGB", (size, size), color=(124, 116, 104))
            letterboxed.paste(resized, ((size - nw) // 2, (size - nh) // 2))
        arr = np.asarray(letterboxed, dtype=np.float32) / 255.0  # [H, W, 3]
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        return torch.from_numpy(arr.transpose(2, 0, 1))  # [3, H, W]

    @staticmethod
    def _offline_spatial_descriptor(pil_img: Image.Image) -> Any:
        assert np is not None
        resized = pil_img.resize((128, 128), Image.Resampling.BILINEAR)
        rgb = np.asarray(resized, dtype=np.uint8)
        # 2x2 spatial pyramid of color + oriented-gradient histograms (100% deterministic, zero network)
        if cv2 is not None:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
            ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
        else:
            hsv = rgb
            gray = rgb.mean(axis=2).astype(np.float32)
            gx = np.diff(gray, axis=1, append=gray[:, -1:])
            gy = np.diff(gray, axis=0, append=gray[-1:, :])
            mag = np.hypot(gx, gy)
            ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

        feats: list[Any] = []
        for r in range(2):
            for c in range(2):
                y0, y1 = r * 64, (r + 1) * 64
                x0, x1 = c * 64, (c + 1) * 64
                h_hist, _ = np.histogram(hsv[y0:y1, x0:x1, 0], bins=16, range=(0, 256))
                s_hist, _ = np.histogram(hsv[y0:y1, x0:x1, 1], bins=8, range=(0, 256))
                v_hist, _ = np.histogram(hsv[y0:y1, x0:x1, 2], bins=8, range=(0, 256))
                g_hist, _ = np.histogram(
                    ang[y0:y1, x0:x1],
                    bins=16,
                    range=(0.0, 180.0),
                    weights=mag[y0:y1, x0:x1],
                )
                feats.extend([h_hist.astype(np.float32), s_hist.astype(np.float32), v_hist.astype(np.float32), g_hist.astype(np.float32)])
        vec = np.concatenate(feats).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / max(1e-8, norm)

    def encode_vpr_batch(
        self,
        images: list[Image.Image],
        batch_size: int = 16,
        *,
        deadline_monotonic: float | None = None,
    ) -> tuple[Any, str]:
        """Encode a list of PIL images into an L2-normalized [N, D] numpy matrix."""
        assert np is not None
        model, backend = self._ensure_vpr()
        if not images:
            return np.zeros((0, 1), dtype=np.float32), backend

        if model is None or torch is None or F is None:
            embs = np.stack([self._offline_spatial_descriptor(im) for im in images], axis=0)
            return embs.astype(np.float32), backend

        # MegaLoc (DINOv2-B/14) requires a multiple-of-14 resolution: high-precision 280x280 if <= 45 views, else 224x224
        if backend == "megaloc_dinov2_salad_8448":
            tight_time = deadline_monotonic is not None and (deadline_monotonic - time.monotonic()) < 18.0
            img_size = 224 if (len(images) > 45 or (tight_time and len(images) > 20)) else 280
            eff_batch = min(batch_size, 12)
        else:
            img_size = 256
            eff_batch = batch_size

        chunks: list[Any] = []
        with torch.inference_mode():
            for start in range(0, len(images), eff_batch):
                sub = images[start : start + eff_batch]
                batch_t = torch.stack([self._pil_to_vpr_tensor(im, size=img_size) for im in sub], dim=0)
                out = model(batch_t)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                out = F.normalize(out.float(), p=2, dim=-1)
                chunks.append(out.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32), backend

    # --- Local Geometric Matching (XFeat+LighterGlue / ALIKED+LightGlue / DISK+LightGlue + MAGSAC) ---

    @staticmethod
    def _pil_to_feature_tensor(pil_img: Image.Image, max_side: int = 640) -> tuple[Any, int, int]:
        assert torch is not None and np is not None
        w, h = pil_img.size
        scale = min(1.0, float(max_side) / float(max(w, h)))
        # Dimensions must be multiples of 16 (compatible with XFeat, ALIKED, and DISK U-Net)
        nw = max(64, int(round((w * scale) / 16.0)) * 16)
        nh = max(64, int(round((h * scale) / 16.0)) * 16)
        resized = pil_img.resize((nw, nh), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)  # [1, 3, H, W]
        return tensor, nh, nw

    @staticmethod
    def _count_magsac_inliers(
        pts0: Any,
        pts1: Any,
        *,
        q_w: int,
        q_h: int,
    ) -> tuple[int, float]:
        assert np is not None
        n = int(len(pts0))
        if n < 8 or cv2 is None:
            return 0, 0.0
        pts0_f = np.asarray(pts0, dtype=np.float32)
        pts1_f = np.asarray(pts1, dtype=np.float32)

        inlier_mask = None
        try:
            _fmat, mask = cv2.findFundamentalMat(
                pts0_f,
                pts1_f,
                cv2.USAC_MAGSAC,
                ransacReprojThreshold=2.0,
                confidence=0.999,
            )
            if mask is not None:
                inlier_mask = mask.ravel().astype(bool)
        except Exception:
            try:
                _fmat, mask = cv2.findFundamentalMat(pts0_f, pts1_f, cv2.FM_RANSAC, 2.0, 0.99)
                if mask is not None:
                    inlier_mask = mask.ravel().astype(bool)
            except Exception:
                inlier_mask = None

        if inlier_mask is None:
            return 0, 0.0

        inliers = int(inlier_mask.sum())
        if inliers < 4:
            return inliers, 0.0

        in_pts = pts0_f[inlier_mask]
        # Fraction of occupied cells on a 4x4 grid (robust against 2-outlier bounding-box spoofing)
        gx = np.clip((in_pts[:, 0] * 4.0 / max(1.0, float(q_w))).astype(np.int32), 0, 3)
        gy = np.clip((in_pts[:, 1] * 4.0 / max(1.0, float(q_h))).astype(np.int32), 0, 3)
        occupied_cells = len(set(zip(gx.tolist(), gy.tolist(), strict=True)))
        spread = max(0.0, min(1.0, occupied_cells / 16.0))
        return inliers, round(spread, 4)

    def _extract_kornia_features(
        self,
        pil_img: Image.Image,
        *,
        feature_model: Any,
        backend: str,
    ) -> dict[str, Any] | None:
        if feature_model is None or torch is None or KF is None:
            return None
        max_side = 512 if backend == "kornia_disk_lightglue_magsac" else 640
        tensor, nh, nw = self._pil_to_feature_tensor(pil_img, max_side=max_side)
        try:
            with torch.inference_mode():
                if backend == "kornia_xfeat_lighterglue_magsac":
                    out = feature_model.detectAndCompute(tensor)[0]
                    kps = out["keypoints"]  # [K, 2]
                    descs = out["descriptors"]  # [K, 64]
                elif backend == "kornia_aliked_lightglue_magsac":
                    feats = feature_model(tensor)[0]
                    kps = feats.keypoints  # [K, 2]
                    descs = feats.descriptors  # [K, 128]
                else:
                    feats = feature_model(tensor, n=512, pad_if_not_divisible=True)[0]
                    kps = feats.keypoints  # [K, 2]
                    descs = feats.descriptors  # [K, 128]
                if kps.shape[0] < 4:
                    return None
                lafs = KF.laf_from_center_scale_ori(kps.unsqueeze(0))
            return {"kps": kps, "descs": descs, "lafs": lafs, "hw": (nh, nw), "backend": backend}
        except Exception as exc:
            logger.debug("Local feature extraction skipped (%s): %s", backend, exc)
            return None

    def _extract_sift_features(self, pil_img: Image.Image) -> dict[str, Any] | None:
        if cv2 is None or np is None:
            return None
        w, h = pil_img.size
        scale = min(1.0, 640.0 / float(max(w, h)))
        nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
        rgb = np.asarray(pil_img.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sift = cv2.SIFT_create(nfeatures=650)
        kps, descs = sift.detectAndCompute(gray, None)
        if not kps or descs is None or len(kps) < 4:
            return None
        pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        return {"pts": pts, "descs": descs, "hw": (nh, nw), "backend": "opencv_sift_magsac"}

    def _match_kornia_pair(
        self,
        q_cache: dict[str, Any],
        cand_pil: Image.Image,
        *,
        feature_model: Any,
        lg_matcher: Any,
        backend: str,
    ) -> tuple[int, int, float, float, str]:
        c_feat = self._extract_kornia_features(cand_pil, feature_model=feature_model, backend=backend)
        if c_feat is None or torch is None:
            return 0, 0, 0.0, 0.0, backend
        try:
            with torch.inference_mode():
                scores, idxs = lg_matcher(
                    q_cache["descs"],
                    c_feat["descs"],
                    q_cache["lafs"],
                    c_feat["lafs"],
                    hw1=q_cache["hw"],
                    hw2=c_feat["hw"],
                )
        except Exception as exc:
            logger.debug("LightGlue matching skipped (%s): %s", backend, exc)
            return 0, 0, 0.0, 0.0, backend

        if backend == "kornia_xfeat_lighterglue_magsac":
            min_score = 0.40
        elif backend == "kornia_aliked_lightglue_magsac":
            min_score = 0.30
        else:
            min_score = 0.25
        if scores.numel() > 0:
            keep = scores.reshape(-1) >= min_score
            idxs = idxs[keep]
        raw_matches = int(idxs.shape[0])
        if raw_matches < 8:
            return raw_matches, 0, 0.0, 0.0, backend
        pts0 = q_cache["kps"][idxs[:, 0]].cpu().numpy()
        pts1 = c_feat["kps"][idxs[:, 1]].cpu().numpy()
        q_h, q_w = q_cache["hw"]
        inliers, spread = self._count_magsac_inliers(pts0, pts1, q_w=q_w, q_h=q_h)
        ratio = round(inliers / max(1, raw_matches), 3)
        return raw_matches, inliers, ratio, spread, backend

    def _match_pair_with_cached_query(
        self,
        q_cache: dict[str, Any] | None,
        cand_pil: Image.Image,
    ) -> tuple[int, int, float, float, str]:
        feat_model, lg, backend = self._ensure_matcher()
        if q_cache is None:
            return 0, 0, 0.0, 0.0, backend

        # Branch 1: Kornia (XFeat+LighterGlue / ALIKED+LightGlue / DISK+LightGlue) + MAGSAC
        if feat_model is not None and lg is not None and q_cache.get("backend") == backend:
            return self._match_kornia_pair(
                q_cache,
                cand_pil,
                feature_model=feat_model,
                lg_matcher=lg,
                backend=backend,
            )

        # Branch 2: OpenCV SIFT + Lowe Ratio + MAGSAC fallback
        if cv2 is not None and np is not None and q_cache.get("backend") == "opencv_sift_magsac":
            c_feat = self._extract_sift_features(cand_pil)
            if c_feat is None:
                return 0, 0, 0.0, 0.0, "opencv_sift_magsac"
            bf = cv2.BFMatcher(cv2.NORM_L2)
            knn = bf.knnMatch(q_cache["descs"], c_feat["descs"], k=2)
            good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
            raw_matches = len(good)
            if raw_matches < 8:
                return raw_matches, 0, 0.0, 0.0, "opencv_sift_magsac"
            pts0 = np.array([q_cache["pts"][m.queryIdx] for m in good], dtype=np.float32)
            pts1 = np.array([c_feat["pts"][m.trainIdx] for m in good], dtype=np.float32)
            q_h, q_w = q_cache["hw"]
            inliers, spread = self._count_magsac_inliers(pts0, pts1, q_w=q_w, q_h=q_h)
            ratio = round(inliers / max(1, raw_matches), 3)
            return raw_matches, inliers, ratio, spread, "opencv_sift_magsac"

        return 0, 0, 0.0, 0.0, backend

    def rank_street_candidates_sync(
        self,
        query_bytes: bytes,
        candidates: list[LocalVisionCandidateInput],
        *,
        extra_query_images: list[bytes] | None = None,
        top_k_lightglue: int = 16,
        top_k_return: int = 6,
        deadline_monotonic: float | None = None,
    ) -> list[LocalVisionMatch]:
        """
        Synchronous local pipeline (executed in a worker thread):
          1. Batch-encode the target photo (+ optional 'exact_spot' extra photos) and all candidates
             with VPR (MegaLoc CVPR 2025 / EigenPlaces) -> keep the best cosine similarity.
          2. Pass the Top K through XFeat + LighterGlue + MAGSAC RANSAC (~90 ms/pair) -> exact inliers.
          3. On borderline cases (8..39 inliers), confirm the Top 3 with ALIKED-n16 + LightGlue.
          4. Return the best matches sorted by descending composite score.
        """
        if not candidates or np is None:
            return []

        try:
            query_pils = [_pil_from_bytes(query_bytes)]
        except Exception as exc:
            logger.warning("Failed to decode target image for local VPR: %s", exc)
            return []

        for ex_bytes in (extra_query_images or [])[:4]:
            try:
                query_pils.append(_pil_from_bytes(ex_bytes))
            except Exception:
                continue

        decoded_items: list[tuple[LocalVisionCandidateInput, Image.Image]] = []
        for item in candidates:
            try:
                decoded_items.append((item, _pil_from_bytes(item.jpeg_bytes)))
            except Exception:
                continue

        if not decoded_items:
            return []

        # STEP 1: Global batch VPR encoding (query images first + all street-level views)
        n_queries = len(query_pils)
        all_pils = query_pils + [im for _, im in decoded_items]
        embs, vpr_backend = self.encode_vpr_batch(all_pils, batch_size=16, deadline_monotonic=deadline_monotonic)
        q_embs = embs[:n_queries]  # [Q, D]
        c_embs = embs[n_queries:]  # [N, D]
        sim_matrix = c_embs @ q_embs.T  # [N, Q]
        best_q_indices = np.argmax(sim_matrix, axis=1).tolist()
        cosines = np.max(sim_matrix, axis=1).tolist()

        # Preliminary VPR ranking to select the Top K for geometric verification
        indexed_vpr = sorted(
            [(idx, float(cosines[idx]), int(best_q_indices[idx])) for idx in range(len(decoded_items))],
            key=lambda triple: triple[1],
            reverse=True,
        )

        # STEP 2: Fast pixel-level geometric verification (XFeat+LighterGlue / ALIKED / DISK + MAGSAC) on Top K
        feat_model, _lg, matcher_backend = self._ensure_matcher()
        q_geo_caches: dict[int, dict[str, Any] | None] = {}

        def _get_query_geo_cache(q_idx: int) -> dict[str, Any] | None:
            if q_idx not in q_geo_caches:
                if feat_model is not None:
                    q_geo_caches[q_idx] = self._extract_kornia_features(
                        query_pils[q_idx],
                        feature_model=feat_model,
                        backend=matcher_backend,
                    )
                elif matcher_backend == "opencv_sift_magsac":
                    q_geo_caches[q_idx] = self._extract_sift_features(query_pils[q_idx])
                else:
                    q_geo_caches[q_idx] = None
            return q_geo_caches[q_idx]

        results: list[LocalVisionMatch] = []
        result_refs: list[tuple[int, int]] = []  # (orig_idx, best_q_idx) aligned with results
        lg_limit = max(1, min(top_k_lightglue, len(indexed_vpr)))

        for rank_pos, (orig_idx, vpr_cos, best_q_idx) in enumerate(indexed_vpr):
            item, cand_pil = decoded_items[orig_idx]
            run_geo = rank_pos < lg_limit
            if run_geo and deadline_monotonic is not None and (deadline_monotonic - time.monotonic()) <= 2.2:
                run_geo = False

            if run_geo:
                raw_m, inliers, in_ratio, spread, used_matcher = self._match_pair_with_cached_query(
                    _get_query_geo_cache(best_q_idx), cand_pil
                )
            else:
                raw_m, inliers, in_ratio, spread, used_matcher = 0, 0, 0.0, 0.0, matcher_backend

            comp_score = compute_vpr_geometric_score(
                vpr_cosine=vpr_cos,
                inliers=inliers,
                inlier_ratio=in_ratio,
                spatial_spread=spread,
                vpr_backend=vpr_backend,
            )
            results.append(
                LocalVisionMatch(
                    item_id=item.item_id,
                    angle_tag=item.angle_tag,
                    vpr_cosine=round(vpr_cos, 4),
                    raw_matches=raw_m,
                    inliers=inliers,
                    inlier_ratio=in_ratio,
                    spatial_spread=spread,
                    composite_score=comp_score,
                    vpr_backend=vpr_backend,
                    matcher_backend=used_matcher,
                    metadata=item.metadata,
                )
            )
            result_refs.append((orig_idx, best_q_idx))
            # Early stop once well past top_k_lightglue
            if rank_pos >= max(lg_limit, top_k_return) + 4:
                break

        # STEP 2b: High-precision ALIKED-n16 + LightGlue arbitration on:
        #   - Top-3 candidates by VPR cosine (recovers true matches with hard season/viewpoint shifts missed by XFeat)
        #   - ANY candidate with XFeat inliers >= 12 (INCLUDING >= 55, so repetitive brick/window/foliage textures
        #     cannot spoof a high-inlier lock without independent ALIKED confirmation!)
        top_vpr_indices = sorted(
            range(len(results)),
            key=lambda idx: results[idx].vpr_cosine,
            reverse=True,
        )[:3]
        geo_flagged_indices = sorted(
            [idx for idx, m in enumerate(results) if m.inliers >= 12],
            key=lambda idx: (results[idx].inliers, results[idx].vpr_cosine),
            reverse=True,
        )
        arbiter_indices = list(dict.fromkeys([*geo_flagged_indices[:4], *top_vpr_indices]))[:6]
        has_time_for_aliked = deadline_monotonic is None or (deadline_monotonic - time.monotonic()) >= 5.5
        if (
            matcher_backend == "kornia_xfeat_lighterglue_magsac"
            and arbiter_indices
            and has_time_for_aliked
        ):
            aliked_model, aliked_lg = self._ensure_aliked_confirmer()
            if aliked_model is not None and aliked_lg is not None:
                aliked_q_caches: dict[int, dict[str, Any] | None] = {}
                for res_idx in arbiter_indices:
                    if deadline_monotonic is not None and (deadline_monotonic - time.monotonic()) <= 2.5:
                        break
                    orig_idx, best_q_idx = result_refs[res_idx]
                    if best_q_idx not in aliked_q_caches:
                        aliked_q_caches[best_q_idx] = self._extract_kornia_features(
                            query_pils[best_q_idx],
                            feature_model=aliked_model,
                            backend="kornia_aliked_lightglue_magsac",
                        )
                    q_al = aliked_q_caches[best_q_idx]
                    if q_al is None:
                        continue
                    _item, cand_pil = decoded_items[orig_idx]
                    a_raw, a_inliers, a_ratio, a_spread, a_backend = self._match_kornia_pair(
                        q_al,
                        cand_pil,
                        feature_model=aliked_model,
                        lg_matcher=aliked_lg,
                        backend="kornia_aliked_lightglue_magsac",
                    )
                    a_score = compute_vpr_geometric_score(
                        vpr_cosine=results[res_idx].vpr_cosine,
                        inliers=a_inliers,
                        inlier_ratio=a_ratio,
                        spatial_spread=a_spread,
                        vpr_backend=vpr_backend,
                    )
                    # ALIKED (128-d deformable) is authoritative for both anti-false-positive verification and hard recall
                    results[res_idx].raw_matches = a_raw
                    results[res_idx].inliers = a_inliers
                    results[res_idx].inlier_ratio = a_ratio
                    results[res_idx].spatial_spread = a_spread
                    results[res_idx].composite_score = a_score
                    results[res_idx].matcher_backend = a_backend

        results.sort(
            key=lambda m: (m.composite_score, m.inliers, m.vpr_cosine),
            reverse=True,
        )
        return results[:top_k_return]

    # --- Stage 3: Ground <-> Satellite Cross-View Re-ranking (no Street View) ---

    @staticmethod
    def _estimate_center_road_orientation_agreement(
        ortho_pil: Image.Image,
        expected_road_azimuth_deg: float | None,
    ) -> float:
        """Estimate agreement between dominant axes at the center of the orthophoto and the ground road azimuth."""
        if expected_road_azimuth_deg is None or cv2 is None or np is None:
            return 0.5
        w, h = ortho_pil.size
        # Crop the central zone (roadway around the reticle)
        cx, cy = w // 2, h // 2
        half = max(32, min(w, h) // 5)
        crop = ortho_pil.crop((cx - half, cy - half, cx + half, cy + half))
        gray = cv2.cvtColor(np.asarray(crop, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        # Road edges have gradients PERPENDICULAR to the road axis -> road axis = gradient_angle + 90°
        # In a North-up image: azimuth 0° = vertical (dx=0, dy=-1) -> horizontal gradient (large gx, gy~0)
        edge_bearing = (np.degrees(np.arctan2(gy, gx)) + 360.0) % 180.0
        target_mod = expected_road_azimuth_deg % 180.0
        # Angular agreement cos^2(delta) in [0, 1] weighted by gradient magnitude
        delta_rad = np.radians(edge_bearing - target_mod)
        weights = mag / max(1e-5, float(mag.sum()))
        alignment = float(np.sum(weights * (np.cos(delta_rad) ** 2)))
        return max(0.0, min(1.0, round(alignment, 3)))

    @staticmethod
    def _estimate_surface_palette_agreement(
        ground_pil: Image.Image,
        ortho_pil: Image.Image,
    ) -> float:
        """
        Compare the proportion of natural/vegetated, mineral/urban, and terracotta/slate tones
        between the lower 75% of the ground photo and the nadir orthophoto (replaces ground-to-ground
        EigenPlaces, which produced random noise on top-down satellite views).
        """
        if cv2 is None or np is None:
            return 0.5

        def _ratios(img: Image.Image) -> np.ndarray:
            arr = np.asarray(img.resize((160, 160), Image.Resampling.BILINEAR), dtype=np.uint8)
            hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
            h = hsv[:, :, 0]
            s = hsv[:, :, 1]
            v = hsv[:, :, 2]
            total = float(max(1, h.size))
            veg = float(np.sum((h >= 30) & (h <= 92) & (s >= 32) & (v >= 28))) / total
            warm_roof = float(np.sum(((h <= 24) | (h >= 165)) & (s >= 45) & (v >= 45))) / total
            gray_urban = float(np.sum((s < 35) & (v >= 45) & (v <= 220))) / total
            water_blue = float(np.sum((h >= 93) & (h <= 135) & (s >= 45) & (v >= 30))) / total
            return np.array([veg, warm_roof, gray_urban, water_blue], dtype=np.float32)

        r_g = _ratios(ground_pil)
        r_o = _ratios(ortho_pil)
        l1 = float(np.sum(np.abs(r_g - r_o)))
        return max(0.0, min(1.0, round(1.0 - (l1 / 1.6), 4)))

    def rank_aerial_orthophotos_sync(
        self,
        query_bytes: bytes,
        candidates: list[LocalAerialCandidateInput],
        *,
        expected_road_azimuth_deg: float | None = None,
    ) -> list[LocalAerialMatch]:
        """Rank candidate Esri orthophotos locally (OSM geometry + clean Sobel road axis + surface compatibility)."""
        if not candidates or np is None:
            return []
        try:
            query_pil = _pil_from_bytes(query_bytes)
            # Crop the lower 75% (buildings, ground, vegetation, road — excludes sky)
            qw, qh = query_pil.size
            ground_crop = query_pil.crop((0, int(qh * 0.25), qw, qh))
        except Exception:
            return []

        decoded: list[tuple[LocalAerialCandidateInput, Image.Image]] = []
        for cand in candidates:
            try:
                decoded.append((cand, _pil_from_bytes(cand.ortho_bytes)))
            except Exception:
                continue
        if not decoded:
            return []

        ranked: list[LocalAerialMatch] = []
        for cand, ortho_pil in decoded:
            surface_sim = self._estimate_surface_palette_agreement(ground_crop, ortho_pil)
            orient = self._estimate_center_road_orientation_agreement(ortho_pil, expected_road_azimuth_deg)
            osm_norm = max(0.0, min(1.0, cand.osm_geometry_score / 100.0))
            # Weighted fusion: OSM vector geometry (50%) + Sobel roadway orientation (30%) + surface/biome (20%)
            score = int(round((0.50 * osm_norm + 0.30 * orient + 0.20 * surface_sim) * 85.0))
            ranked.append(
                LocalAerialMatch(
                    item_id=cand.item_id,
                    lat=cand.lat,
                    lng=cand.lng,
                    visual_cosine=round(surface_sim, 4),
                    orientation_agreement=orient,
                    osm_geometry_score=cand.osm_geometry_score,
                    composite_score=max(0, min(85, score)),
                    label=cand.label,
                    ortho_bytes=cand.ortho_bytes,
                )
            )

        ranked.sort(key=lambda m: (m.composite_score, m.orientation_agreement, m.osm_geometry_score), reverse=True)
        return ranked


_ENGINE = _LocalVisionEngine()


def get_local_vision_status() -> dict[str, Any]:
    return _ENGINE.status()


def warmup_local_vision_models() -> dict[str, Any]:
    """Preload local PyTorch models (VPR + geometric matcher) into the disk cache."""
    _ENGINE._ensure_vpr()  # noqa: SLF001
    _ENGINE._ensure_matcher()  # noqa: SLF001
    return _ENGINE.status()


async def rank_street_candidates_local(
    query_bytes: bytes,
    candidates: list[LocalVisionCandidateInput],
    *,
    extra_query_images: list[bytes] | None = None,
    top_k_lightglue: int = 12,
    top_k_return: int = 6,
    deadline_monotonic: float | None = None,
) -> list[LocalVisionMatch]:
    """Non-blocking async entry point for the local VPR + LightGlue engine."""
    return await asyncio.to_thread(
        _ENGINE.rank_street_candidates_sync,
        query_bytes,
        candidates,
        extra_query_images=extra_query_images,
        top_k_lightglue=top_k_lightglue,
        top_k_return=top_k_return,
        deadline_monotonic=deadline_monotonic,
    )


async def rank_aerial_orthophotos_local(
    query_bytes: bytes,
    candidates: list[LocalAerialCandidateInput],
    *,
    expected_road_azimuth_deg: float | None = None,
) -> list[LocalAerialMatch]:
    """Non-blocking async entry point for Ground <-> Satellite cross-view re-ranking."""
    return await asyncio.to_thread(
        _ENGINE.rank_aerial_orthophotos_sync,
        query_bytes,
        candidates,
        expected_road_azimuth_deg=expected_road_azimuth_deg,
    )
