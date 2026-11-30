"""Moteur de vision locale PyTorch pour le Cycle 3 : VPR (EigenPlaces/ConvNeXt-GeM) + DISK/LightGlue + RANSAC + Cross-View."""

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

# Dépendances PyTorch / OpenCV / Kornia optionnelles : dégradation gracieuse si absentes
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
    """Entrée image candidate pour le moteur local VPR + LightGlue."""

    item_id: str
    jpeg_bytes: bytes
    angle_tag: str = "direct"
    metadata: dict[str, Any] | None = None


@dataclass
class LocalVisionMatch:
    """Résultat scoré localement (VPR cosinus + appariement géométrique LightGlue/MAGSAC)."""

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
    """Candidat orthophoto satellite pour le re-ranking cross-view local (sans Street View)."""

    item_id: str
    lat: float
    lng: float
    ortho_bytes: bytes
    osm_geometry_score: int = 50
    road_bearing_deg: float | None = None
    label: str = ""


@dataclass
class LocalAerialMatch:
    """Score cross-view sol <-> orthophoto calculé localement en PyTorch/OpenCV."""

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


def compute_vpr_geometric_score(
    *,
    vpr_cosine: float,
    inliers: int,
    inlier_ratio: float,
    spatial_spread: float,
) -> int:
    """
    Fusionne la similarité globale VPR et la preuve géométrique RANSAC/MAGSAC sur [0, 100].
    Un score >= 75 exige une vraie cohérence géométrique 3D étendue (anti-faux-positifs).
    """
    vpr_norm = max(0.0, min(1.0, (vpr_cosine - 0.15) / 0.72))
    vpr_pts = vpr_norm * 100.0

    # Pénalise les grappes microscopiques de points clés (ex. logo isolé)
    spread_factor = 1.0 if spatial_spread >= 0.08 else (0.78 if spatial_spread >= 0.04 else 0.55)
    eff_inliers = inliers * spread_factor

    if eff_inliers >= 45:
        geo_pts = min(99.0, 86.0 + (eff_inliers - 45.0) * 0.25 + min(5.0, inlier_ratio * 8.0))
    elif eff_inliers >= 25:
        geo_pts = 74.0 + (eff_inliers - 25.0) * 0.60 + min(4.0, inlier_ratio * 6.0)
    elif eff_inliers >= 12:
        geo_pts = 50.0 + (eff_inliers - 12.0) * 1.80
    else:
        geo_pts = eff_inliers * 3.6

    if inliers >= 28 and spatial_spread >= 0.05 and vpr_cosine >= 0.32:
        combined = 0.72 * geo_pts + 0.28 * vpr_pts
        return max(0, min(99, int(round(combined))))

    # Sans preuve géométrique solide (>= 28 inliers répartis + VPR cohérent), plafonne à 72 pour éviter les faux verrous
    combined = 0.42 * geo_pts + 0.58 * vpr_pts
    return max(0, min(72, int(round(combined))))


class _ConvNeXtGeM(nn.Module if nn is not None else object):
    """Fallback VPR local ultra-solide : ConvNeXt-Tiny + Generalized Mean Pooling (GeM p=3) + L2."""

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
    """Singleton paresseux thread-safe hébergeant les modèles PyTorch CPU en RAM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vpr_loaded = False
        self._vpr_model: Any | None = None
        self._vpr_backend: str = "uninitialized"
        self._matcher_loaded = False
        self._disk_model: Any | None = None
        self._lightglue_matcher: Any | None = None
        self._matcher_backend: str = "uninitialized"
        self._configured_threads = False

    def _configure_cpu_threads(self) -> None:
        if self._configured_threads or torch is None:
            return
        self._configured_threads = True
        try:
            cpu_count = os.cpu_count() or 4
            # Utilise la majorité des threads physiques sans saturer la boucle FastAPI
            target_threads = max(2, min(12, cpu_count // 2 if cpu_count >= 8 else cpu_count))
            torch.set_num_threads(target_threads)
        except Exception:
            pass

    def _ensure_vpr(self) -> tuple[Any | None, str]:
        if self._vpr_loaded:
            return self._vpr_model, self._vpr_backend
        with self._lock:
            if self._vpr_loaded:
                return self._vpr_model, self._vpr_backend
            self._configure_cpu_threads()

            if torch is None or tv_models is None:
                self._vpr_model = None
                self._vpr_backend = "histogram_fallback"
                self._vpr_loaded = True
                return None, self._vpr_backend

            # Priorité 1 : EigenPlaces (ResNet50 512d — SOTA Visual Place Recognition entraîné pour les rues !)
            use_hub = os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") != "1"
            if use_hub:
                try:
                    t0 = time.monotonic()
                    # Pré-enregistre gmberton/cosplace (dépendance interne d'EigenPlaces) pour éviter tout prompt interactif y/N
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
                    logger.info("Modèle VPR local chargé : EigenPlaces ResNet50-512 (%.2fs)", time.monotonic() - t0)
                    return self._vpr_model, self._vpr_backend
                except Exception as exc:
                    logger.warning("EigenPlaces indisponible (%s) -> bascule ConvNeXt-Tiny GeM.", exc)

            # Priorité 2 : ConvNeXt-Tiny + GeM Pooling (torchvision officiel, ~109 Mo)
            try:
                t0 = time.monotonic()
                weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT
                backbone = tv_models.convnext_tiny(weights=weights)
                model = _ConvNeXtGeM(backbone, p=3.0)
                model.eval()
                self._vpr_model = model
                self._vpr_backend = "convnext_tiny_gem_768"
                self._vpr_loaded = True
                logger.info("Modèle VPR local chargé : ConvNeXt-Tiny GeM (%.2fs)", time.monotonic() - t0)
                return self._vpr_model, self._vpr_backend
            except Exception as exc:
                logger.warning("ConvNeXt-Tiny poids distants indisponibles (%s) -> descripteur local hors-ligne.", exc)

            # Priorité 3 : descripteur spatial couleur/gradients hors-ligne (zéro réseau requis)
            self._vpr_model = None
            self._vpr_backend = "spatial_hog_hsv_offline"
            self._vpr_loaded = True
            return None, self._vpr_backend

    def _ensure_matcher(self) -> tuple[Any | None, Any | None, str]:
        if self._matcher_loaded:
            return self._disk_model, self._lightglue_matcher, self._matcher_backend
        with self._lock:
            if self._matcher_loaded:
                return self._disk_model, self._lightglue_matcher, self._matcher_backend
            self._configure_cpu_threads()

            use_hub = os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") != "1"
            if torch is not None and KF is not None and cv2 is not None and use_hub:
                try:
                    t0 = time.monotonic()
                    disk = KF.DISK.from_pretrained("depth")
                    disk.eval()
                    lg = KF.LightGlueMatcher(feature_name="disk")
                    lg.eval()
                    self._disk_model = disk
                    self._lightglue_matcher = lg
                    self._matcher_backend = "kornia_disk_lightglue_magsac"
                    self._matcher_loaded = True
                    logger.info("Matcher géométrique chargé : Kornia DISK + LightGlue (%.2fs)", time.monotonic() - t0)
                    return disk, lg, self._matcher_backend
                except Exception as exc:
                    logger.warning("Kornia DISK+LightGlue indisponible (%s) -> bascule OpenCV SIFT+MAGSAC.", exc)

            if cv2 is not None and np is not None:
                self._disk_model = None
                self._lightglue_matcher = None
                self._matcher_backend = "opencv_sift_magsac"
                self._matcher_loaded = True
                return None, None, self._matcher_backend

            self._matcher_backend = "unavailable"
            self._matcher_loaded = True
            return None, None, self._matcher_backend

    def status(self) -> dict[str, Any]:
        return {
            "available": is_local_vision_available(),
            "lightglue_capable": is_lightglue_available(),
            "vpr_backend": self._vpr_backend if self._vpr_loaded else "eigenplaces_resnet50_512 (lazy)",
            "matcher_backend": (
                self._matcher_backend if self._matcher_loaded else "kornia_disk_lightglue_magsac (lazy)"
            ),
            "device": "cpu",
            "torch_version": getattr(torch, "__version__", None),
            "cpu_threads": torch.get_num_threads() if torch is not None else 0,
        }

    # --- Encodage VPR par lots ---

    @staticmethod
    def _pil_to_vpr_tensor(pil_img: Image.Image, size: int = 256) -> Any:
        assert torch is not None and np is not None
        resized = pil_img.resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0  # [H, W, 3]
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        return torch.from_numpy(arr.transpose(2, 0, 1))  # [3, H, W]

    @staticmethod
    def _offline_spatial_descriptor(pil_img: Image.Image) -> Any:
        assert np is not None
        resized = pil_img.resize((128, 128), Image.Resampling.BILINEAR)
        rgb = np.asarray(resized, dtype=np.uint8)
        # Pyramide spatiale 2x2 d'histogrammes couleurs + gradients orientés (100 % déterministe, zéro réseau)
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

    def encode_vpr_batch(self, images: list[Image.Image], batch_size: int = 16) -> tuple[Any, str]:
        """Encode une liste d'images PIL en matrice numpy [N, D] normalisée L2."""
        assert np is not None
        model, backend = self._ensure_vpr()
        if not images:
            return np.zeros((0, 1), dtype=np.float32), backend

        if model is None or torch is None or F is None:
            embs = np.stack([self._offline_spatial_descriptor(im) for im in images], axis=0)
            return embs.astype(np.float32), backend

        chunks: list[Any] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                sub = images[start : start + batch_size]
                batch_t = torch.stack([self._pil_to_vpr_tensor(im, size=256) for im in sub], dim=0)
                out = model(batch_t)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                out = F.normalize(out.float(), p=2, dim=-1)
                chunks.append(out.cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32), backend

    # --- Appariement géométrique local (DISK + LightGlue + MAGSAC) ---

    @staticmethod
    def _pil_to_disk_tensor(pil_img: Image.Image, max_side: int = 512) -> tuple[Any, int, int]:
        assert torch is not None and np is not None
        w, h = pil_img.size
        scale = min(1.0, float(max_side) / float(max(w, h)))
        # DISK U-Net exige des dimensions multiples de 16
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
        dx = float(in_pts[:, 0].max() - in_pts[:, 0].min()) / max(1.0, float(q_w))
        dy = float(in_pts[:, 1].max() - in_pts[:, 1].min()) / max(1.0, float(q_h))
        spread = max(0.0, min(1.0, dx * dy))
        return inliers, round(spread, 4)

    def _extract_disk_features(self, pil_img: Image.Image, max_keypoints: int = 512) -> dict[str, Any] | None:
        disk, _lg, backend = self._ensure_matcher()
        if disk is None or torch is None or KF is None:
            return None
        tensor, nh, nw = self._pil_to_disk_tensor(pil_img, max_side=512)
        with torch.inference_mode():
            feats = disk(tensor, n=max_keypoints, pad_if_not_divisible=True)[0]
            kps = feats.keypoints  # [K, 2]
            descs = feats.descriptors  # [K, 128]
            if kps.shape[0] < 2:
                return None
            lafs = KF.laf_from_center_scale_ori(kps.unsqueeze(0))
        return {"kps": kps, "descs": descs, "lafs": lafs, "hw": (nh, nw), "backend": backend}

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

    def _match_pair_with_cached_query(
        self,
        q_cache: dict[str, Any] | None,
        cand_pil: Image.Image,
    ) -> tuple[int, int, float, float, str]:
        disk, lg, backend = self._ensure_matcher()
        if q_cache is None:
            return 0, 0, 0.0, 0.0, backend

        # Branche 1 : Kornia DISK + LightGlue + MAGSAC
        if disk is not None and lg is not None and q_cache.get("backend") == "kornia_disk_lightglue_magsac":
            c_feat = self._extract_disk_features(cand_pil, max_keypoints=512)
            if c_feat is None:
                return 0, 0, 0.0, 0.0, backend
            with torch.inference_mode():
                scores, idxs = lg(
                    q_cache["descs"],
                    c_feat["descs"],
                    q_cache["lafs"],
                    c_feat["lafs"],
                    hw1=q_cache["hw"],
                    hw2=c_feat["hw"],
                )
            # Filtre les appariements faibles LightGlue (< 0.25) pour éliminer le bruit de fond avant MAGSAC
            if scores.numel() > 0:
                keep = scores.reshape(-1) >= 0.25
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

        # Branche 2 : Fallback OpenCV SIFT + Lowe Ratio + MAGSAC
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
        top_k_lightglue: int = 12,
        top_k_return: int = 6,
        deadline_monotonic: float | None = None,
    ) -> list[LocalVisionMatch]:
        """
        Pipeline local synchrone (exécuté en thread worker) :
          1. Encode la photo cible (+ éventuelles photos supplémentaires 'exact_spot') + toutes les candidates
             par lot VPR -> retient la meilleure similarité cosinus parmi tous les angles cibles.
          2. Passe le Top K dans DISK + LightGlue + MAGSAC RANSAC contre la vue cible la plus proche -> inliers exacts.
          3. Retourne les meilleures correspondances triées par score composite décroissant.
        """
        if not candidates or np is None:
            return []

        try:
            query_pils = [_pil_from_bytes(query_bytes)]
        except Exception as exc:
            logger.warning("Décodage image cible impossible pour VPR local : %s", exc)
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

        # ÉTAPE 1 : Encodage VPR global en lot (images cibles en tête + toutes les vues street-level)
        n_queries = len(query_pils)
        all_pils = query_pils + [im for _, im in decoded_items]
        embs, vpr_backend = self.encode_vpr_batch(all_pils, batch_size=16)
        q_embs = embs[:n_queries]  # [Q, D]
        c_embs = embs[n_queries:]  # [N, D]
        sim_matrix = c_embs @ q_embs.T  # [N, Q]
        best_q_indices = np.argmax(sim_matrix, axis=1).tolist()
        cosines = np.max(sim_matrix, axis=1).tolist()

        # Classement VPR préliminaire pour sélectionner le Top K à vérifier géométriquement
        indexed_vpr = sorted(
            [(idx, float(cosines[idx]), int(best_q_indices[idx])) for idx in range(len(decoded_items))],
            key=lambda triple: triple[1],
            reverse=True,
        )

        # ÉTAPE 2 : Vérification géométrique au pixel près (DISK + LightGlue + MAGSAC) sur le Top K
        disk, _lg, matcher_backend = self._ensure_matcher()
        q_geo_caches: dict[int, dict[str, Any] | None] = {}

        def _get_query_geo_cache(q_idx: int) -> dict[str, Any] | None:
            if q_idx not in q_geo_caches:
                if disk is not None:
                    q_geo_caches[q_idx] = self._extract_disk_features(query_pils[q_idx], max_keypoints=512)
                elif matcher_backend == "opencv_sift_magsac":
                    q_geo_caches[q_idx] = self._extract_sift_features(query_pils[q_idx])
                else:
                    q_geo_caches[q_idx] = None
            return q_geo_caches[q_idx]

        results: list[LocalVisionMatch] = []
        lg_limit = max(1, min(top_k_lightglue, len(indexed_vpr)))

        for rank_pos, (orig_idx, vpr_cos, best_q_idx) in enumerate(indexed_vpr):
            item, cand_pil = decoded_items[orig_idx]
            run_geo = rank_pos < lg_limit
            if run_geo and deadline_monotonic is not None and (deadline_monotonic - time.monotonic()) <= 2.5:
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
            # Arrêt anticipé si on dépasse largement le top_k_lightglue
            if rank_pos >= max(lg_limit, top_k_return) + 4:
                break

        results.sort(
            key=lambda m: (m.composite_score, m.inliers, m.vpr_cosine),
            reverse=True,
        )
        return results[:top_k_return]

    # --- Stage 3 : Re-ranking Cross-View Sol <-> Satellite (sans Street View) ---

    @staticmethod
    def _estimate_center_road_orientation_agreement(
        ortho_pil: Image.Image,
        expected_road_azimuth_deg: float | None,
    ) -> float:
        """Estime la concordance entre les axes dominants au centre de l'orthophoto et l'azimut routier au sol."""
        if expected_road_azimuth_deg is None or cv2 is None or np is None:
            return 0.5
        w, h = ortho_pil.size
        # Découpe la zone centrale (chaussée autour du réticule)
        cx, cy = w // 2, h // 2
        half = max(32, min(w, h) // 5)
        crop = ortho_pil.crop((cx - half, cy - half, cx + half, cy + half))
        gray = cv2.cvtColor(np.asarray(crop, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        # Les bords de route ont un gradient PERPENDICULAIRE à l'axe routier -> axe routier = angle_gradient + 90°
        # En image Nord-en-haut : azimut 0° = vertical (dx=0, dy=-1) -> gradient horizontal (gx grand, gy~0)
        edge_bearing = (np.degrees(np.arctan2(gy, gx)) + 360.0) % 180.0
        target_mod = expected_road_azimuth_deg % 180.0
        # Accord angulaire cos(2 * delta) sur [0, 1] pondéré par la force du gradient
        delta_rad = np.radians(edge_bearing - target_mod)
        weights = mag / max(1e-5, float(mag.sum()))
        alignment = float(np.sum(weights * (np.cos(delta_rad) ** 2)))
        return max(0.0, min(1.0, round(alignment, 3)))

    def rank_aerial_orthophotos_sync(
        self,
        query_bytes: bytes,
        candidates: list[LocalAerialCandidateInput],
        *,
        expected_road_azimuth_deg: float | None = None,
    ) -> list[LocalAerialMatch]:
        """Classe localement des orthophotos Esri candidates (embedding VPR + axe routier + géométrie OSM)."""
        if not candidates or np is None:
            return []
        try:
            query_pil = _pil_from_bytes(query_bytes)
            # Recadre les 75 % inférieurs (bâtiments, sol, végétation, route — écarte le ciel)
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

        embs, _backend = self.encode_vpr_batch([ground_crop] + [im for _, im in decoded], batch_size=12)
        q_emb = embs[0]
        c_embs = embs[1:]
        cosines = (c_embs @ q_emb).tolist()

        ranked: list[LocalAerialMatch] = []
        for idx, (cand, ortho_pil) in enumerate(decoded):
            v_cos = float(cosines[idx])
            v_norm = max(0.0, min(1.0, (v_cos - 0.05) / 0.65))
            orient = self._estimate_center_road_orientation_agreement(ortho_pil, expected_road_azimuth_deg)
            osm_norm = max(0.0, min(1.0, cand.osm_geometry_score / 100.0))
            # Fusion pondérée : géométrie vectorielle OSM (45%) + orientation chaussée orthophoto (25%) + contexte visuel VPR (30%)
            score = int(round((0.45 * osm_norm + 0.25 * orient + 0.30 * v_norm) * 85.0))
            ranked.append(
                LocalAerialMatch(
                    item_id=cand.item_id,
                    lat=cand.lat,
                    lng=cand.lng,
                    visual_cosine=round(v_cos, 4),
                    orientation_agreement=orient,
                    osm_geometry_score=cand.osm_geometry_score,
                    composite_score=max(0, min(85, score)),
                    label=cand.label,
                    ortho_bytes=cand.ortho_bytes,
                )
            )

        ranked.sort(key=lambda m: (m.composite_score, m.osm_geometry_score, m.visual_cosine), reverse=True)
        return ranked


_ENGINE = _LocalVisionEngine()


def get_local_vision_status() -> dict[str, Any]:
    return _ENGINE.status()


def warmup_local_vision_models() -> dict[str, Any]:
    """Pré-charge les modèles PyTorch locaux (VPR + DISK/LightGlue) dans le cache disque."""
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
    """Point d'entrée asynchrone non-bloquant pour le moteur VPR + LightGlue local."""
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
    """Point d'entrée asynchrone non-bloquant pour le re-ranking cross-view Sol <-> Satellite."""
    return await asyncio.to_thread(
        _ENGINE.rank_aerial_orthophotos_sync,
        query_bytes,
        candidates,
        expected_road_azimuth_deg=expected_road_azimuth_deg,
    )
