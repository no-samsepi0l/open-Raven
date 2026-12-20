"""Local Cycle 1 neural geospatial prior (GeoSpy Find Region style): PLONK (CVPR 2025 S² Flow) + Chipoint-2 + GeoCLIP."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from PIL import Image, ImageOps

from backend.schemas.investigation import NeuralGeoCluster

logger = logging.getLogger(__name__)

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    from plonk import PlonkPipeline
except Exception:  # pragma: no cover
    PlonkPipeline = None  # type: ignore[assignment]

try:
    from geoclip import GeoCLIP
except Exception:  # pragma: no cover
    GeoCLIP = None  # type: ignore[assignment]

PHOTON_REVERSE_URL = "https://photon.komoot.io/reverse"


def _get_chipoint2_gallery_path() -> str | None:
    """Resolve an optional local Chipoint-2 gallery (.npz file or directory with index.faiss + coords.npy)."""
    if (
        os.environ.get("OPEN_RAVEN_DISABLE_NEURAL_PRIOR", "0") == "1"
        or os.environ.get("OPEN_RAVEN_DISABLE_CHIPOINT2", "0") == "1"
    ):
        return None
    raw_path = (
        os.environ.get("CHIPOINT2_GALLERY_PATH")
        or os.environ.get("OPEN_RAVEN_CHIPOINT2_GALLERY")
        or ""
    ).strip()
    if not raw_path or not os.path.exists(raw_path):
        return None
    return raw_path


def is_chipoint2_configured() -> bool:
    """True if a local Chipoint-2 gallery path is configured, exists on disk, and NumPy is available."""
    return np is not None and _get_chipoint2_gallery_path() is not None


def is_neural_geo_prior_available() -> bool:
    """True if at least PLONK, GeoCLIP, or a local Chipoint-2 gallery is available."""
    if os.environ.get("OPEN_RAVEN_DISABLE_NEURAL_PRIOR", "0") == "1":
        return False
    if is_chipoint2_configured():
        return True
    if os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") == "1":
        return False
    return torch is not None and np is not None and (PlonkPipeline is not None or GeoCLIP is not None)


@dataclass
class _WeightedGeoSample:
    lat: float
    lng: float
    weight: float
    source: str


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_km * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _spherical_weighted_centroid(samples: list[_WeightedGeoSample]) -> tuple[float, float]:
    """
    Compute the weighted spherical centroid on the unit sphere S² (x, y, z).
    100% invariant to antimeridian crossing (±180°) and high latitudes.
    """
    wx = wy = wz = 0.0
    for s in samples:
        w = max(1e-9, float(s.weight))
        lat_r = math.radians(s.lat)
        lng_r = math.radians(s.lng)
        wx += w * math.cos(lat_r) * math.cos(lng_r)
        wy += w * math.cos(lat_r) * math.sin(lng_r)
        wz += w * math.sin(lat_r)
    norm = math.sqrt(wx * wx + wy * wy + wz * wz)
    if norm < 1e-12:
        return round(samples[0].lat, 5), round(samples[0].lng, 5)
    c_lat = math.degrees(math.asin(max(-1.0, min(1.0, wz / norm))))
    c_lng = math.degrees(math.atan2(wy, wx))
    return round(c_lat, 5), round(c_lng, 5)


def cluster_geo_samples(
    samples: list[_WeightedGeoSample],
    *,
    cluster_radius_km: float = 180.0,
    top_k: int = 5,
    total_mass_floor: float = 0.0,
) -> list[NeuralGeoCluster]:
    """
    Group a cloud of weighted GPS samples (PLONK S² + Chipoint-2 + GeoCLIP) into `top_k` geographically
    distinct clusters with exact spherical centroids, calibrated probability mass, multi-scale 55 km dense-core
    tightening, and 75th-percentile radius.
    """
    valid = [
        s
        for s in samples
        if math.isfinite(s.lat)
        and math.isfinite(s.lng)
        and -90.0 <= s.lat <= 90.0
        and -180.0 <= s.lng <= 180.0
        and s.weight > 0.0
    ]
    if not valid:
        return []

    total_w = sum(s.weight for s in valid)
    if total_w <= 0.0:
        return []
    denom_w = max(total_w, float(total_mass_floor))

    remaining = list(valid)
    raw_clusters: list[tuple[float, float, float, float, int, list[str]]] = []

    while remaining and len(raw_clusters) < top_k * 2:
        # Pick the point whose neighborhood within `cluster_radius_km` carries the highest probability mass
        best_idx = 0
        best_mass = -1.0
        for idx, seed in enumerate(remaining):
            mass = sum(
                other.weight
                for other in remaining
                if _haversine_km(seed.lat, seed.lng, other.lat, other.lng) <= cluster_radius_km
            )
            if mass > best_mass:
                best_mass = mass
                best_idx = idx

        anchor = remaining[best_idx]
        members: list[_WeightedGeoSample] = []
        next_remaining: list[_WeightedGeoSample] = []
        for s in remaining:
            if _haversine_km(anchor.lat, anchor.lng, s.lat, s.lng) <= cluster_radius_km:
                members.append(s)
            else:
                next_remaining.append(s)
        remaining = next_remaining
        if not members:
            break

        cluster_w = sum(m.weight for m in members)
        prob_mass = max(0.01, min(0.99, cluster_w / denom_w))

        # Multi-scale dense-core refinement: tighten to a 55 km sub-core ONLY when it holds >= 65%
        # of the 180 km cluster's mass AND has >= 6 samples AND (when multiple backends contributed)
        # multi-backend consensus inside the core — preventing a single backend's tight cluster
        # from excluding nearby major cities 60-90 km away!
        core_members = members
        tightened_to_core = False
        models = sorted({m.source for m in members})
        if cluster_radius_km > 60.0 and len(members) >= 6:
            best_core: list[_WeightedGeoSample] = []
            best_core_w = 0.0
            for seed_m in members:
                sub = [
                    m
                    for m in members
                    if _haversine_km(seed_m.lat, seed_m.lng, m.lat, m.lng) <= 55.0
                ]
                sub_w = sum(m.weight for m in sub)
                if sub_w > best_core_w:
                    best_core_w = sub_w
                    best_core = sub
            core_models = {m.source for m in best_core}
            has_core_consensus = (len(models) <= 1) or (len(core_models) >= 2)
            if best_core and len(best_core) >= 6 and best_core_w >= 0.65 * cluster_w and has_core_consensus:
                core_members = best_core
                tightened_to_core = True

        c_lat, c_lng = _spherical_weighted_centroid(core_members)
        dists = sorted(_haversine_km(c_lat, c_lng, m.lat, m.lng) for m in core_members)
        p75 = dists[min(len(dists) - 1, int(round(0.75 * (len(dists) - 1))))] if len(dists) > 1 else 65.0
        # Neural pixel priors (PLONK/GeoCLIP) are macro regional priors (typically 45-250 km):
        # only report a sub-45 km radius when >= 10 multi-backend samples tightly agree within 20 km.
        tight_multi_lock = (
            tightened_to_core
            and len(models) >= 2
            and sum(1 for d in dists if d <= 20.0) >= 10
        )
        min_r = 25.0 if tight_multi_lock else 45.0
        max_r = 95.0 if tightened_to_core else 420.0
        radius_km = round(max(min_r, min(max_r, p75 * 1.25)), 1)
        raw_clusters.append((prob_mass, c_lat, c_lng, radius_km, len(members), models))

    # Prioritize calibrated probability mass with a 1.5x multi-model consensus boost so
    # regions corroborated by BOTH PLONK and GeoCLIP/Chipoint-2 outrank isolated single-model guesses.
    raw_clusters.sort(
        key=lambda item: (item[0] * (1.5 if len(item[5]) >= 2 else 1.0), len(item[5]), item[4]),
        reverse=True,
    )

    results: list[NeuralGeoCluster] = []
    for prob_mass, c_lat, c_lng, radius_km, count, models in raw_clusters:
        if any(_haversine_km(c_lat, c_lng, prev.lat, prev.lng) < max(45.0, min(radius_km, prev.radius_km) * 0.65) for prev in results):
            continue
        results.append(
            NeuralGeoCluster(
                rank=len(results) + 1,
                label=f"Neural zone ({c_lat:.2f}°, {c_lng:.2f}°)",
                lat=c_lat,
                lng=c_lng,
                radius_km=radius_km,
                probability_mass=round(prob_mass, 3),
                sample_count=count,
                consensus_models=models,
            )
        )
        if len(results) >= top_k:
            break
    return results


def _pil_from_bytes(image_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(image_bytes)) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = (transposed if transposed is not None else img).convert("RGB")
        rgb.load()
        return rgb


class _NeuralGeoPriorEngine:
    """Thread-safe lazy singleton hosting PLONK_OSV_5M (CVPR 2025), optional Chipoint-2 gallery, and GeoCLIP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._plonk_loaded = False
        self._plonk_pipe: Any | None = None
        self._geoclip_loaded = False
        self._geoclip_model: Any | None = None
        self._geoclip_loc_feats: Any | None = None
        self._geoclip_gallery_np: Any | None = None
        # Optional Phase 4D Chipoint-2 local gallery (.npz or directory with index.faiss + coords.npy)
        self._chipoint2_loaded = False
        self._chipoint2_path: str | None = None
        self._chipoint2_embs: Any | None = None
        self._chipoint2_coords: Any | None = None
        self._chipoint2_faiss_index: Any | None = None
        self._chipoint2_dim: int = 0
        self._chipoint2_gallery_size: int = 0
        self._chipoint2_encoder: Callable[[Image.Image], Any] | None = None

    def set_chipoint2_encoder(self, encoder: Callable[[Image.Image], Any] | None) -> None:
        """Register or clear a custom image encoder callable for the local Chipoint-2 gallery."""
        with self._lock:
            self._chipoint2_encoder = encoder

    def _configure_threads(self) -> None:
        if torch is None:
            return
        try:
            cpu_count = os.cpu_count() or 4
            torch.set_num_threads(max(2, min(10, cpu_count // 2 if cpu_count >= 8 else cpu_count)))
        except Exception:
            pass

    def _ensure_plonk(self) -> Any | None:
        if (
            os.environ.get("OPEN_RAVEN_DISABLE_NEURAL_PRIOR", "0") == "1"
            or os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") == "1"
            or os.environ.get("OPEN_RAVEN_DISABLE_PLONK", "0") == "1"
        ):
            return None
        if self._plonk_loaded:
            return self._plonk_pipe
        with self._lock:
            if self._plonk_loaded:
                return self._plonk_pipe
            self._plonk_loaded = True
            if PlonkPipeline is None or torch is None:
                return None
            self._configure_threads()
            try:
                t0 = time.monotonic()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe = PlonkPipeline("nicolas-dufour/PLONK_OSV_5M", device="cpu")
                self._plonk_pipe = pipe
                logger.info("Neural prior PLONK_OSV_5M (CVPR 2025) loaded in %.2fs", time.monotonic() - t0)
            except Exception as exc:
                logger.warning("PLONK_OSV_5M unavailable (%s) — falling back to other priors.", exc)
                self._plonk_pipe = None
            return self._plonk_pipe

    def _ensure_geoclip(self) -> tuple[Any | None, Any | None, Any | None]:
        if (
            os.environ.get("OPEN_RAVEN_DISABLE_NEURAL_PRIOR", "0") == "1"
            or os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") == "1"
            or os.environ.get("OPEN_RAVEN_DISABLE_GEOCLIP", "0") == "1"
        ):
            return None, None, None
        if self._geoclip_loaded:
            return self._geoclip_model, self._geoclip_loc_feats, self._geoclip_gallery_np
        with self._lock:
            if self._geoclip_loaded:
                return self._geoclip_model, self._geoclip_loc_feats, self._geoclip_gallery_np
            self._geoclip_loaded = True
            if GeoCLIP is None or torch is None or F is None or np is None:
                return None, None, None
            self._configure_threads()
            try:
                t0 = time.monotonic()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = GeoCLIP().eval()
                # Pre-encode the 100k GPS gallery once (~15x faster per query: ~0.89s vs 6.1s)
                with torch.inference_mode():
                    loc_feats = F.normalize(model.location_encoder(model.gps_gallery), dim=1).cpu()
                    gallery_np = model.gps_gallery.detach().cpu().numpy().astype(np.float64)
                self._geoclip_model = model
                self._geoclip_loc_feats = loc_feats
                self._geoclip_gallery_np = gallery_np
                logger.info(
                    "Neural prior GeoCLIP (%d-point pre-encoded gallery) loaded in %.2fs",
                    len(gallery_np),
                    time.monotonic() - t0,
                )
            except Exception as exc:
                logger.warning("GeoCLIP unavailable (%s).", exc)
                self._geoclip_model = None
            return self._geoclip_model, self._geoclip_loc_feats, self._geoclip_gallery_np

    def _ensure_chipoint2(self) -> tuple[Any | None, Any | None, Any | None, int]:
        """
        Lazily load a local Chipoint-2 gallery from `CHIPOINT2_GALLERY_PATH` / `OPEN_RAVEN_CHIPOINT2_GALLERY`.
        Supports:
          - Single `.npz` file with arrays `embeddings` (N, D) and `coords` (N, 2)
          - Directory containing `index.faiss` + `coords.npy` (lazy `import faiss` with pure-NumPy fallback
            to `embeddings.npy` / `gallery.npz` when `faiss` is not installed).
        Returns `(embeddings_np_or_none, faiss_index_or_none, coords_np_or_none, embedding_dim)`.
        """
        gallery_path = _get_chipoint2_gallery_path()
        if gallery_path is None or np is None:
            return None, None, None, 0

        resolved = os.path.abspath(gallery_path)
        if self._chipoint2_loaded and self._chipoint2_path == resolved:
            return (
                self._chipoint2_embs,
                self._chipoint2_faiss_index,
                self._chipoint2_coords,
                self._chipoint2_dim,
            )

        with self._lock:
            if self._chipoint2_loaded and self._chipoint2_path == resolved:
                return (
                    self._chipoint2_embs,
                    self._chipoint2_faiss_index,
                    self._chipoint2_coords,
                    self._chipoint2_dim,
                )

            self._chipoint2_path = resolved
            self._chipoint2_loaded = True
            self._chipoint2_embs = None
            self._chipoint2_faiss_index = None
            self._chipoint2_coords = None
            self._chipoint2_dim = 0
            self._chipoint2_gallery_size = 0

            t0 = time.monotonic()
            try:
                if os.path.isfile(resolved) and resolved.lower().endswith(".npz"):
                    with np.load(resolved) as data:
                        embs = np.asarray(data["embeddings"], dtype=np.float32)
                        coords = np.asarray(data["coords"], dtype=np.float64)
                    if embs.ndim == 2 and coords.ndim == 2 and len(embs) == len(coords) and coords.shape[1] >= 2 and len(embs) > 0:
                        norms = np.linalg.norm(embs, axis=1, keepdims=True)
                        embs = embs / np.maximum(norms, 1e-8)
                        self._chipoint2_embs = embs
                        self._chipoint2_coords = coords[:, :2]
                        self._chipoint2_dim = int(embs.shape[1])
                        self._chipoint2_gallery_size = int(len(coords))
                        logger.info(
                            "Chipoint-2 local .npz gallery loaded (%d points, %d-d) in %.2fs",
                            self._chipoint2_gallery_size,
                            self._chipoint2_dim,
                            time.monotonic() - t0,
                        )
                elif os.path.isdir(resolved):
                    coords_file = os.path.join(resolved, "coords.npy")
                    faiss_file = os.path.join(resolved, "index.faiss")
                    embs_file = os.path.join(resolved, "embeddings.npy")
                    npz_file = os.path.join(resolved, "gallery.npz")

                    coords = None
                    if os.path.isfile(coords_file):
                        coords = np.asarray(np.load(coords_file), dtype=np.float64)

                    # Try FAISS index first if installed
                    if os.path.isfile(faiss_file) and coords is not None and coords.ndim == 2 and coords.shape[1] >= 2:
                        try:
                            import faiss  # type: ignore[import-not-found]

                            idx = faiss.read_index(faiss_file)
                            if idx.ntotal == len(coords) and idx.ntotal > 0:
                                self._chipoint2_faiss_index = idx
                                self._chipoint2_coords = coords[:, :2]
                                self._chipoint2_dim = int(idx.d)
                                self._chipoint2_gallery_size = int(idx.ntotal)
                                logger.info(
                                    "Chipoint-2 FAISS gallery loaded (%d points, %d-d) in %.2fs",
                                    self._chipoint2_gallery_size,
                                    self._chipoint2_dim,
                                    time.monotonic() - t0,
                                )
                        except Exception as faiss_exc:
                            logger.debug("Chipoint-2 FAISS load skipped (%s) -> trying NumPy embeddings fallback.", faiss_exc)

                    # Pure-NumPy fallback (embeddings.npy + coords.npy OR gallery.npz)
                    if self._chipoint2_faiss_index is None:
                        if os.path.isfile(embs_file) and coords is not None:
                            embs = np.asarray(np.load(embs_file), dtype=np.float32)
                            if embs.ndim == 2 and coords.ndim == 2 and len(embs) == len(coords) and coords.shape[1] >= 2 and len(embs) > 0:
                                norms = np.linalg.norm(embs, axis=1, keepdims=True)
                                embs = embs / np.maximum(norms, 1e-8)
                                self._chipoint2_embs = embs
                                self._chipoint2_coords = coords[:, :2]
                                self._chipoint2_dim = int(embs.shape[1])
                                self._chipoint2_gallery_size = int(len(coords))
                        elif os.path.isfile(npz_file):
                            with np.load(npz_file) as data:
                                embs = np.asarray(data["embeddings"], dtype=np.float32)
                                c_arr = np.asarray(data["coords"], dtype=np.float64)
                            if embs.ndim == 2 and c_arr.ndim == 2 and len(embs) == len(c_arr) and c_arr.shape[1] >= 2 and len(embs) > 0:
                                norms = np.linalg.norm(embs, axis=1, keepdims=True)
                                embs = embs / np.maximum(norms, 1e-8)
                                self._chipoint2_embs = embs
                                self._chipoint2_coords = c_arr[:, :2]
                                self._chipoint2_dim = int(embs.shape[1])
                                self._chipoint2_gallery_size = int(len(c_arr))
            except Exception as exc:
                logger.warning("Failed to load Chipoint-2 gallery at %s (%s).", resolved, exc)

            return (
                self._chipoint2_embs,
                self._chipoint2_faiss_index,
                self._chipoint2_coords,
                self._chipoint2_dim,
            )

    def _encode_chipoint2_query(
        self,
        pil_im: Image.Image,
        *,
        expected_dim: int,
        gc_model: Any | None,
        custom_encoder: Callable[[Image.Image], Any] | None = None,
    ) -> Any | None:
        """Encode a query image into an L2-normalized float32 vector matching `expected_dim`."""
        if np is None or expected_dim <= 0:
            return None

        encoder = custom_encoder or self._chipoint2_encoder
        if encoder is not None:
            try:
                raw_vec = encoder(pil_im)
                vec = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
                if vec.shape[0] == expected_dim:
                    norm = float(np.linalg.norm(vec))
                    return (vec / max(1e-8, norm)).astype(np.float32)
            except Exception as exc:
                logger.debug("Custom Chipoint-2 encoder failed: %s", exc)

        # Reuse GeoCLIP's already-loaded CLIP ViT-L/14 image encoder when embedding dimension matches
        if gc_model is not None and torch is not None and F is not None:
            try:
                with torch.inference_mode():
                    img_t = gc_model.image_encoder.preprocess_image(pil_im)
                    proj = F.normalize(gc_model.image_encoder(img_t), dim=1).cpu().numpy().reshape(-1).astype(np.float32)
                    if proj.shape[0] == expected_dim:
                        return proj
                    # Also check raw CLIP ViT-L/14 backbone output (768-d) when gallery stores unprojected CLIP features
                    clip_backbone = getattr(gc_model.image_encoder, "CLIP", None)
                    if clip_backbone is not None and hasattr(clip_backbone, "get_image_features"):
                        raw_clip = clip_backbone.get_image_features(pixel_values=img_t)
                        raw_clip = F.normalize(raw_clip.float(), dim=-1).cpu().numpy().reshape(-1).astype(np.float32)
                        if raw_clip.shape[0] == expected_dim:
                            return raw_clip
            except Exception as exc:
                logger.debug("GeoCLIP encoder reuse for Chipoint-2 skipped: %s", exc)

        return None

    def _query_chipoint2(
        self,
        images: list[Image.Image],
        *,
        gc_model: Any | None,
        top_k: int = 32,
        custom_encoder: Callable[[Image.Image], Any] | None = None,
    ) -> list[_WeightedGeoSample]:
        """Run top-k cosine nearest-neighbor retrieval against a local Chipoint-2 gallery."""
        embs, faiss_idx, coords, dim = self._ensure_chipoint2()
        if coords is None or dim <= 0 or (embs is None and faiss_idx is None) or np is None:
            return []

        raw_samples: list[_WeightedGeoSample] = []
        k = max(1, min(top_k, len(coords)))
        n_imgs = max(1, len(images))

        for pil_im in images:
            q_vec = self._encode_chipoint2_query(
                pil_im,
                expected_dim=dim,
                gc_model=gc_model,
                custom_encoder=custom_encoder,
            )
            if q_vec is None:
                continue

            if faiss_idx is not None:
                sims_2d, idxs_2d = faiss_idx.search(q_vec.reshape(1, -1).astype(np.float32), k)
                sims = np.asarray(sims_2d[0], dtype=np.float64)
                idxs = np.asarray(idxs_2d[0], dtype=np.int64)
                valid_mask = idxs >= 0
                sims = sims[valid_mask]
                idxs = idxs[valid_mask]
            else:
                assert embs is not None
                if torch is not None and len(embs) >= 50000:
                    with torch.inference_mode():
                        all_sims = (torch.from_numpy(embs) @ torch.from_numpy(q_vec)).numpy().astype(np.float64)
                else:
                    all_sims = (embs @ q_vec).astype(np.float64)
                if k < len(all_sims):
                    part_idx = np.argpartition(all_sims, -k)[-k:]
                    order = np.argsort(all_sims[part_idx])[::-1]
                    idxs = part_idx[order]
                else:
                    idxs = np.argsort(all_sims)[::-1][:k]
                sims = all_sims[idxs]

            if len(idxs) == 0:
                continue

            # Calibrated softmax over top-k similarities, gated by top cosine strength to avoid flat-noise inflation
            max_sim = float(np.max(sims))
            conf_scale = max(0.05, min(1.0, (max_sim - 0.10) / 0.35))
            logits = (sims - max_sim) * 14.0
            exps = np.exp(np.clip(logits, -40.0, 0.0))
            exps_sum = float(exps.sum()) or 1.0
            probs = exps / exps_sum

            for prob_val, g_idx in zip(probs, idxs, strict=True):
                lat_v, lng_v = float(coords[g_idx, 0]), float(coords[g_idx, 1])
                raw_samples.append(
                    _WeightedGeoSample(
                        lat=lat_v,
                        lng=lng_v,
                        weight=(conf_scale / n_imgs) * float(prob_val),
                        source="Chipoint-2",
                    )
                )

        return raw_samples

    def predict_sync(
        self,
        query_bytes: bytes,
        *,
        extra_query_images: list[bytes] | None = None,
        plonk_samples: int = 32,
        plonk_steps: int = 32,
        geoclip_top_k: int = 32,
        chipoint2_top_k: int = 32,
        top_clusters: int = 5,
        chipoint2_encoder: Callable[[Image.Image], Any] | None = None,
    ) -> tuple[list[NeuralGeoCluster], list[str], int]:
        """Run PLONK_OSV_5M + optional Chipoint-2 + GeoCLIP on CPU and return (clusters, backends_used, elapsed_ms)."""
        t0 = time.monotonic()
        if np is None:
            return [], [], 0

        try:
            images = [_pil_from_bytes(query_bytes)]
        except Exception as exc:
            logger.warning("Failed to decode image for neural prior: %s", exc)
            return [], [], 0

        for ex_b in (extra_query_images or [])[:2]:
            try:
                images.append(_pil_from_bytes(ex_b))
            except Exception:
                continue

        samples_by_backend: dict[str, list[_WeightedGeoSample]] = {}
        backends: list[str] = []

        # 1. PLONK_OSV_5M (CVPR 2025 Spherical Flow Matching — strong on roads, villages, and street-view scenes)
        plonk_pipe = self._ensure_plonk()
        if plonk_pipe is not None and torch is not None:
            per_img_n = max(16, plonk_samples // len(images))
            plonk_raw: list[_WeightedGeoSample] = []
            try:
                with warnings.catch_warnings(), torch.inference_mode():
                    warnings.simplefilter("ignore")
                    for img_idx, pil_im in enumerate(images):
                        gen = torch.Generator(device="cpu").manual_seed(42 + img_idx)
                        # CRITICAL: Use PLONK's official calibrated default `cfg=0.0` (true multi-modal
                        # spherical posterior). Using `cfg=2.0` causes catastrophic mode collapse onto
                        # the geographic midpoint between plausible cities (e.g. Pontinia between Rome & Naples)!
                        raw_pts = plonk_pipe(
                            pil_im,
                            batch_size=per_img_n,
                            num_steps=plonk_steps,
                            cfg=0.0,
                            generator=gen,
                        )
                        arr = np.asarray(raw_pts, dtype=np.float64)
                        if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) > 0:
                            w_each = (1.0 / len(images)) / float(len(arr))
                            for row in arr:
                                plonk_raw.append(
                                    _WeightedGeoSample(
                                        lat=float(row[0]),
                                        lng=float(row[1]),
                                        weight=w_each,
                                        source="PLONK_OSV_5M",
                                    )
                                )
                if plonk_raw:
                    samples_by_backend["PLONK_OSV_5M"] = plonk_raw
                    backends.append("PLONK_OSV_5M")
            except Exception as exc:
                logger.warning("PLONK_OSV_5M inference error: %s", exc)

        # 2. GeoCLIP (CLIP ViT-L/14 + 100k GPS gallery — calibrated against true top-32 probability mass!)
        gc_model, loc_feats, gallery_np = self._ensure_geoclip()
        if gc_model is not None and loc_feats is not None and gallery_np is not None and torch is not None and F is not None:
            geoclip_raw: list[_WeightedGeoSample] = []
            try:
                with torch.inference_mode():
                    for pil_im in images:
                        img_t = gc_model.image_encoder.preprocess_image(pil_im)
                        img_feat = F.normalize(gc_model.image_encoder(img_t), dim=1).cpu()
                        logits = gc_model.logit_scale.exp().cpu() * (img_feat @ loc_feats.t())
                        probs = torch.softmax(logits, dim=-1)[0]
                        k = min(geoclip_top_k, probs.numel())
                        top_p, top_i = torch.topk(probs, k)
                        p_arr = top_p.numpy().astype(np.float64)
                        raw_mass = float(p_arr.sum())
                        # Anti-inflation calibration over 100,000 gallery points:
                        # Uniform noise for top-32 is 32/100000 = 0.00032 (scaled to ~0.003 -> suppressed),
                        # while a genuine rural/regional match (0.02..0.10 top-32 mass) scales cleanly
                        # to 0.20..1.0 without inflating diffuse single-model noise.
                        top32_mass = max(0.0003, min(1.0, raw_mass))
                        conf_scale = min(1.0, top32_mass * 10.0)
                        p_denom = raw_mass if raw_mass > 1e-12 else 1.0
                        idx_arr = top_i.numpy()
                        for prob_val, g_idx in zip(p_arr, idx_arr, strict=True):
                            lat_v, lng_v = float(gallery_np[g_idx, 0]), float(gallery_np[g_idx, 1])
                            geoclip_raw.append(
                                _WeightedGeoSample(
                                    lat=lat_v,
                                    lng=lng_v,
                                    weight=(conf_scale / len(images)) * (float(prob_val) / p_denom),
                                    source="GeoCLIP",
                                )
                            )
                if geoclip_raw:
                    samples_by_backend["GeoCLIP"] = geoclip_raw
                    backends.append("GeoCLIP")
            except Exception as exc:
                logger.warning("GeoCLIP inference error: %s", exc)

        # 3. Optional Phase 4D Chipoint-2 power-user local gallery
        if is_chipoint2_configured():
            try:
                cp2_raw = self._query_chipoint2(
                    images,
                    gc_model=gc_model,
                    top_k=chipoint2_top_k,
                    custom_encoder=chipoint2_encoder,
                )
                if cp2_raw:
                    samples_by_backend["Chipoint-2"] = cp2_raw
                    backends.append("Chipoint-2")
            except Exception as exc:
                logger.warning("Chipoint-2 inference error: %s", exc)

        if not samples_by_backend:
            return [], [], int((time.monotonic() - t0) * 1000)

        # Dynamic fusion weights:
        #   - All 3 backends: PLONK 0.45 / Chipoint-2 0.35 / GeoCLIP 0.20
        #   - 2 backends: PLONK+GeoCLIP 0.65/0.35, PLONK+Chipoint-2 0.55/0.45, Chipoint-2+GeoCLIP 0.65/0.35
        #   - 1 backend: 1.0
        active_set = set(samples_by_backend.keys())
        if active_set == {"PLONK_OSV_5M", "Chipoint-2", "GeoCLIP"}:
            backend_weights = {"PLONK_OSV_5M": 0.45, "Chipoint-2": 0.35, "GeoCLIP": 0.20}
        elif active_set == {"PLONK_OSV_5M", "GeoCLIP"}:
            backend_weights = {"PLONK_OSV_5M": 0.55, "GeoCLIP": 0.45}
        elif active_set == {"PLONK_OSV_5M", "Chipoint-2"}:
            backend_weights = {"PLONK_OSV_5M": 0.55, "Chipoint-2": 0.45}
        elif active_set == {"Chipoint-2", "GeoCLIP"}:
            backend_weights = {"Chipoint-2": 0.65, "GeoCLIP": 0.35}
        else:
            only = next(iter(active_set))
            backend_weights = {only: 1.0}

        all_samples: list[_WeightedGeoSample] = []
        for b_name, b_samples in samples_by_backend.items():
            bw = backend_weights.get(b_name, 1.0 / len(samples_by_backend))
            for s in b_samples:
                all_samples.append(
                    _WeightedGeoSample(
                        lat=s.lat,
                        lng=s.lng,
                        weight=s.weight * bw,
                        source=s.source,
                    )
                )

        # Preserve unallocated tail mass via `total_mass_floor=1.0` so flat uncertain GeoCLIP cannot self-inflate!
        clusters = cluster_geo_samples(
            all_samples,
            cluster_radius_km=180.0,
            top_k=top_clusters,
            total_mass_floor=1.0,
        )
        return clusters, backends, int((time.monotonic() - t0) * 1000)

    def status(self) -> dict[str, Any]:
        configured = is_chipoint2_configured()
        current_path = os.path.abspath(_get_chipoint2_gallery_path()) if configured else None
        cp2_loaded = bool(
            configured
            and self._chipoint2_loaded
            and self._chipoint2_path == current_path
            and (self._chipoint2_embs is not None or self._chipoint2_faiss_index is not None)
        )
        return {
            "available": is_neural_geo_prior_available(),
            "plonk_installed": PlonkPipeline is not None,
            "geoclip_installed": GeoCLIP is not None,
            "plonk_loaded": self._plonk_pipe is not None,
            "geoclip_loaded": self._geoclip_model is not None,
            "chipoint2_configured": configured,
            "chipoint2_loaded": cp2_loaded,
            "chipoint2_gallery_size": int(self._chipoint2_gallery_size) if cp2_loaded else 0,
        }


_NEURAL_ENGINE = _NeuralGeoPriorEngine()


def get_neural_geo_prior_status() -> dict[str, Any]:
    return _NEURAL_ENGINE.status()


async def _reverse_label_clusters_photon(
    clusters: list[NeuralGeoCluster],
    *,
    user_agent: str,
) -> None:
    """Enrich the top 3 neural clusters with a human-readable region/country name via Photon /reverse (free, < 2.5s)."""
    if not clusters:
        return
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(2.5, connect=1.5),
            headers={"User-Agent": user_agent},
        ) as client:
            async def _label_one(cl: NeuralGeoCluster) -> None:
                try:
                    resp = await client.get(
                        PHOTON_REVERSE_URL,
                        params={"lat": f"{cl.lat:.5f}", "lon": f"{cl.lng:.5f}", "limit": 1},
                    )
                    if resp.status_code != 200:
                        return
                    feats = (resp.json() or {}).get("features") or []
                    if not feats:
                        return
                    props = feats[0].get("properties") or {}
                    city_val = str(props.get("city") or props.get("town") or props.get("county") or props.get("name") or "").strip()
                    state_val = str(props.get("state") or "").strip()
                    country_val = str(props.get("country") or "").strip()
                    # For macro regional clusters (>= 35 km radius), label by Region/State + Country
                    # rather than a random small village/town at the centroid (which would poison downstream searches!).
                    if cl.radius_km >= 35.0 and (state_val or country_val):
                        parts = [state_val, country_val]
                    else:
                        parts = [city_val, state_val, country_val]
                    dedup: list[str] = []
                    for p in parts:
                        if p and p not in dedup:
                            dedup.append(p)
                    if dedup:
                        cl.label = ", ".join(dedup[:3])
                except Exception:
                    return

            await asyncio.gather(*(_label_one(c) for c in clusters[:3]))
    except Exception:
        return


async def predict_neural_geo_prior(
    query_bytes: bytes,
    *,
    extra_query_images: list[bytes] | None = None,
    user_agent: str = "OpenRaven-GEOINT/1.0",
    reverse_geocode: bool = True,
    top_clusters: int = 5,
    chipoint2_encoder: Callable[[Image.Image], Any] | None = None,
) -> tuple[list[NeuralGeoCluster], list[str], int]:
    """Non-blocking async entry point for the Cycle 1 neural geospatial prior (PLONK + Chipoint-2 + GeoCLIP)."""
    if not is_neural_geo_prior_available():
        return [], [], 0
    clusters, backends, elapsed_ms = await asyncio.to_thread(
        _NEURAL_ENGINE.predict_sync,
        query_bytes,
        extra_query_images=extra_query_images,
        top_clusters=top_clusters,
        chipoint2_encoder=chipoint2_encoder,
    )
    if reverse_geocode and clusters:
        await _reverse_label_clusters_photon(clusters, user_agent=user_agent)
    return clusters, backends, elapsed_ms
