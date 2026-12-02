"""Local Cycle 1 neural geospatial prior (GeoSpy Find Region style): PLONK (CVPR 2025 S² Flow) + GeoCLIP."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import threading
import time
import warnings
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


def is_neural_geo_prior_available() -> bool:
    """True if at least PLONK or GeoCLIP plus PyTorch/NumPy are installed."""
    if os.environ.get("OPEN_RAVEN_DISABLE_NEURAL_PRIOR", "0") == "1":
        return False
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
) -> list[NeuralGeoCluster]:
    """
    Group a cloud of weighted GPS samples (PLONK S² + GeoCLIP) into `top_k` geographically
    distinct clusters with exact spherical centroids, probability mass, and 75th-percentile radius.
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

        c_lat, c_lng = _spherical_weighted_centroid(members)
        cluster_w = sum(m.weight for m in members)
        prob_mass = max(0.01, min(0.99, cluster_w / total_w))

        dists = sorted(_haversine_km(c_lat, c_lng, m.lat, m.lng) for m in members)
        p75 = dists[min(len(dists) - 1, int(round(0.75 * (len(dists) - 1))))] if len(dists) > 1 else 35.0
        radius_km = round(max(15.0, min(420.0, max(20.0, p75 * 1.25))), 1)
        models = sorted({m.source for m in members})
        raw_clusters.append((prob_mass, c_lat, c_lng, radius_km, len(members), models))

    raw_clusters.sort(key=lambda item: (item[0], len(item[5]), item[4]), reverse=True)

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
    """Thread-safe lazy singleton hosting PLONK_OSV_5M (CVPR 2025) and GeoCLIP (pre-encoded gallery)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._plonk_loaded = False
        self._plonk_pipe: Any | None = None
        self._geoclip_loaded = False
        self._geoclip_model: Any | None = None
        self._geoclip_loc_feats: Any | None = None
        self._geoclip_gallery_np: Any | None = None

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
                logger.warning("PLONK_OSV_5M unavailable (%s) — falling back to GeoCLIP only.", exc)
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

    def predict_sync(
        self,
        query_bytes: bytes,
        *,
        extra_query_images: list[bytes] | None = None,
        plonk_samples: int = 32,
        plonk_steps: int = 32,
        geoclip_top_k: int = 32,
        top_clusters: int = 5,
    ) -> tuple[list[NeuralGeoCluster], list[str], int]:
        """Run PLONK_OSV_5M + GeoCLIP on CPU and return (clusters, backends_used, elapsed_ms)."""
        t0 = time.monotonic()
        if torch is None or np is None:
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

        all_samples: list[_WeightedGeoSample] = []
        backends: list[str] = []

        # 1. PLONK_OSV_5M (CVPR 2025 Spherical Flow Matching — strong on roads, villages, and street-view scenes)
        plonk_pipe = self._ensure_plonk()
        if plonk_pipe is not None:
            per_img_n = max(16, plonk_samples // len(images))
            plonk_w_total = 0.65
            try:
                with warnings.catch_warnings(), torch.inference_mode():
                    warnings.simplefilter("ignore")
                    for img_idx, pil_im in enumerate(images):
                        gen = torch.Generator(device="cpu").manual_seed(42 + img_idx)
                        raw_pts = plonk_pipe(
                            pil_im,
                            batch_size=per_img_n,
                            num_steps=plonk_steps,
                            cfg=2.0,
                            generator=gen,
                        )
                        arr = np.asarray(raw_pts, dtype=np.float64)
                        if arr.ndim == 2 and arr.shape[1] >= 2:
                            w_each = (plonk_w_total / len(images)) / max(1, len(arr))
                            for row in arr:
                                all_samples.append(
                                    _WeightedGeoSample(
                                        lat=float(row[0]),
                                        lng=float(row[1]),
                                        weight=w_each,
                                        source="PLONK_OSV_5M",
                                    )
                                )
                backends.append("PLONK_OSV_5M")
            except Exception as exc:
                logger.warning("PLONK_OSV_5M inference error: %s", exc)

        # 2. GeoCLIP (CLIP ViT-L/14 + 100k GPS gallery — strong on landmarks, cities, and general photos)
        gc_model, loc_feats, gallery_np = self._ensure_geoclip()
        if gc_model is not None and loc_feats is not None and gallery_np is not None and F is not None:
            geoclip_w_total = 0.35 if backends else 1.0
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
                        p_sum = float(p_arr.sum()) or 1.0
                        idx_arr = top_i.numpy()
                        for prob_val, g_idx in zip(p_arr, idx_arr, strict=True):
                            lat_v, lng_v = float(gallery_np[g_idx, 0]), float(gallery_np[g_idx, 1])
                            all_samples.append(
                                _WeightedGeoSample(
                                    lat=lat_v,
                                    lng=lng_v,
                                    weight=(geoclip_w_total / len(images)) * (float(prob_val) / p_sum),
                                    source="GeoCLIP",
                                )
                            )
                backends.append("GeoCLIP")
            except Exception as exc:
                logger.warning("GeoCLIP inference error: %s", exc)

        clusters = cluster_geo_samples(all_samples, cluster_radius_km=180.0, top_k=top_clusters)
        return clusters, backends, int((time.monotonic() - t0) * 1000)

    def status(self) -> dict[str, Any]:
        return {
            "available": is_neural_geo_prior_available(),
            "plonk_installed": PlonkPipeline is not None,
            "geoclip_installed": GeoCLIP is not None,
            "plonk_loaded": self._plonk_pipe is not None,
            "geoclip_loaded": self._geoclip_model is not None,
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
                    parts = [
                        str(props.get("city") or props.get("town") or props.get("county") or props.get("name") or "").strip(),
                        str(props.get("state") or "").strip(),
                        str(props.get("country") or "").strip(),
                    ]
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
) -> tuple[list[NeuralGeoCluster], list[str], int]:
    """Non-blocking async entry point for the Cycle 1 neural geospatial prior (PLONK + GeoCLIP)."""
    if not is_neural_geo_prior_available():
        return [], [], 0
    clusters, backends, elapsed_ms = await asyncio.to_thread(
        _NEURAL_ENGINE.predict_sync,
        query_bytes,
        extra_query_images=extra_query_images,
        top_clusters=top_clusters,
    )
    if reverse_geocode and clusters:
        await _reverse_label_clusters_photon(clusters, user_agent=user_agent)
    return clusters, backends, elapsed_ms
