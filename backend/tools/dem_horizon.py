"""Track 4 (Phase 3 Upgraded): High-Resolution 61-Ray 3D Horizon Triangulation over AWS Terrarium 30m DEM (with Copernicus GLO-30 COG reference)."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import time
from typing import Any, Literal

import httpx
from PIL import Image

logger = logging.getLogger(__name__)

# Global Open Data Mapzen / AWS Elevation Tiles (free, no API key, Terrarium PNG format, z=11..12 ~30-60 m/px)
TERRARIUM_TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
# Copernicus DEM GLO-30 Public COG dataset on AWS Open Data (free, no API key, < 4 m vertical accuracy worldwide)
COPERNICUS_GLO30_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_{ns}{lat_deg:02d}_00_{ew}{lng_deg:03d}_00_DEM/"
    "Copernicus_DSM_COG_10_{ns}{lat_deg:02d}_00_{ew}{lng_deg:03d}_00_DEM.tif"
)
EARTH_RADIUS_M = 6_371_000.0

HorizonProfileShape = Literal[
    "flat",
    "rising_left_to_right",
    "rising_right_to_left",
    "central_peak",
    "valley_u",
    "ridge_wall",
]


def build_copernicus_glo30_url(lat: float, lng: float) -> str:
    """Build the exact AWS Open Data Copernicus DEM GLO-30 1x1° COG tile URL for `(lat, lng)`."""
    lat_floor = math.floor(max(-90.0, min(89.999, float(lat))))
    lng_floor = math.floor(max(-180.0, min(179.999, float(lng))))
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lng_floor >= 0 else "W"
    return COPERNICUS_GLO30_URL.format(
        ns=ns,
        lat_deg=abs(lat_floor),
        ew=ew,
        lng_deg=abs(lng_floor),
    )


def decode_terrarium_rgb(r: int, g: int, b: int) -> float:
    """Convert a Terrarium RGB triplet to real elevation in meters above sea level."""
    return (float(r) * 256.0 + float(g) + float(b) / 256.0) - 32768.0


def _latlng_to_tile_float(lat: float, lng: float, zoom: int) -> tuple[float, float]:
    clamped_lat = max(-85.0511, min(85.0511, float(lat)))
    n = float(2**zoom)
    xtile = ((float(lng) + 180.0) / 360.0) * n
    lat_rad = math.radians(clamped_lat)
    ytile = ((1.0 - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi) / 2.0) * n
    return xtile, ytile


def _destination_latlng(lat: float, lng: float, bearing_deg: float, distance_m: float) -> tuple[float, float]:
    """Destination point on the sphere at `distance_m` along `bearing_deg`."""
    ang_dist = distance_m / EARTH_RADIUS_M
    brng = math.radians(bearing_deg)
    phi1 = math.radians(lat)
    lmb1 = math.radians(lng)

    sin_phi2 = math.sin(phi1) * math.cos(ang_dist) + math.cos(phi1) * math.sin(ang_dist) * math.cos(brng)
    phi2 = math.asin(max(-1.0, min(1.0, sin_phi2)))
    y = math.sin(brng) * math.sin(ang_dist) * math.cos(phi1)
    x = math.cos(ang_dist) - math.sin(phi1) * math.sin(phi2)
    lmb2 = lmb1 + math.atan2(y, x)
    return math.degrees(phi2), ((math.degrees(lmb2) + 540.0) % 360.0) - 180.0


def classify_horizon_angles(angles_deg: list[float]) -> HorizonProfileShape:
    """
    Classify the geometric shape of a ridgeline from either 5 cardinal rays
    `[-30°, -15°, 0°, +15°, +30°]` or a dense 61-ray skyline profile (`-30°..+30°`).
    """
    n = len(angles_deg)
    if n < 5:
        return "flat"
    max_a = max(angles_deg)
    if max_a < 1.2:
        return "flat"

    if n == 5:
        left_avg = (angles_deg[0] + angles_deg[1]) * 0.5
        center = angles_deg[2]
        right_avg = (angles_deg[3] + angles_deg[4]) * 0.5
    else:
        third = max(1, n // 3)
        left_slice = angles_deg[:third]
        center_slice = angles_deg[third : n - third]
        right_slice = angles_deg[n - third :]
        left_avg = sum(left_slice) / len(left_slice)
        center = sum(center_slice) / len(center_slice)
        right_avg = sum(right_slice) / len(right_slice)

    if right_avg - left_avg >= 1.8:
        return "rising_left_to_right"
    if left_avg - right_avg >= 1.8:
        return "rising_right_to_left"
    if center > max(left_avg, right_avg) + 1.4:
        return "central_peak"
    if min(left_avg, right_avg) > center + 1.4:
        return "valley_u"
    return "ridge_wall"


def _resample_profile(vec: list[float], target_len: int) -> list[float]:
    """Linearly resample a 1D elevation angle profile across its full angular span to `target_len` samples."""
    src_len = len(vec)
    if src_len == target_len:
        return [float(x) for x in vec]
    if src_len < 2 or target_len < 2:
        return [float(x) for x in vec[:target_len]]
    scale = float(src_len - 1) / float(target_len - 1)
    out: list[float] = []
    for i in range(target_len):
        pos = i * scale
        lo = int(math.floor(pos))
        hi = min(src_len - 1, lo + 1)
        t = pos - lo
        out.append(float(vec[lo]) * (1.0 - t) + float(vec[hi]) * t)
    return out


def compute_skyline_profile_correlation(
    angles_a: list[float],
    angles_b: list[float],
) -> float:
    """Normalized correlation + RMSE agreement on `[0, 1]` between two skyline elevation vectors."""
    if len(angles_a) < 3 or len(angles_b) < 3:
        return 0.0
    if len(angles_a) == len(angles_b):
        a = [float(x) for x in angles_a]
        b = [float(y) for y in angles_b]
    else:
        target_len = max(len(angles_a), len(angles_b))
        a = _resample_profile(angles_a, target_len)
        b = _resample_profile(angles_b, target_len)
    n = len(a)
    rmse = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)) / n)
    rmse_score = math.exp(-0.22 * rmse)

    ma = sum(a) / n
    mb = sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    if da < 1e-4 or db < 1e-4:
        return round(rmse_score, 4)
    corr = max(0.0, min(1.0, (num / (da * db) + 1.0) * 0.5))
    return round(0.55 * rmse_score + 0.45 * corr, 4)


class ElevationRasterPatch:
    """In-memory local DEM grid supporting fast 3D ray-casting (< 2 ms / 61-ray skyline)."""

    def __init__(
        self,
        *,
        zoom: int,
        tx_min: int,
        ty_min: int,
        width: int,
        height: int,
        grid_m: list[float],
        source_name: str = "aws_terrarium_30m",
    ) -> None:
        self.zoom = zoom
        self.tx_min = tx_min
        self.ty_min = ty_min
        self.width = width
        self.height = height
        self._grid = grid_m
        self.source_name = source_name

    def sample_elevation_m(self, lat: float, lng: float) -> float | None:
        xf, yf = _latlng_to_tile_float(lat, lng, self.zoom)
        px = int((xf - self.tx_min) * 256.0)
        py = int((yf - self.ty_min) * 256.0)
        if not (0 <= px < self.width and 0 <= py < self.height):
            return None
        return self._grid[py * self.width + px]


def compute_skyline_signature(
    patch: ElevationRasterPatch,
    *,
    obs_lat: float,
    obs_lng: float,
    heading_deg: float,
    max_range_m: float = 14500.0,
    num_rays: int = 61,
) -> dict[str, Any] | None:
    """
    Cast a high-resolution 61-ray horizon fan (`-30°..+30°` in `1°` steps by default) around `heading_deg`
    and compute maximum ridgeline angles (accounting for Earth curvature + atmospheric refraction + 2 m camera height).
    """
    z_obs = patch.sample_elevation_m(obs_lat, obs_lng)
    if z_obs is None:
        return None

    eye_z = z_obs + 2.0
    n_rays = max(5, int(num_rays))
    if n_rays == 5:
        offsets = [-30.0, -15.0, 0.0, 15.0, 30.0]
    else:
        step = 60.0 / float(n_rays - 1)
        offsets = [-30.0 + i * step for i in range(n_rays)]

    # Progressive radial sampling: fine near observer (180 m), wider at long range (500 m)
    sample_dists: list[float] = [
        float(d) for d in (*range(180, 2600, 220), *range(2600, int(max_range_m) + 1, 500))
    ]

    dense_angles: list[float] = []
    ridge_distances_km: list[float] = []
    for off in offsets:
        ray_brng = (heading_deg + off) % 360.0
        max_angle = 0.0
        best_dist_m = 0.0
        for dist_m in sample_dists:
            rlat, rlng = _destination_latlng(obs_lat, obs_lng, ray_brng, dist_m)
            z_t = patch.sample_elevation_m(rlat, rlng)
            if z_t is None:
                continue
            curvature_drop = (dist_m * dist_m) / (2.0 * EARTH_RADIUS_M) * 0.86
            dz = (z_t - curvature_drop) - eye_z
            angle = math.degrees(math.atan2(dz, dist_m))
            if angle > max_angle:
                max_angle = angle
                best_dist_m = dist_m
        dense_angles.append(round(max_angle, 2))
        ridge_distances_km.append(round(best_dist_m / 1000.0, 2))

    # Extract canonical 5-ray summary [-30°, -15°, 0°, +15°, +30°] for backward compatibility
    if len(dense_angles) == 5:
        summary_5 = list(dense_angles)
    else:
        idxs = [0, len(dense_angles) // 4, len(dense_angles) // 2, (3 * len(dense_angles)) // 4, len(dense_angles) - 1]
        summary_5 = [dense_angles[idx] for idx in idxs]

    max_ang = max(dense_angles)
    min_ang = min(dense_angles)
    peak_idx = dense_angles.index(max_ang)
    peak_offset = round(offsets[peak_idx], 1)
    prominence = round(max_ang - min_ang, 2)
    shape = classify_horizon_angles(dense_angles)

    return {
        "observer_elevation_m": round(z_obs, 1),
        "ray_angles_deg": summary_5,
        "highres_skyline_61_deg": dense_angles,
        "num_rays": len(dense_angles),
        "max_elevation_angle_deg": round(max_ang, 2),
        "prominence_deg": prominence,
        "peak_azimuth_offset_deg": peak_offset,
        "profile_shape": shape,
        "ridge_distance_km": round(ridge_distances_km[peak_idx], 2) if max_ang >= 1.0 else 0.0,
        "dem_source": patch.source_name,
    }


async def _download_elevation_patch(
    center_lat: float,
    center_lng: float,
    *,
    zoom: int = 12,
    user_agent: str = "OpenRaven-GEOINT/1.0",
) -> ElevationRasterPatch | None:
    """
    Download a 3x3 block of high-resolution Terrarium DEM tiles (z=12 ~30 m/px or z=11 ~60 m/px)
    covering rays up to 14+ km without requiring GDAL/rasterio.
    """
    xf, yf = _latlng_to_tile_float(center_lat, center_lng, zoom)
    cx, cy = int(xf), int(yf)
    n_tiles = 2**zoom
    # Use a 5x5 tile block at z=12 (~38 km x 38 km at mid-latitudes) or 3x3 at z=11 (~45 km x 45 km)
    half_span = 2 if zoom >= 12 else 1
    tx_min, tx_max = cx - half_span, cx + half_span
    ty_min, ty_max = max(0, cy - half_span), min(n_tiles - 1, cy + half_span)

    coords = [(tx, ty) for tx in range(tx_min, tx_max + 1) for ty in range(ty_min, ty_max + 1)]
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(9.0, connect=4.5),
        headers={"User-Agent": user_agent},
    ) as client:
        sem = asyncio.Semaphore(10)

        async def _get_tile(tx: int, ty: int) -> tuple[int, int, bytes | None]:
            url = TERRARIUM_TILE_URL.format(z=zoom, x=tx % n_tiles, y=ty)
            async with sem:
                try:
                    r = await client.get(url)
                    if r.status_code == 200 and len(r.content) > 200:
                        return tx, ty, r.content
                except Exception:
                    pass
            return tx, ty, None

        fetched = await asyncio.gather(*(_get_tile(tx, ty) for tx, ty in coords))

    grid_w = (tx_max - tx_min + 1) * 256
    grid_h = (ty_max - ty_min + 1) * 256
    canvas = Image.new("RGB", (grid_w, grid_h), color=(128, 0, 0))  # 0.0 m sea level
    loaded_any = False
    for tx, ty, raw in fetched:
        if raw is None:
            continue
        try:
            with Image.open(io.BytesIO(raw)) as t_img:
                canvas.paste(t_img.convert("RGB"), ((tx - tx_min) * 256, (ty - ty_min) * 256))
                loaded_any = True
        except Exception:
            continue

    if not loaded_any:
        return None

    raw_bytes = canvas.tobytes()
    elevations = [
        decode_terrarium_rgb(raw_bytes[idx], raw_bytes[idx + 1], raw_bytes[idx + 2])
        for idx in range(0, len(raw_bytes), 3)
    ]
    return ElevationRasterPatch(
        zoom=zoom,
        tx_min=tx_min,
        ty_min=ty_min,
        width=grid_w,
        height=grid_h,
        grid_m=elevations,
        source_name="aws_terrarium_30m",
    )


def _score_horizon_candidate(
    patch: ElevationRasterPatch,
    *,
    lat: float,
    lng: float,
    heading_deg: float,
    observed_max_angle_deg: float,
    observed_shape: HorizonProfileShape,
    observed_skyline_profile: list[float] | None,
) -> dict[str, Any] | None:
    """Compute a 61-ray skyline at `(lat, lng, heading_deg)` and score it against observed elevation/shape/profile."""
    norm_heading = heading_deg % 360.0
    sig = compute_skyline_signature(
        patch,
        obs_lat=lat,
        obs_lng=lng,
        heading_deg=norm_heading,
        num_rays=61,
    )
    if sig is None:
        return None
    angle_err = abs(float(sig["max_elevation_angle_deg"]) - float(observed_max_angle_deg))
    angle_score = max(0.0, 1.0 - angle_err / max(4.0, float(observed_max_angle_deg) * 0.75 + 2.5))
    shape_bonus = 1.0 if sig["profile_shape"] == observed_shape else (0.45 if observed_shape == "ridge_wall" else 0.25)

    profile_corr: float | None = None
    if observed_skyline_profile is not None:
        profile_corr = compute_skyline_profile_correlation(
            observed_skyline_profile,
            sig["highres_skyline_61_deg"],
        )
        horizon_score = round((0.50 * profile_corr + 0.32 * angle_score + 0.18 * shape_bonus) * 100.0, 1)
    else:
        horizon_score = round((0.62 * angle_score + 0.38 * shape_bonus) * 100.0, 1)

    entry: dict[str, Any] = {
        "lat": round(lat, 5),
        "lng": round(lng, 5),
        "horizon_score": horizon_score,
        "evaluated_azimuth_deg": round(norm_heading, 1),
        "observer_elevation_m": sig["observer_elevation_m"],
        "simulated_max_angle_deg": sig["max_elevation_angle_deg"],
        "simulated_shape": sig["profile_shape"],
        "ray_angles_deg": sig["ray_angles_deg"],
        "highres_skyline_61_deg": sig["highres_skyline_61_deg"],
        "prominence_deg": sig["prominence_deg"],
        "peak_azimuth_offset_deg": sig["peak_azimuth_offset_deg"],
        "ridge_distance_km": sig["ridge_distance_km"],
        "num_rays": sig["num_rays"],
    }
    if profile_corr is not None:
        entry["skyline_profile_correlation"] = profile_corr
    return entry


async def match_horizon_on_dem(
    *,
    center_lat: float,
    center_lng: float,
    search_radius_km: float,
    viewing_azimuth_deg: float,
    observed_max_angle_deg: float,
    observed_shape: HorizonProfileShape = "ridge_wall",
    observed_skyline_profile: list[float] | None = None,
    user_agent: str = "OpenRaven-GEOINT/1.0",
) -> dict[str, Any]:
    """
    Evaluate a two-stage observer grid within `search_radius_km` around `(center_lat, center_lng)`
    using 61-ray 3D horizon ray-casting over AWS Terrarium 30m DEM tiles:
      1. Coarse 5x5 grid across the full radius, plus heading-band scan (`-15°`, `0°`, `+15°`) on top peaks.
      2. Fine 3x3 refinement grid around the top 2 coarse peaks (with heading-band check) for sub-grid precision.
    When `observed_skyline_profile` is provided, combines `compute_skyline_profile_correlation` with elevation and shape agreement.
    """
    t0 = time.monotonic()
    radius_km = max(1.0, min(20.0, float(search_radius_km)))
    clean_obs_profile: list[float] | None = (
        [float(v) for v in observed_skyline_profile]
        if observed_skyline_profile and len(observed_skyline_profile) >= 3
        else None
    )
    copernicus_ref_url = build_copernicus_glo30_url(center_lat, center_lng)

    # Use high-resolution z=12 (~30 m/px) for tight mountain valleys <= 9 km, z=11 for broader sweeps
    target_zoom = 12 if radius_km <= 9.0 else 11
    patch = await _download_elevation_patch(center_lat, center_lng, zoom=target_zoom, user_agent=user_agent)
    if patch is None and target_zoom == 12:
        patch = await _download_elevation_patch(center_lat, center_lng, zoom=11, user_agent=user_agent)
    if patch is None:
        return {
            "available": False,
            "dem_source": "aws_terrarium_30m",
            "dem_source_note": (
                "Elevation raster is decoded from AWS Terrarium 30m PNG tiles; "
                "copernicus_glo30_reference_url is an external reference only."
            ),
            "error": "DEM elevation tiles unavailable.",
            "highres_skyline_61_deg": [],
            "best_locations": [],
            "copernicus_glo30_reference_url": copernicus_ref_url,
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    step_km = radius_km / 2.0
    dlat = step_km / 111.32
    dlng = step_km / max(20.0, 111.32 * math.cos(math.radians(center_lat)))

    # Stage 1: Coarse 5x5 grid at nominal viewing azimuth
    coarse_scored: list[dict[str, Any]] = []
    for gi in (-2, -1, 0, 1, 2):
        for gj in (-2, -1, 0, 1, 2):
            lat = center_lat + gi * dlat
            lng = center_lng + gj * dlng
            cand = _score_horizon_candidate(
                patch,
                lat=lat,
                lng=lng,
                heading_deg=viewing_azimuth_deg,
                observed_max_angle_deg=observed_max_angle_deg,
                observed_shape=observed_shape,
                observed_skyline_profile=clean_obs_profile,
            )
            if cand is not None:
                coarse_scored.append(cand)

    coarse_scored.sort(key=lambda item: float(item["horizon_score"]), reverse=True)

    # Stage 1b: Scan a ±15° heading band (-15, 0, +15) on the top coarse candidates
    heading_deltas = (-15.0, 0.0, 15.0)
    for idx in range(min(6, len(coarse_scored))):
        best_cand = coarse_scored[idx]
        c_lat = float(best_cand["lat"])
        c_lng = float(best_cand["lng"])
        for delta in heading_deltas:
            if delta == 0.0:
                continue
            alt = _score_horizon_candidate(
                patch,
                lat=c_lat,
                lng=c_lng,
                heading_deg=viewing_azimuth_deg + delta,
                observed_max_angle_deg=observed_max_angle_deg,
                observed_shape=observed_shape,
                observed_skyline_profile=clean_obs_profile,
            )
            if alt is not None and float(alt["horizon_score"]) > float(best_cand["horizon_score"]):
                best_cand = alt
        coarse_scored[idx] = best_cand

    coarse_scored.sort(key=lambda item: float(item["horizon_score"]), reverse=True)

    # Stage 2: Fine 3x3 refinement grid around the top 2 coarse peaks
    fine_step_km = max(0.35, step_km / 3.0)
    fine_dlat = fine_step_km / 111.32
    fine_dlng = fine_step_km / max(20.0, 111.32 * math.cos(math.radians(center_lat)))

    by_coord: dict[tuple[float, float], dict[str, Any]] = {}
    for item in coarse_scored:
        key = (round(float(item["lat"]), 4), round(float(item["lng"]), 4))
        existing = by_coord.get(key)
        if existing is None or float(item["horizon_score"]) > float(existing["horizon_score"]):
            by_coord[key] = item

    top_coarse_peaks = coarse_scored[:2]
    fine_points_evaluated = 0
    for peak in top_coarse_peaks:
        p_lat = float(peak["lat"])
        p_lng = float(peak["lng"])
        for fi in (-1, 0, 1):
            for fj in (-1, 0, 1):
                if fi == 0 and fj == 0:
                    continue
                f_lat = p_lat + fi * fine_dlat
                f_lng = p_lng + fj * fine_dlng
                key = (round(f_lat, 4), round(f_lng, 4))
                if key in by_coord:
                    continue
                best_fine: dict[str, Any] | None = None
                for delta in heading_deltas:
                    alt = _score_horizon_candidate(
                        patch,
                        lat=f_lat,
                        lng=f_lng,
                        heading_deg=viewing_azimuth_deg + delta,
                        observed_max_angle_deg=observed_max_angle_deg,
                        observed_shape=observed_shape,
                        observed_skyline_profile=clean_obs_profile,
                    )
                    if alt is not None and (
                        best_fine is None or float(alt["horizon_score"]) > float(best_fine["horizon_score"])
                    ):
                        best_fine = alt
                if best_fine is not None:
                    by_coord[key] = best_fine
                    fine_points_evaluated += 1

    scored = sorted(by_coord.values(), key=lambda item: float(item["horizon_score"]), reverse=True)
    top_skyline = list(scored[0]["highres_skyline_61_deg"]) if scored else []
    return {
        "available": True,
        "dem_source": "aws_terrarium_30m",
        "dem_source_note": (
            "Elevation raster decoded from AWS Terrarium 30m PNG tiles; "
            "copernicus_glo30_reference_url is an external reference only."
        ),
        "dem_tile_zoom": patch.zoom,
        "copernicus_glo30_reference_url": copernicus_ref_url,
        "num_rays_per_point": 61,
        "viewing_azimuth_deg": round(viewing_azimuth_deg, 1),
        "heading_band_deg": [-15.0, 0.0, 15.0],
        "observed_max_angle_deg": round(observed_max_angle_deg, 1),
        "observed_shape": observed_shape,
        "used_skyline_profile_correlation": clean_obs_profile is not None,
        "highres_skyline_61_deg": top_skyline,
        "grid_points_evaluated": len(scored),
        "fine_refinement_points": fine_points_evaluated,
        "best_locations": scored[:6],
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }
