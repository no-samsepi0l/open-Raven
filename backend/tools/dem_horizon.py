"""Piste 4 : Triangulation d'horizon 3D (Skyline Ray-Casting) sur les tuiles MNT gratuites AWS Terrarium."""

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

# Jeu mondial Open Data Mapzen / AWS Elevation Tiles (0 €, aucune clé API, format PNG Terrarium)
TERRARIUM_TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
EARTH_RADIUS_M = 6_371_000.0

HorizonProfileShape = Literal[
    "flat",
    "rising_left_to_right",
    "rising_right_to_left",
    "central_peak",
    "valley_u",
    "ridge_wall",
]


def decode_terrarium_rgb(r: int, g: int, b: int) -> float:
    """Convertit un triplet RGB Terrarium en altitude réelle en mètres au-dessus du niveau de la mer."""
    return (float(r) * 256.0 + float(g) + float(b) / 256.0) - 32768.0


def _latlng_to_tile_float(lat: float, lng: float, zoom: int) -> tuple[float, float]:
    clamped_lat = max(-85.0511, min(85.0511, float(lat)))
    n = float(2**zoom)
    xtile = ((float(lng) + 180.0) / 360.0) * n
    lat_rad = math.radians(clamped_lat)
    ytile = ((1.0 - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi) / 2.0) * n
    return xtile, ytile


def _destination_latlng(lat: float, lng: float, bearing_deg: float, distance_m: float) -> tuple[float, float]:
    """Point d'arrivée sur la sphère à `distance_m` selon `bearing_deg`."""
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
    """Classe la forme géométrique d'une ligne de crête sur 5 rayons [-30°, -15°, 0°, +15°, +30°]."""
    if len(angles_deg) < 5:
        return "flat"
    max_a = max(angles_deg)
    if max_a < 1.2:
        return "flat"

    left_avg = (angles_deg[0] + angles_deg[1]) * 0.5
    center = angles_deg[2]
    right_avg = (angles_deg[3] + angles_deg[4]) * 0.5

    if right_avg - left_avg >= 1.8:
        return "rising_left_to_right"
    if left_avg - right_avg >= 1.8:
        return "rising_right_to_left"
    if center > max(left_avg, right_avg) + 1.4:
        return "central_peak"
    if min(left_avg, right_avg) > center + 1.4:
        return "valley_u"
    return "ridge_wall"


class ElevationRasterPatch:
    """Grille MNT locale en mémoire permettant un lancer de rayons 3D ultra-rapide (< 1 ms / point)."""

    def __init__(self, *, zoom: int, tx_min: int, ty_min: int, width: int, height: int, grid_m: list[float]) -> None:
        self.zoom = zoom
        self.tx_min = tx_min
        self.ty_min = ty_min
        self.width = width
        self.height = height
        self._grid = grid_m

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
    max_range_m: float = 13500.0,
) -> dict[str, Any] | None:
    """
    Lance 5 rayons d'horizon [-30°, -15°, 0°, +15°, +30°] autour de `heading_deg` et calcule
    l'élévation angulaire maximale de la ligne de crête (avec courbure terrestre + hauteur caméra 2 m).
    """
    z_obs = patch.sample_elevation_m(obs_lat, obs_lng)
    if z_obs is None:
        return None

    eye_z = z_obs + 2.0
    offsets = (-30.0, -15.0, 0.0, 15.0, 30.0)
    ray_angles: list[float] = []
    ridge_distances_km: list[float] = []

    # Pas progressifs : précis près de l'observateur (200 m), plus espacés à grande distance (600 m)
    sample_dists: list[float] = [
        float(d) for d in (*range(200, 2600, 250), *range(2600, int(max_range_m) + 1, 550))
    ]

    for off in offsets:
        ray_brng = (heading_deg + off) % 360.0
        max_angle = 0.0
        best_dist_m = 0.0
        for dist_m in sample_dists:
            rlat, rlng = _destination_latlng(obs_lat, obs_lng, ray_brng, dist_m)
            z_t = patch.sample_elevation_m(rlat, rlng)
            if z_t is None:
                continue
            # Abaissement apparent dû à la courbure terrestre atténuée par réfraction atmosphérique standard (0.86)
            curvature_drop = (dist_m * dist_m) / (2.0 * EARTH_RADIUS_M) * 0.86
            dz = (z_t - curvature_drop) - eye_z
            angle = math.degrees(math.atan2(dz, dist_m))
            if angle > max_angle:
                max_angle = angle
                best_dist_m = dist_m
        ray_angles.append(round(max_angle, 2))
        ridge_distances_km.append(round(best_dist_m / 1000.0, 2))

    shape = classify_horizon_angles(ray_angles)
    return {
        "observer_elevation_m": round(z_obs, 1),
        "ray_angles_deg": ray_angles,
        "max_elevation_angle_deg": round(max(ray_angles), 2),
        "profile_shape": shape,
        "ridge_distance_km": max(ridge_distances_km) if max(ray_angles) >= 1.0 else 0.0,
    }


async def _download_elevation_patch(
    center_lat: float,
    center_lng: float,
    *,
    zoom: int = 11,
    user_agent: str = "OpenRaven-GEOINT/1.0",
) -> ElevationRasterPatch | None:
    """Télécharge un bloc 3x3 de tuiles Terrarium (~45 km x 45 km au zoom 11) pour couvrir les rayons jusqu'à 14 km."""
    xf, yf = _latlng_to_tile_float(center_lat, center_lng, zoom)
    cx, cy = int(xf), int(yf)
    n_tiles = 2**zoom
    tx_min, tx_max = cx - 1, cx + 1
    ty_min, ty_max = max(0, cy - 1), min(n_tiles - 1, cy + 1)

    coords = [(tx, ty) for tx in range(tx_min, tx_max + 1) for ty in range(ty_min, ty_max + 1)]
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(9.0, connect=4.5),
        headers={"User-Agent": user_agent},
    ) as client:
        async def _get_tile(tx: int, ty: int) -> tuple[int, int, bytes | None]:
            url = TERRARIUM_TILE_URL.format(z=zoom, x=tx % n_tiles, y=ty)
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
    canvas = Image.new("RGB", (grid_w, grid_h), color=(128, 0, 0))  # (128*256 - 32768) = 0.0 m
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
    )


async def match_horizon_on_dem(
    *,
    center_lat: float,
    center_lng: float,
    search_radius_km: float,
    viewing_azimuth_deg: float,
    observed_max_angle_deg: float,
    observed_shape: HorizonProfileShape = "ridge_wall",
    user_agent: str = "OpenRaven-GEOINT/1.0",
) -> dict[str, Any]:
    """
    Évalue une grille de positions d'observation dans `search_radius_km` autour de `(center_lat, center_lng)`
    et retourne les sous-secteurs où la silhouette d'horizon 3D réelle du MNT concorde avec l'image.
    """
    t0 = time.monotonic()
    radius_km = max(1.0, min(20.0, float(search_radius_km)))
    patch = await _download_elevation_patch(center_lat, center_lng, zoom=11, user_agent=user_agent)
    if patch is None:
        return {
            "available": False,
            "error": "Tuiles MNT Terrarium inaccessibles.",
            "best_locations": [],
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    step_km = radius_km / 2.0
    dlat = step_km / 111.32
    dlng = step_km / max(20.0, 111.32 * math.cos(math.radians(center_lat)))

    scored: list[dict[str, Any]] = []
    for gi in (-2, -1, 0, 1, 2):
        for gj in (-2, -1, 0, 1, 2):
            lat = center_lat + gi * dlat
            lng = center_lng + gj * dlng
            sig = compute_skyline_signature(
                patch,
                obs_lat=lat,
                obs_lng=lng,
                heading_deg=viewing_azimuth_deg,
            )
            if sig is None:
                continue

            angle_diff = abs(float(sig["max_elevation_angle_deg"]) - float(observed_max_angle_deg))
            angle_fit = max(0.0, 1.0 - angle_diff / max(4.0, observed_max_angle_deg + 3.0))
            shape_match = sig["profile_shape"] == observed_shape
            score = min(99, int(round((angle_fit * 0.72 + (0.28 if shape_match else 0.05)) * 100)))

            scored.append(
                {
                    "lat": round(lat, 5),
                    "lng": round(lng, 5),
                    "dem_horizon_score": score,
                    **sig,
                }
            )

    scored.sort(key=lambda x: int(x["dem_horizon_score"]), reverse=True)
    return {
        "available": True,
        "viewing_azimuth_deg": round(viewing_azimuth_deg, 1),
        "observed_target": {"max_angle_deg": observed_max_angle_deg, "shape": observed_shape},
        "best_locations": scored[:5],
        "worst_mismatch_example": scored[-1] if scored else None,
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }
