"""Free Panoramax STAC API street-level provider (https://api.panoramax.xyz/api/search, no key)."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import httpx

from backend.providers.base import StreetImageryProvider, azimuth_delta, bbox_from_radius, haversine_m
from backend.schemas.investigation import StreetPhoto

logger = logging.getLogger(__name__)

PANORAMAX_SEARCH_URL = "https://api.panoramax.xyz/api/search"


class PanoramaxProvider(StreetImageryProvider):
    """Query the federated Panoramax STAC API catalog (free, no API key required)."""

    name = "panoramax"

    def __init__(self, user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)") -> None:
        self._user_agent = user_agent

    def is_available(self) -> bool:
        return True

    async def search_nearby(
        self,
        lat: float,
        lng: float,
        radius_m: int,
        *,
        preferred_azimuth_deg: float | None = None,
        limit: int = 6,
    ) -> list[StreetPhoto]:
        min_lng, min_lat, max_lng, max_lat = bbox_from_radius(lat, lng, float(radius_m))
        bbox_param = f"{min_lng:.6f},{min_lat:.6f},{max_lng:.6f},{max_lat:.6f}"
        headers = {"User-Agent": self._user_agent, "Accept": "application/geo+json, application/json"}

        async with httpx.AsyncClient(timeout=httpx.Timeout(14.0, connect=6.0), headers=headers) as client:
            resp = await client.get(
                PANORAMAX_SEARCH_URL,
                params={"bbox": bbox_param, "limit": max(6, min(60, limit * 2))},
            )
            resp.raise_for_status()
            data = resp.json()

        photos = self.parse_stac_response(data, center_lat=lat, center_lng=lng, radius_m=radius_m)
        if preferred_azimuth_deg is not None:
            for photo in photos:
                photo.azimuth_delta_deg = azimuth_delta(photo.compass_angle_deg, preferred_azimuth_deg)
        return photos

    @staticmethod
    def _is_panorama_360(props: dict[str, Any], assets: dict[str, Any]) -> bool:
        """
        Detect 360° equirectangular panoramas even when `field_of_view` metadata is missing:
          1. `pers:interior_orientation.field_of_view` (or top-level `field_of_view`) >= 300°
          2. `"equirectangular"` in STAC / EXIF / asset projection metadata
          3. Asset or sensor image dimensions with aspect ratio `width >= height * 1.85`
        """
        interior = props.get("pers:interior_orientation")
        interior_dict = interior if isinstance(interior, dict) else {}

        # 1. Explicit horizontal field of view
        for raw_fov in (interior_dict.get("field_of_view"), props.get("field_of_view")):
            if raw_fov is not None:
                try:
                    if float(raw_fov) >= 300.0:
                        return True
                except (TypeError, ValueError):
                    pass

        # 2. Explicit equirectangular projection metadata (STAC properties, interior_orientation, EXIF, assets)
        projection_values: list[Any] = [
            interior_dict.get("projection"),
            interior_dict.get("projection_type"),
            interior_dict.get("type"),
            props.get("projection"),
            props.get("projection_type"),
            props.get("geovisio:projection"),
            props.get("panoramax:projection"),
            props.get("exif:ProjectionType"),
            props.get("Xmp.GPano.ProjectionType"),
        ]
        for key, val in props.items():
            if "projection" in str(key).lower():
                projection_values.append(val)

        exif = props.get("exif")
        if isinstance(exif, dict):
            for key, val in exif.items():
                key_low = str(key).lower()
                if "projection" in key_low or "gpano" in key_low:
                    projection_values.append(val)

        if isinstance(assets, dict):
            for asset in assets.values():
                if isinstance(asset, dict):
                    projection_values.append(asset.get("projection"))
                    projection_values.append(asset.get("projection_type"))

        for val in projection_values:
            if isinstance(val, str) and "equirectangular" in val.lower():
                return True

        # 3. Aspect ratio check (2:1 equirectangular vs 16:9 / 4:3 flat frames)
        def _is_equirect_ratio(raw_w: Any, raw_h: Any) -> bool:
            if raw_w is None or raw_h is None:
                return False
            try:
                wf = float(raw_w)
                hf = float(raw_h)
            except (TypeError, ValueError):
                return False
            return hf > 0.0 and wf >= hf * 1.85

        if isinstance(assets, dict):
            for asset in assets.values():
                if not isinstance(asset, dict):
                    continue
                if _is_equirect_ratio(asset.get("width"), asset.get("height")):
                    return True
                shape = asset.get("proj:shape")
                if isinstance(shape, (list, tuple)) and len(shape) >= 2:
                    # STAC proj:shape convention is [height, width]
                    if _is_equirect_ratio(shape[1], shape[0]):
                        return True

        sensor_dims = interior_dict.get("sensor_array_dimensions")
        if isinstance(sensor_dims, (list, tuple)) and len(sensor_dims) >= 2:
            if _is_equirect_ratio(sensor_dims[0], sensor_dims[1]):
                return True

        if _is_equirect_ratio(props.get("width"), props.get("height")):
            return True

        if isinstance(exif, dict):
            if _is_equirect_ratio(
                exif.get("Exif.Photo.PixelXDimension"),
                exif.get("Exif.Photo.PixelYDimension"),
            ):
                return True

        return False

    @staticmethod
    def parse_stac_response(
        data: dict,
        *,
        center_lat: float,
        center_lng: float,
        radius_m: int,
    ) -> list[StreetPhoto]:
        """Parse a Panoramax STAC FeatureCollection into typed StreetPhoto objects."""
        features = data.get("features") or []
        photos: list[StreetPhoto] = []

        for feat in features:
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates") or []
            if len(coords) < 2:
                continue
            p_lng, p_lat = float(coords[0]), float(coords[1])
            dist = haversine_m(center_lat, center_lng, p_lat, p_lng)
            if dist > radius_m * 1.15:
                continue

            assets = feat.get("assets") or {}
            image_href = (
                (assets.get("sd") or {}).get("href")
                or (assets.get("hd") or {}).get("href")
                or (assets.get("thumb") or {}).get("href")
            )
            if not image_href:
                continue

            props = feat.get("properties") or {}
            raw_id = str(feat.get("id") or "")
            short_hash = hashlib.sha1(f"{raw_id}:{image_href}".encode()).hexdigest()[:12]
            internal_id = f"pano_{short_hash}"

            azimuth = props.get("view:azimuth")
            compass_deg = None
            if azimuth is not None:
                try:
                    compass_deg = round(float(azimuth) % 360.0, 1)
                except (TypeError, ValueError):
                    compass_deg = None

            is_pano = PanoramaxProvider._is_panorama_360(props, assets)

            providers_meta = props.get("providers") or []
            attribution = None
            if isinstance(providers_meta, list) and providers_meta:
                names = [str(p.get("name")) for p in providers_meta if isinstance(p, dict) and p.get("name")]
                if names:
                    attribution = " / ".join(names[:2])
            if not attribution and props.get("license"):
                attribution = f"Panoramax ({props['license']})"

            viewer_url = (
                f"https://api.panoramax.xyz/#focus=pic&pic={raw_id}"
                if raw_id
                else f"https://api.panoramax.xyz/#focus=map&map=19/{p_lat:.6f}/{p_lng:.6f}"
            )

            photos.append(
                StreetPhoto(
                    id=internal_id,
                    provider="panoramax",
                    image_url=str(image_href),
                    viewer_url=viewer_url,
                    lat=round(p_lat, 6),
                    lng=round(p_lng, 6),
                    distance_m=round(dist, 1),
                    compass_angle_deg=compass_deg,
                    is_panorama_360=is_pano,
                    captured_at=str(props.get("datetime") or "") or None,
                    attribution=attribution or "Panoramax",
                )
            )
        return photos
