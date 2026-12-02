"""Free Panoramax STAC API street-level provider (https://api.panoramax.xyz/api/search, no key)."""

from __future__ import annotations

import hashlib
import logging

import httpx

from backend.providers.base import StreetImageryProvider, bbox_from_radius, haversine_m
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

        return self.parse_stac_response(data, center_lat=lat, center_lng=lng, radius_m=radius_m)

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
            compass_deg = round(float(azimuth) % 360.0, 1) if azimuth is not None else None

            interior = props.get("pers:interior_orientation") or {}
            fov = interior.get("field_of_view")
            is_pano = bool(fov is not None and float(fov) >= 300.0)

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
