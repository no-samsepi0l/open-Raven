"""Provider street-level Mapillary Graph API v4 (gratuit via MAPILLARY_ACCESS_TOKEN optionnel)."""

from __future__ import annotations

import logging
import re

import httpx

from backend.providers.base import StreetImageryProvider, bbox_from_radius, haversine_m
from backend.schemas.investigation import StreetPhoto

logger = logging.getLogger(__name__)

MAPILLARY_IMAGES_URL = "https://graph.mapillary.com/images"
# Contrainte stricte Mapillary Graph API v4 : emprise bbox < 0.01° de côté
MAPILLARY_MAX_HALF_SPAN_DEG = 0.0045
_SAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")


class MapillaryProvider(StreetImageryProvider):
    """Interroge Mapillary Graph API v4 uniquement si MAPILLARY_ACCESS_TOKEN est configuré."""

    name = "mapillary"

    def __init__(
        self,
        access_token: str = "",
        user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    ) -> None:
        self._token = access_token.strip()
        self._user_agent = user_agent

    def is_available(self) -> bool:
        return bool(self._token)

    @staticmethod
    def build_clamped_bbox(lat: float, lng: float, radius_m: int) -> tuple[float, float, float, float]:
        """Garantit une bbox strictement inférieure à 0.01° par côté (règle API Mapillary v4)."""
        min_lng, min_lat, max_lng, max_lat = bbox_from_radius(lat, lng, float(radius_m))
        half_lng = min((max_lng - min_lng) / 2.0, MAPILLARY_MAX_HALF_SPAN_DEG)
        half_lat = min((max_lat - min_lat) / 2.0, MAPILLARY_MAX_HALF_SPAN_DEG)
        return (
            max(-180.0, lng - half_lng),
            max(-90.0, lat - half_lat),
            min(180.0, lng + half_lng),
            min(90.0, lat + half_lat),
        )

    async def search_nearby(
        self,
        lat: float,
        lng: float,
        radius_m: int,
        *,
        preferred_azimuth_deg: float | None = None,
        limit: int = 6,
    ) -> list[StreetPhoto]:
        if not self.is_available():
            return []

        min_lng, min_lat, max_lng, max_lat = self.build_clamped_bbox(lat, lng, radius_m)
        bbox_param = f"{min_lng:.6f},{min_lat:.6f},{max_lng:.6f},{max_lat:.6f}"
        headers = {"User-Agent": self._user_agent}

        async with httpx.AsyncClient(timeout=httpx.Timeout(14.0, connect=6.0), headers=headers) as client:
            resp = await client.get(
                MAPILLARY_IMAGES_URL,
                params={
                    "bbox": bbox_param,
                    "fields": "id,geometry,compass_angle,is_pano,thumb_1024_url,captured_at",
                    "limit": max(6, min(20, limit * 2)),
                    "access_token": self._token,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        return self.parse_graph_response(data, center_lat=lat, center_lng=lng, radius_m=radius_m)

    @staticmethod
    def parse_graph_response(
        data: dict,
        *,
        center_lat: float,
        center_lng: float,
        radius_m: int,
    ) -> list[StreetPhoto]:
        items = data.get("data") or []
        photos: list[StreetPhoto] = []

        for item in items:
            thumb_url = item.get("thumb_1024_url")
            raw_id = str(item.get("id") or "")
            coords = (item.get("geometry") or {}).get("coordinates") or []
            if not thumb_url or not raw_id or len(coords) < 2:
                continue

            p_lng, p_lat = float(coords[0]), float(coords[1])
            dist = haversine_m(center_lat, center_lng, p_lat, p_lng)
            if dist > radius_m * 1.15:
                continue

            safe_suffix = _SAFE_ID_CHARS.sub("", raw_id)[:24]
            internal_id = f"mly_{safe_suffix}"

            angle = item.get("compass_angle")
            compass_deg = round(float(angle) % 360.0, 1) if angle is not None else None
            captured = item.get("captured_at")
            captured_str = str(captured) if captured is not None else None

            photos.append(
                StreetPhoto(
                    id=internal_id,
                    provider="mapillary",
                    image_url=str(thumb_url),
                    viewer_url=f"https://www.mapillary.com/app/?pKey={raw_id}",
                    lat=round(p_lat, 6),
                    lng=round(p_lng, 6),
                    distance_m=round(dist, 1),
                    compass_angle_deg=compass_deg,
                    is_panorama_360=bool(item.get("is_pano", False)),
                    captured_at=captured_str,
                    attribution="Mapillary Contributors (CC BY-SA)",
                )
            )
        return photos
