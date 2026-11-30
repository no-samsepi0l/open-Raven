"""Connecteur gratuit sans clé KartaView / OpenStreetCam (API v2.0 publique) pour l'imagerie street-level."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from backend.providers.base import StreetImageryProvider, azimuth_delta, haversine_m
from backend.schemas.investigation import StreetPhoto

logger = logging.getLogger(__name__)

KARTAVIEW_NEARBY_URL = "https://api.openstreetcam.org/2.0/photo/"


class KartaViewProvider(StreetImageryProvider):
    """Recherche d'images street-level ouvertes mondiales via KartaView (0 € / aucune clé API)."""

    name = "kartaview"

    def __init__(self, *, user_agent: str = "OpenRaven-GEOINT/1.0") -> None:
        self._user_agent = user_agent

    def is_available(self) -> bool:
        return True

    @staticmethod
    def parse_kartaview_response(
        payload: dict[str, Any],
        *,
        center_lat: float,
        center_lng: float,
        radius_m: int,
    ) -> list[StreetPhoto]:
        result = payload.get("result") or {}
        items = result.get("data") if isinstance(result, dict) else None
        if not isinstance(items, list):
            return []

        photos: list[StreetPhoto] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                lat = float(item.get("lat"))
                lng = float(item.get("lng"))
            except (TypeError, ValueError):
                continue

            dist = haversine_m(center_lat, center_lng, lat, lng)
            if dist > radius_m * 1.35:
                continue

            img_url = str(
                item.get("fileurlProc")
                or item.get("fileurlLTh")
                or item.get("fileurlTh")
                or ""
            ).strip()
            if not img_url:
                continue
            if img_url.startswith("//"):
                img_url = "https:" + img_url

            raw_id = str(item.get("id") or item.get("sequenceId") or "").strip()
            if not raw_id:
                continue

            heading: float | None = None
            raw_heading = item.get("heading")
            if raw_heading is not None:
                try:
                    heading = float(raw_heading) % 360.0
                except (TypeError, ValueError):
                    heading = None

            is_pano = str(item.get("projection") or "").upper() in ("SPHERE", "EQUIRECTANGULAR", "CYLINDER")
            seq_id = str(item.get("sequenceId") or "")
            seq_idx = str(item.get("sequenceIndex") or "0")
            viewer = (
                f"https://kartaview.org/details/{seq_id}/{seq_idx}/track-info"
                if seq_id
                else f"https://kartaview.org/map/@{lat:.6f},{lng:.6f},17z"
            )

            photos.append(
                StreetPhoto(
                    id=f"kv_{raw_id}",
                    provider="kartaview",
                    image_url=img_url,
                    viewer_url=viewer,
                    lat=round(lat, 6),
                    lng=round(lng, 6),
                    distance_m=round(dist, 1),
                    compass_angle_deg=heading,
                    is_panorama_360=is_pano,
                    captured_at=str(item.get("shotDate") or "") or None,
                    attribution="KartaView CC BY-SA 4.0",
                )
            )
        return photos

    async def search_nearby(
        self,
        lat: float,
        lng: float,
        radius_m: int,
        *,
        preferred_azimuth_deg: float | None = None,
        limit: int = 6,
    ) -> list[StreetPhoto]:
        params = {
            "lat": round(lat, 6),
            "lng": round(lng, 6),
            "radius": max(30, min(500, int(radius_m))),
            "itemsPerPage": max(4, min(50, limit * 2)),
            "page": 1,
        }
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(8.0, connect=4.0),
                follow_redirects=True,
                headers={"User-Agent": self._user_agent},
            ) as client:
                resp = await client.get(KARTAVIEW_NEARBY_URL, params=params)
                if resp.status_code != 200:
                    return []
                photos = self.parse_kartaview_response(
                    resp.json(),
                    center_lat=lat,
                    center_lng=lng,
                    radius_m=radius_m,
                )
                for p in photos:
                    p.azimuth_delta_deg = azimuth_delta(p.compass_angle_deg, preferred_azimuth_deg)
                return photos[:limit]
        except Exception as exc:
            logger.debug("KartaView indisponible autour de (%s,%s) : %s", lat, lng, exc)
            return []
