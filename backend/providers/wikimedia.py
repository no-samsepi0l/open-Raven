"""Provider gratuit Wikimedia Commons Geosearch API (monuments, places et façades, 0 clé)."""

from __future__ import annotations

import logging
import re

import httpx

from backend.providers.base import StreetImageryProvider, haversine_m
from backend.schemas.investigation import StreetPhoto

logger = logging.getLogger(__name__)

WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_STREET_TITLE_KEYWORDS = (
    "ceiling",
    "fresco",
    "fresque",
    "chapel",
    "interior",
    "intérieur",
    "altar",
    "autel",
    "painting",
    "tableau",
    "portrait",
    "bust",
    "statue",
    "plafond",
    "mosaik",
    "mosaic",
    "crypt",
    "manuscript",
    "coat of arms",
    "blason",
    "diagram",
    "floor plan",
    "plan de",
    "map of",
    "carte de",
    "logo",
)


class WikimediaCommonsProvider(StreetImageryProvider):
    """Recherche les photographies géolocalisées sur Wikimedia Commons (namespace 6, gratuit, 0 clé)."""

    name = "wikimedia"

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
        clamped_radius = max(10, min(10000, int(radius_m)))
        headers = {"User-Agent": self._user_agent}

        async with httpx.AsyncClient(timeout=httpx.Timeout(14.0, connect=6.0), headers=headers) as client:
            resp = await client.get(
                WIKIMEDIA_API_URL,
                params={
                    "action": "query",
                    "generator": "geosearch",
                    "ggsnamespace": "6",
                    "ggscoord": f"{lat:.6f}|{lng:.6f}",
                    "ggsradius": str(clamped_radius),
                    "ggslimit": str(max(6, min(20, limit * 2))),
                    "prop": "imageinfo|coordinates",
                    "iiprop": "url|mime|timestamp|extmetadata",
                    "iiurlwidth": "1024",
                    "format": "json",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        return self.parse_geosearch_response(data, center_lat=lat, center_lng=lng, radius_m=clamped_radius)

    @staticmethod
    def parse_geosearch_response(
        data: dict,
        *,
        center_lat: float,
        center_lng: float,
        radius_m: int,
    ) -> list[StreetPhoto]:
        pages = (data.get("query") or {}).get("pages") or {}
        photos: list[StreetPhoto] = []

        for page_id, page in pages.items():
            infos = page.get("imageinfo") or []
            coords = page.get("coordinates") or []
            if not infos or not coords:
                continue

            title_lower = str(page.get("title") or "").lower()
            if any(kw in title_lower for kw in _NON_STREET_TITLE_KEYWORDS):
                continue

            info = infos[0]
            mime = str(info.get("mime") or "").lower()
            if mime not in ALLOWED_MIMES:
                continue

            image_url = info.get("thumburl") or info.get("url")
            if not image_url:
                continue

            p_lat = float(coords[0].get("lat"))
            p_lng = float(coords[0].get("lon"))
            dist = haversine_m(center_lat, center_lng, p_lat, p_lng)
            if dist > radius_m * 1.15:
                continue

            extmeta = info.get("extmetadata") or {}
            artist_raw = str((extmeta.get("Artist") or {}).get("value") or "")
            artist_clean = _HTML_TAG_RE.sub("", artist_raw).strip()[:80]
            license_short = str((extmeta.get("LicenseShortName") or {}).get("value") or "").strip()[:40]
            attribution = " — ".join(p for p in ("Wikimedia Commons", artist_clean, license_short) if p)

            # Azimut optionnel parfois présent dans GPSImgDirection (extmetadata)
            heading_raw = (extmeta.get("GPSImgDirection") or {}).get("value")
            compass_deg = None
            if heading_raw is not None:
                try:
                    compass_deg = round(float(heading_raw) % 360.0, 1)
                except (TypeError, ValueError):
                    compass_deg = None

            safe_pid = "".join(ch for ch in str(page_id) if ch.isalnum())[:20] or "0"
            photos.append(
                StreetPhoto(
                    id=f"wiki_{safe_pid}",
                    provider="wikimedia",
                    image_url=str(image_url),
                    viewer_url=str(info.get("descriptionurl") or image_url),
                    lat=round(p_lat, 6),
                    lng=round(p_lng, 6),
                    distance_m=round(dist, 1),
                    compass_angle_deg=compass_deg,
                    is_panorama_360=False,
                    captured_at=str(info.get("timestamp") or "") or None,
                    attribution=attribution,
                )
            )
        return photos
