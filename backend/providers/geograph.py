"""Free keyless Geograph Britain & Ireland geotagged street/landscape photo provider."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from backend.providers.base import StreetImageryProvider, azimuth_delta, haversine_m
from backend.schemas.investigation import StreetPhoto

logger = logging.getLogger(__name__)

GEOGRAPH_API_URL = "https://api.geograph.org.uk/syndicator.php"

# Fast UK & Ireland coverage bounding box (avoids unnecessary network calls elsewhere)
UK_IRELAND_MIN_LAT = 49.5
UK_IRELAND_MAX_LAT = 61.2
UK_IRELAND_MIN_LNG = -11.0
UK_IRELAND_MAX_LNG = 2.2

_SAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_PHOTO_URL_ID_RE = re.compile(r"/photo/(\d+)")
_IMG_SRC_RE = re.compile(r"""src=["']([^"']+)["']""", re.IGNORECASE)

_CARDINAL_TO_DEG: dict[str, float] = {
    "N": 0.0,
    "NNE": 22.5,
    "NE": 45.0,
    "ENE": 67.5,
    "E": 90.0,
    "ESE": 112.5,
    "SE": 135.0,
    "SSE": 157.5,
    "S": 180.0,
    "SSW": 202.5,
    "SW": 225.0,
    "WSW": 247.5,
    "W": 270.0,
    "WNW": 292.5,
    "NW": 315.0,
    "NNW": 337.5,
}


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    """Return the first non-None value for the given keys (preserving numeric 0.0)."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _extract_geograph_id(item: dict[str, Any]) -> str:
    """Extract a clean alphanumeric Geograph photo identifier."""
    for key in ("gridimage_id", "id", "guid", "link"):
        raw = item.get(key)
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        match = _PHOTO_URL_ID_RE.search(text)
        if match:
            return match.group(1)
        cleaned = _SAFE_ID_CHARS.sub("", text)[:24]
        if cleaned:
            return cleaned
    return ""


def _parse_direction_deg(raw: Any) -> float | None:
    """Parse numeric degrees or cardinal compass directions (ignoring negative sentinel values)."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return round(val % 360.0, 1) if val >= 0.0 else None
    text = str(raw).strip().upper()
    if not text:
        return None
    if text in _CARDINAL_TO_DEG:
        return _CARDINAL_TO_DEG[text]
    try:
        val = float(text)
        return round(val % 360.0, 1) if val >= 0.0 else None
    except ValueError:
        return None


def _extract_image_url(item: dict[str, Any]) -> str:
    """Extract the best available Geograph image or thumbnail URL."""
    for key in ("image_url", "image", "full_url", "src", "thumb", "thumbnail"):
        raw = item.get(key)
        if raw is None:
            continue
        url = str(raw).strip()
        if not url:
            continue
        if url.startswith("//"):
            return "https:" + url
        if url.startswith(("http://", "https://")):
            return url

    thumb_tag = item.get("thumbTag")
    if isinstance(thumb_tag, str):
        match = _IMG_SRC_RE.search(thumb_tag)
        if match:
            url = match.group(1).strip()
            if url.startswith("//"):
                return "https:" + url
            if url.startswith(("http://", "https://")):
                return url
    return ""


class GeographProvider(StreetImageryProvider):
    """Query the free keyless Geograph Britain & Ireland geotagged photo archive."""

    name = "geograph"

    def __init__(
        self,
        *,
        user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    ) -> None:
        self._user_agent = user_agent

    def is_available(self) -> bool:
        return True

    @staticmethod
    def is_in_coverage_bbox(lat: float, lng: float) -> bool:
        """Return True only when coordinates fall within the UK & Ireland coverage bounding box."""
        return (
            UK_IRELAND_MIN_LAT <= lat <= UK_IRELAND_MAX_LAT
            and UK_IRELAND_MIN_LNG <= lng <= UK_IRELAND_MAX_LNG
        )

    @staticmethod
    def parse_geograph_response(
        payload: dict[str, Any],
        *,
        center_lat: float,
        center_lng: float,
        radius_m: float,
        limit: int = 8,
    ) -> list[StreetPhoto]:
        """Parse a Geograph syndicator JSON payload into strictly radius-filtered StreetPhoto items."""
        if not isinstance(payload, dict) or limit <= 0:
            return []

        raw_items = payload.get("items")
        if not isinstance(raw_items, list):
            raw_items = payload.get("results")
        if not isinstance(raw_items, list):
            raw_items = payload.get("rows")
        if not isinstance(raw_items, list):
            return []

        max_radius = max(0.0, float(radius_m))
        photos: list[StreetPhoto] = []
        seen_ids: set[str] = set()

        for item in raw_items:
            if not isinstance(item, dict):
                continue

            raw_lat = _first_present(item, "lat", "latitude", "wgs84_lat", "geo:lat")
            raw_lng = _first_present(item, "lng", "long", "lon", "longitude", "wgs84_long", "geo:long")
            if raw_lat is None or raw_lng is None:
                continue
            try:
                p_lat = float(raw_lat)
                p_lng = float(raw_lng)
            except (TypeError, ValueError):
                continue
            if not (-90.0 <= p_lat <= 90.0 and -180.0 <= p_lng <= 180.0):
                continue

            dist = haversine_m(center_lat, center_lng, p_lat, p_lng)
            if dist > max_radius:
                continue

            gid = _extract_geograph_id(item)
            if not gid:
                continue
            photo_id = f"geog_{gid}"
            if photo_id in seen_ids:
                continue

            image_url = _extract_image_url(item)
            if not image_url:
                continue

            viewer_url = str(item.get("link") or item.get("url") or "").strip()
            if not viewer_url:
                viewer_url = f"https://www.geograph.org.uk/photo/{gid}"

            compass_deg = _parse_direction_deg(
                _first_present(item, "compass_angle", "heading", "view_direction", "direction")
            )

            author = str(item.get("author") or item.get("realname") or item.get("photographer") or "").strip()[:80]
            licence = str(item.get("licence") or item.get("license") or "CC BY-SA 2.0").strip()[:40]
            attribution = " — ".join(part for part in ("Geograph Britain & Ireland", author, licence) if part)

            captured_raw = _first_present(item, "taken", "date", "pubDate", "published")
            captured_at = str(captured_raw).strip() if captured_raw is not None else ""

            seen_ids.add(photo_id)
            photos.append(
                StreetPhoto(
                    id=photo_id,
                    provider="geograph",
                    image_url=image_url,
                    viewer_url=viewer_url,
                    lat=round(p_lat, 6),
                    lng=round(p_lng, 6),
                    distance_m=round(dist, 1),
                    compass_angle_deg=compass_deg,
                    is_panorama_360=False,
                    captured_at=captured_at or None,
                    attribution=attribution,
                )
            )

        photos.sort(key=lambda photo: photo.distance_m)
        return photos[: int(limit)]

    async def search_nearby(
        self,
        lat: float,
        lng: float,
        radius_m: int,
        *,
        preferred_azimuth_deg: float | None = None,
        limit: int = 6,
    ) -> list[StreetPhoto]:
        """Search Geograph Britain & Ireland within UK/IE bounds, returning [] immediately elsewhere."""
        if not self.is_in_coverage_bbox(lat, lng):
            return []

        params = {
            "format": "JSON",
            "q": f"{lat:.6f},{lng:.6f}",
            "perpage": str(max(4, min(30, int(limit) * 2))),
        }
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(8.0, connect=4.0),
                follow_redirects=True,
                headers={"User-Agent": self._user_agent, "Accept": "application/json"},
            ) as client:
                resp = await client.get(GEOGRAPH_API_URL, params=params)
                if resp.status_code != 200:
                    logger.debug("Geograph HTTP %s around (%s,%s)", resp.status_code, lat, lng)
                    return []
                payload = resp.json()
                if not isinstance(payload, dict):
                    return []
                photos = self.parse_geograph_response(
                    payload,
                    center_lat=lat,
                    center_lng=lng,
                    radius_m=float(radius_m),
                    limit=limit,
                )
                for photo in photos:
                    photo.azimuth_delta_deg = azimuth_delta(photo.compass_angle_deg, preferred_azimuth_deg)
                return photos
        except Exception as exc:
            logger.debug("Geograph unavailable around (%s,%s): %s", lat, lng, exc)
            return []
