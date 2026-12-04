"""Opt-in multi-region street-level provider backed by the optional `streetlevel` package."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import math
import re
from typing import Any

from backend.providers.base import StreetImageryProvider, azimuth_delta, haversine_m
from backend.schemas.investigation import StreetPhoto

logger = logging.getLogger(__name__)

_SAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")

_PROVIDER_PREFIX: dict[str, str] = {
    "mapy_cz": "mapy",
    "naver_street": "naver",
    "kakao_roadview": "kakao",
    "apple_look_around": "apple",
}

_PROVIDER_ATTRIBUTION: dict[str, str] = {
    "mapy_cz": "Mapy.cz Panorama (via streetlevel)",
    "naver_street": "Naver Street View (via streetlevel)",
    "kakao_roadview": "Kakao Roadview (via streetlevel)",
    "apple_look_around": "Apple Look Around (via streetlevel)",
}


def _get_field(item: Any, *names: str) -> Any:
    """Read the first non-None attribute or dict key from an item (preserving numeric 0.0)."""
    if isinstance(item, dict):
        for name in names:
            if name in item and item[name] is not None:
                return item[name]
        return None
    for name in names:
        value = getattr(item, name, None)
        if value is not None:
            return value
    return None


def _format_captured_at(raw: Any) -> str | None:
    """Format a streetlevel date/datetime/CaptureDate object or string into an ISO-like string."""
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or None
    isoformat = getattr(raw, "isoformat", None)
    if callable(isoformat):
        try:
            text = str(isoformat()).strip()
            return text or None
        except Exception:
            pass
    year = getattr(raw, "year", None)
    month = getattr(raw, "month", None)
    if year is not None and month is not None:
        day = getattr(raw, "day", None)
        try:
            if day is not None:
                return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
            return f"{int(year):04d}-{int(month):02d}"
        except (TypeError, ValueError):
            pass
    text = str(raw).strip()
    return text or None


def _build_default_viewer_url(provider_name: str, raw_id: str, lat: float, lng: float) -> str:
    """Build a direct web viewer link for the given streetlevel backend."""
    if provider_name == "mapy_cz":
        return f"https://en.mapy.cz/zakladni?x={lng:.6f}&y={lat:.6f}&z=17&pano=1&pid={raw_id}"
    if provider_name == "naver_street":
        return f"https://map.naver.com/p?c=17.00,0,0,0,dh&p={raw_id}"
    if provider_name == "kakao_roadview":
        return f"https://map.kakao.com/link/roadview/{lat:.6f},{lng:.6f}"
    if provider_name == "apple_look_around":
        return f"https://maps.apple.com/?ll={lat:.6f},{lng:.6f}&t=m"
    return f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lng:.6f}#map=18/{lat:.6f}/{lng:.6f}"


def _extract_heading_deg(item: Any) -> float | None:
    """Extract compass azimuth in degrees [0, 360) from a streetlevel panorama or test object."""
    raw_deg = _get_field(item, "compass_angle_deg", "heading", "azimuth", "yaw_deg")
    if raw_deg is not None:
        try:
            return round(float(raw_deg) % 360.0, 1)
        except (TypeError, ValueError):
            return None

    raw_rad = _get_field(item, "heading_rad", "yaw_rad")
    if raw_rad is not None:
        try:
            return round(math.degrees(float(raw_rad)) % 360.0, 1)
        except (TypeError, ValueError):
            return None
    return None


class StreetlevelPluginProvider(StreetImageryProvider):
    """
    Optional opt-in street-level connector dispatching to the `streetlevel` package:
      - Central Europe -> `streetlevel.mapy` (`mapy_cz`)
      - South Korea -> `streetlevel.naver` (`naver_street`) & `streetlevel.kakao` (`kakao_roadview`)
      - Global fallback -> `streetlevel.lookaround` (`apple_look_around`)
    """

    name = "streetlevel_plugin"

    def __init__(
        self,
        *,
        enabled: bool = False,
        user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    ) -> None:
        self._enabled = bool(enabled)
        self._user_agent = user_agent

    @property
    def enabled(self) -> bool:
        """Return whether the user explicitly opted into the streetlevel plugin."""
        return self._enabled

    @staticmethod
    def is_package_installed() -> bool:
        """Return True if the optional `streetlevel` package is installed in this environment."""
        return importlib.util.find_spec("streetlevel") is not None

    def is_available(self) -> bool:
        """Available ONLY when explicitly enabled AND `streetlevel` is installed."""
        return self._enabled and self.is_package_installed()

    @staticmethod
    def select_region_backends(lat: float, lng: float) -> list[str]:
        """Select ordered streetlevel backends based on geographic region with global Look Around fallback."""
        if 48.0 <= lat <= 51.5 and 11.5 <= lng <= 19.5:
            return ["mapy_cz", "apple_look_around"]
        if 33.0 <= lat <= 38.8 and 124.5 <= lng <= 131.0:
            return ["naver_street", "kakao_roadview", "apple_look_around"]
        return ["apple_look_around"]

    @staticmethod
    def normalize_panorama_item(
        item: Any,
        *,
        provider_name: str,
        center_lat: float,
        center_lng: float,
    ) -> StreetPhoto | None:
        """Normalize a `streetlevel` panorama object or test dict into a typed StreetPhoto."""
        if item is None:
            return None

        raw_id = _get_field(item, "id", "pano_id", "panoid")
        if raw_id is None:
            return None
        raw_id_str = str(raw_id).strip()
        safe_id = _SAFE_ID_CHARS.sub("", raw_id_str)[:24]
        if not safe_id:
            return None

        raw_lat = _get_field(item, "lat", "latitude")
        raw_lng = _get_field(item, "lng", "lon", "longitude")
        if raw_lat is None or raw_lng is None:
            return None
        try:
            p_lat = float(raw_lat)
            p_lng = float(raw_lng)
        except (TypeError, ValueError):
            return None
        if not (-90.0 <= p_lat <= 90.0 and -180.0 <= p_lng <= 180.0):
            return None

        dist = haversine_m(center_lat, center_lng, p_lat, p_lng)

        viewer_url = _get_field(item, "viewer_url")
        if not viewer_url:
            permalink_fn = getattr(item, "permalink", None)
            if callable(permalink_fn):
                try:
                    viewer_url = str(permalink_fn()).strip()
                except Exception:
                    viewer_url = None
        viewer_url_str = str(viewer_url).strip() if viewer_url else _build_default_viewer_url(
            provider_name, raw_id_str, p_lat, p_lng
        )

        raw_img = _get_field(item, "image_url", "thumb_url", "thumbnail_url", "preview_url", "tile_url", "url")
        image_url_str = str(raw_img).strip() if raw_img else ""
        if image_url_str.startswith("//"):
            image_url_str = "https:" + image_url_str
        if not image_url_str:
            image_url_str = viewer_url_str

        raw_is_pano = _get_field(item, "is_panorama_360", "is_pano")
        is_pano = True if raw_is_pano is None else bool(raw_is_pano)

        prefix = _PROVIDER_PREFIX.get(provider_name, "sl")
        attribution = str(
            _get_field(item, "attribution") or _PROVIDER_ATTRIBUTION.get(provider_name, f"{provider_name} (via streetlevel)")
        )
        captured_at = _format_captured_at(_get_field(item, "captured_at", "date", "timestamp"))

        return StreetPhoto(
            id=f"{prefix}_{safe_id}",
            provider=provider_name,  # type: ignore[arg-type]
            image_url=image_url_str,
            viewer_url=viewer_url_str,
            lat=round(p_lat, 6),
            lng=round(p_lng, 6),
            distance_m=round(dist, 1),
            compass_angle_deg=_extract_heading_deg(item),
            is_panorama_360=is_pano,
            captured_at=captured_at,
            attribution=attribution,
        )

    @staticmethod
    def _query_backend_sync(backend: str, lat: float, lng: float, radius_m: int) -> list[Any]:
        """Synchronously query a single `streetlevel` submodule (executed inside `asyncio.to_thread`)."""
        if backend == "mapy_cz":
            from streetlevel import mapy  # type: ignore[import-not-found]

            try:
                pano = mapy.find_panorama(lat, lng, radius=max(50.0, float(radius_m)))
            except TypeError:
                pano = mapy.find_panorama(lat, lng)
            return [pano] if pano is not None else []

        if backend == "naver_street":
            from streetlevel import naver  # type: ignore[import-not-found]

            pano = naver.find_panorama(lat, lng)
            return [pano] if pano is not None else []

        if backend == "kakao_roadview":
            from streetlevel import kakao  # type: ignore[import-not-found]

            pano = kakao.find_panorama(lat, lng)
            return [pano] if pano is not None else []

        if backend == "apple_look_around":
            from streetlevel import lookaround  # type: ignore[import-not-found]

            tile = lookaround.get_coverage_tile_by_latlon(lat, lng)
            if tile is None:
                return []
            panos = getattr(tile, "panos", None)
            if panos is None:
                return [tile] if getattr(tile, "id", None) is not None else []
            return list(panos)

        return []

    def _search_sync(self, lat: float, lng: float, radius_m: int, limit: int) -> list[StreetPhoto]:
        """Run region-aware backend dispatch synchronously inside a worker thread."""
        backends = self.select_region_backends(lat, lng)
        max_dist = float(radius_m) * 1.25
        collected: list[StreetPhoto] = []
        seen_ids: set[str] = set()

        for backend in backends:
            try:
                raw_items = self._query_backend_sync(backend, lat, lng, radius_m)
            except Exception as exc:
                logger.debug("streetlevel backend %s unavailable around (%s,%s): %s", backend, lat, lng, exc)
                continue

            for item in raw_items:
                photo = self.normalize_panorama_item(
                    item,
                    provider_name=backend,
                    center_lat=lat,
                    center_lng=lng,
                )
                if photo is None or photo.id in seen_ids or photo.distance_m > max_dist:
                    continue
                seen_ids.add(photo.id)
                collected.append(photo)

            if len(collected) >= limit:
                break

        collected.sort(key=lambda photo: photo.distance_m)
        return collected[:limit]

    async def search_nearby(
        self,
        lat: float,
        lng: float,
        radius_m: int,
        *,
        preferred_azimuth_deg: float | None = None,
        limit: int = 6,
    ) -> list[StreetPhoto]:
        """Search region-matched `streetlevel` backends inside `asyncio.to_thread` when opted-in."""
        if not self.is_available() or limit <= 0:
            return []

        try:
            photos = await asyncio.to_thread(self._search_sync, lat, lng, int(radius_m), int(limit))
        except Exception as exc:
            logger.debug("streetlevel plugin error around (%s,%s): %s", lat, lng, exc)
            return []

        for photo in photos:
            photo.azimuth_delta_deg = azimuth_delta(photo.compass_angle_deg, preferred_azimuth_deg)
        return photos[:limit]
