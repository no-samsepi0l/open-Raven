"""Mapillary Graph API v4 street-level provider (free via optional MAPILLARY_ACCESS_TOKEN)."""

from __future__ import annotations

import asyncio
from collections import Counter
import logging
import re
from typing import Any

import httpx

from backend.providers.base import StreetImageryProvider, azimuth_delta, bbox_from_radius, haversine_m
from backend.schemas.investigation import StreetPhoto
from backend.tools.mvt_pmtiles import decode_mvt_tile, latlng_to_tile_xy

logger = logging.getLogger(__name__)

MAPILLARY_IMAGES_URL = "https://graph.mapillary.com/images"
MAPILLARY_VTP_TEMPLATE = "https://tiles.mapillary.com/maps/vtp/{tileset}/2/14/{x}/{y}"
# Strict Mapillary Graph API v4 constraint: bbox extent < 0.01° per side
MAPILLARY_MAX_HALF_SPAN_DEG = 0.0045
_SAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")


class MapillaryProvider(StreetImageryProvider):
    """Query Mapillary Graph API v4 only when MAPILLARY_ACCESS_TOKEN is configured."""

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
        """Ensure a bbox strictly smaller than 0.01° per side (Mapillary API v4 rule)."""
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
                    "limit": max(6, min(60, limit * 2)),
                    "access_token": self._token,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        photos = self.parse_graph_response(data, center_lat=lat, center_lng=lng, radius_m=radius_m)
        if preferred_azimuth_deg is not None:
            for photo in photos:
                photo.azimuth_delta_deg = azimuth_delta(photo.compass_angle_deg, preferred_azimuth_deg)
        return photos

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
            compass_deg = None
            if angle is not None:
                try:
                    compass_deg = round(float(angle) % 360.0, 1)
                except (TypeError, ValueError):
                    compass_deg = None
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

    async def fetch_vtp_features(
        self,
        lat: float,
        lng: float,
        *,
        radius_m: float = 350.0,
        tileset: str = "mly_map_feature_traffic_sign",
        limit: int = 30,
    ) -> list[dict[str, object]]:
        """
        Fetch and decode Mapillary v4 z=14 Vector Tiles (`mly1_public`, `mly_map_feature_traffic_sign`,
        or `mly_map_feature_point`) using the pure-Python MVT decoder when a token is configured.
        """
        if not self.is_available():
            return []
        tx, ty = latlng_to_tile_xy(lat, lng, 14)
        url = MAPILLARY_VTP_TEMPLATE.format(tileset=tileset, x=tx, y=ty)
        headers = {"User-Agent": self._user_agent}
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0), headers=headers) as client:
                resp = await client.get(url, params={"access_token": self._token})
                if resp.status_code != 200 or not resp.content:
                    return []
                layers = decode_mvt_tile(resp.content, z=14, x=tx, y=ty)
        except Exception as exc:
            logger.debug("Mapillary VTP fetch failed (%s): %s", tileset, exc)
            return []

        results: list[dict[str, object]] = []
        for layer_name, feats in layers.items():
            for feat in feats:
                plat = float(feat["lat"])
                plng = float(feat["lng"])
                dist_m = haversine_m(lat, lng, plat, plng)
                if dist_m > radius_m * 1.15:
                    continue
                props = feat.get("properties") or {}
                results.append(
                    {
                        "layer": layer_name,
                        "value": str(props.get("value") or props.get("id") or ""),
                        "lat": plat,
                        "lng": plng,
                        "distance_m": round(dist_m, 1),
                        "properties": props,
                    }
                )
        results.sort(key=lambda item: float(item["distance_m"]))
        return results[:limit]

    async def fetch_vtp_coverage_and_objects(
        self,
        lat: float,
        lng: float,
        *,
        radius_m: float = 350.0,
    ) -> dict[str, Any]:
        """
        Query Mapillary v4 Vector Tiles in parallel across coverage (`mly1_public`),
        traffic signs (`mly_map_feature_traffic_sign`), and street furniture points
        (`mly_map_feature_point`), strictly filtering by `radius_m` via haversine distance.
        """
        if not self.is_available():
            return {
                "configured": False,
                "has_coverage": False,
                "coverage_count": 0,
                "coverage_points": 0,
                "traffic_signs": {},
                "street_furniture": {},
                "map_features": {},
                "nearest_features": [],
            }

        max_radius = max(0.0, float(radius_m))
        raw_coverage, raw_signs, raw_points = await asyncio.gather(
            self.fetch_vtp_features(lat, lng, radius_m=max_radius, tileset="mly1_public", limit=100),
            self.fetch_vtp_features(lat, lng, radius_m=max_radius, tileset="mly_map_feature_traffic_sign", limit=60),
            self.fetch_vtp_features(lat, lng, radius_m=max_radius, tileset="mly_map_feature_point", limit=60),
            return_exceptions=True,
        )

        def _filter_within_radius(raw_batch: Any) -> list[dict[str, Any]]:
            if isinstance(raw_batch, Exception) or not isinstance(raw_batch, list):
                return []
            filtered: list[dict[str, Any]] = []
            for feat in raw_batch:
                if not isinstance(feat, dict):
                    continue
                try:
                    plat = float(feat["lat"])
                    plng = float(feat["lng"])
                except (KeyError, TypeError, ValueError):
                    continue
                dist_m = haversine_m(lat, lng, plat, plng)
                if dist_m > max_radius:
                    continue
                props = feat.get("properties") if isinstance(feat.get("properties"), dict) else {}
                value = str(feat.get("value") or props.get("value") or "").strip()
                layer = str(feat.get("layer") or "").strip()
                filtered.append(
                    {
                        "layer": layer,
                        "value": value,
                        "lat": round(plat, 6),
                        "lng": round(plng, 6),
                        "distance_m": round(dist_m, 1),
                    }
                )
            return filtered

        coverage_items = _filter_within_radius(raw_coverage)
        sign_items = _filter_within_radius(raw_signs)
        point_items = _filter_within_radius(raw_points)

        sign_counts: Counter[str] = Counter()
        for item in sign_items:
            key = item["value"] or item["layer"] or "unknown"
            sign_counts[key] += 1

        furniture_counts: Counter[str] = Counter()
        for item in point_items:
            key = item["value"] or item["layer"] or "unknown"
            furniture_counts[key] += 1

        nearest_candidates: list[dict[str, Any]] = []
        for item in sign_items:
            nearest_candidates.append(
                {
                    "category": "traffic_sign",
                    "value": item["value"] or item["layer"] or "unknown",
                    "layer": item["layer"],
                    "lat": item["lat"],
                    "lng": item["lng"],
                    "distance_m": item["distance_m"],
                }
            )
        for item in point_items:
            nearest_candidates.append(
                {
                    "category": "street_furniture",
                    "value": item["value"] or item["layer"] or "unknown",
                    "layer": item["layer"],
                    "lat": item["lat"],
                    "lng": item["lng"],
                    "distance_m": item["distance_m"],
                }
            )
        nearest_candidates.sort(key=lambda item: float(item["distance_m"]))

        traffic_signs_summary = dict(sign_counts.most_common(20))
        street_furniture_summary = dict(furniture_counts.most_common(20))
        coverage_count = len(coverage_items)

        return {
            "configured": True,
            "has_coverage": coverage_count > 0,
            "coverage_count": coverage_count,
            "coverage_points": coverage_count,
            "traffic_signs": traffic_signs_summary,
            "street_furniture": street_furniture_summary,
            "map_features": dict(street_furniture_summary),
            "nearest_features": nearest_candidates[:15],
        }
