"""Overture Maps Foundation Places connector ($0, no API key, 90M+ global POIs via PMTiles HTTP Range).

Dynamically resolves the latest Overture release from https://stac.overturemaps.org/catalog.json
and queries `places.pmtiles` directly in pure Python via HTTP Range requests (~150-350 ms).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any

import httpx

from backend.providers.base import haversine_m
from backend.tools.mvt_pmtiles import decode_mvt_tile, fetch_pmtiles_tile, latlng_to_tile_xy

logger = logging.getLogger(__name__)

OVERTURE_STAC_CATALOG_URL = "https://stac.overturemaps.org/catalog.json"
OVERTURE_PMTILES_TEMPLATE = (
    "https://overturemaps-extras-us-west-2.s3.us-west-2.amazonaws.com/tiles/{release}/places.pmtiles"
)
# Fallback release string if the STAC catalog endpoint is temporarily unreachable
_DEFAULT_FALLBACK_RELEASE = "2026-11-18.0"

_RELEASE_CACHE: tuple[float, str] | None = None
_RELEASE_CACHE_TTL_S = 6 * 3600.0


async def resolve_latest_overture_release(
    *,
    client: httpx.AsyncClient,
) -> str:
    """Resolve and cache the latest Overture Maps release string from the official STAC catalog."""
    global _RELEASE_CACHE
    now = time.monotonic()
    if _RELEASE_CACHE is not None and now < _RELEASE_CACHE[0]:
        return _RELEASE_CACHE[1]
    try:
        resp = await client.get(OVERTURE_STAC_CATALOG_URL)
        if resp.status_code == 200:
            data = resp.json() or {}
            latest = str(data.get("latest") or "").strip()
            if latest:
                _RELEASE_CACHE = (now + _RELEASE_CACHE_TTL_S, latest)
                return latest
    except Exception as exc:
        logger.debug("Overture STAC release lookup failed (%s) -> fallback %s", exc, _DEFAULT_FALLBACK_RELEASE)
    return _DEFAULT_FALLBACK_RELEASE


def _extract_overture_name_and_category(props: dict[str, Any]) -> tuple[str, str]:
    """Extract clean primary display name & category from Overture MVT feature properties."""
    raw_name = props.get("name") or props.get("@name") or props.get("names") or ""
    if isinstance(raw_name, str) and raw_name.startswith("{"):
        try:
            parsed = json.loads(raw_name)
            if isinstance(parsed, dict):
                raw_name = parsed.get("primary") or parsed.get("common") or ""
        except Exception:
            pass
    name = str(raw_name or "").strip()

    raw_cat = (
        props.get("category")
        or props.get("categories")
        or props.get("taxonomy")
        or props.get("basic_category")
        or ""
    )
    if isinstance(raw_cat, str) and raw_cat.startswith("{"):
        try:
            parsed_c = json.loads(raw_cat)
            if isinstance(parsed_c, dict):
                raw_cat = parsed_c.get("primary") or parsed_c.get("main") or ""
        except Exception:
            pass
    category = str(raw_cat or "").strip()
    return name, category


def _compute_covering_tiles(
    center_lat: float,
    center_lng: float,
    radius_m: float,
    zoom: int,
    max_tiles: int = 4,
) -> list[tuple[int, int]]:
    """Compute up to `max_tiles` slippy-map tiles covering the bounding box around `(center_lat, center_lng)`."""
    dlat = radius_m / 111_320.0
    dlng = radius_m / max(12_000.0, 111_320.0 * math.cos(math.radians(max(-80.0, min(80.0, center_lat)))))
    x0, y1 = latlng_to_tile_xy(center_lat - dlat, center_lng - dlng, zoom)
    x1, y0 = latlng_to_tile_xy(center_lat + dlat, center_lng + dlng, zoom)
    cx, cy = latlng_to_tile_xy(center_lat, center_lng, zoom)

    coords = [
        (tx, ty)
        for tx in range(min(x0, x1), max(x0, x1) + 1)
        for ty in range(min(y0, y1), max(y0, y1) + 1)
    ]
    coords.sort(key=lambda t: (t[0] - cx) ** 2 + (t[1] - cy) ** 2)
    return coords[:max_tiles]


def filter_and_rank_overture_features(
    layers: dict[str, list[dict[str, Any]]],
    *,
    center_lat: float,
    center_lng: float,
    radius_m: float,
    name_query: str = "",
    category_query: str = "",
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Filter decoded Overture MVT features by radius, name substring, and category substring."""
    nq = name_query.strip().lower()
    cq = category_query.strip().lower()
    nq_tokens = [t for t in nq.split() if len(t) >= 2]
    hits: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()

    for _layer_name, feats in layers.items():
        for feat in feats:
            plat = float(feat["lat"])
            plng = float(feat["lng"])
            dist_m = haversine_m(center_lat, center_lng, plat, plng)
            if dist_m > radius_m * 1.15:
                continue
            props = feat.get("properties") or {}
            name, category = _extract_overture_name_and_category(props)
            if not name and not category:
                continue

            name_l = name.lower()
            cat_l = category.lower()
            match_score = 0.0
            if nq:
                if nq in name_l:
                    match_score += 2.0
                elif nq_tokens and all(tok in name_l for tok in nq_tokens):
                    match_score += 1.5
                elif nq_tokens and any(tok in name_l for tok in nq_tokens):
                    match_score += 0.8
                else:
                    continue
            if cq:
                if cq in cat_l or cq in name_l:
                    match_score += 1.2
                else:
                    continue

            dedup_key = (name_l or cat_l, int(round(plat * 10000)), int(round(plng * 10000)))
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            raw_conf = props.get("confidence")
            try:
                conf = round(float(raw_conf), 3) if raw_conf is not None else 0.75
            except Exception:
                conf = 0.75

            hits.append(
                {
                    "name": name or category,
                    "category": category,
                    "lat": round(plat, 6),
                    "lng": round(plng, 6),
                    "distance_m": round(dist_m, 1),
                    "confidence": conf,
                    "match_score": round(match_score, 2),
                    "source": "overture_maps_places",
                }
            )

    hits.sort(key=lambda item: (-float(item["match_score"]), float(item["distance_m"])))
    return hits[:limit]


async def search_overture_places(
    *,
    center_lat: float,
    center_lng: float,
    radius_m: float = 1500.0,
    name_query: str = "",
    category_query: str = "",
    limit: int = 20,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Query Overture Maps Places (`places.pmtiles`) around `(center_lat, center_lng)` via HTTP Range."""
    t0 = time.monotonic()
    clamped_r = max(100.0, min(12_000.0, float(radius_m)))
    # Choose zoom level matching search radius (z=14 for street/district <= 2.5km, z=12 for wider city <= 12km)
    zoom = 14 if clamped_r <= 2500.0 else (13 if clamped_r <= 5500.0 else 12)
    tile_coords = _compute_covering_tiles(center_lat, center_lng, clamped_r, zoom, max_tiles=4)

    async def _run(client: httpx.AsyncClient) -> dict[str, Any]:
        release = await resolve_latest_overture_release(client=client)
        pmtiles_url = OVERTURE_PMTILES_TEMPLATE.format(release=release)
        raw_tiles = await asyncio.gather(
            *(fetch_pmtiles_tile(pmtiles_url, zoom, tx, ty, client=client) for tx, ty in tile_coords),
            return_exceptions=True,
        )
        merged_layers: dict[str, list[dict[str, Any]]] = {}
        tiles_loaded = 0
        for (tx, ty), raw in zip(tile_coords, raw_tiles, strict=True):
            if isinstance(raw, Exception) or not raw:
                continue
            tiles_loaded += 1
            decoded = decode_mvt_tile(raw, z=zoom, x=tx, y=ty)
            for lname, feats in decoded.items():
                merged_layers.setdefault(lname, []).extend(feats)

        places = filter_and_rank_overture_features(
            merged_layers,
            center_lat=center_lat,
            center_lng=center_lng,
            radius_m=clamped_r,
            name_query=name_query,
            category_query=category_query,
            limit=limit,
        )
        return {
            "available": tiles_loaded > 0,
            "release": release,
            "zoom": zoom,
            "tiles_loaded": tiles_loaded,
            "result_count": len(places),
            "places": places,
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    try:
        if http_client is not None:
            return await _run(http_client)
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(10.0, connect=4.5),
            headers={"User-Agent": user_agent},
        ) as client:
            return await _run(client)
    except Exception as exc:
        logger.debug("Overture Maps Places query failed: %s", exc)
        return {
            "available": False,
            "error": str(exc),
            "result_count": 0,
            "places": [],
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }
