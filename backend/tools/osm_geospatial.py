"""Free OpenStreetMap connectors: Overpass QL (validated + mirrors) and Nominatim / Photon geocoding."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from typing import Any

import httpx

from backend.tools.overpass_validator import OverpassValidationError, validate_overpass_ql

logger = logging.getLogger(__name__)

_SAFE_TAG_KEY = re.compile(r"^[A-Za-z0-9_:]{1,40}$")
_SAFE_TAG_VAL = re.compile(r"^[^\"'\\;\n\r]{1,60}$")
_SAFE_BRAND_RE = re.compile(r"^[\w\s\-\.&'’]{2,60}$", re.UNICODE)
_POSIX_ERE_META_RE = re.compile(r"([\\.^$*+?()\[\]{}|])")


def _escape_overpass_regex(text: str) -> str:
    """Escape only POSIX ERE metacharacters for Overpass `~` queries without spuriously escaping `-`, `'`, or spaces."""
    escaped = _POSIX_ERE_META_RE.sub(r"\\\1", text)
    return escaped.replace('"', '\\"')

OVERPASS_MIRRORS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

# In-memory TTL cache to avoid re-running the same Overpass query across cycles or agents
_OVERPASS_CACHE: dict[tuple[str, tuple[str, ...]], tuple[float, dict[str, Any], str]] = {}
_OVERPASS_CACHE_TTL_S = 300.0
_OVERPASS_CACHE_MAX = 96

# Short per-mirror cooldown after 429/502/503/504/empty-body failures so healthy mirrors race first
_OVERPASS_MIRROR_COOLDOWN: dict[str, float] = {}
_OVERPASS_MIRROR_COOLDOWN_S = 45.0


def _order_overpass_mirrors(mirrors: tuple[str, ...], now: float) -> tuple[str, ...]:
    healthy = [ep for ep in mirrors if _OVERPASS_MIRROR_COOLDOWN.get(ep, 0.0) <= now]
    cooled = [ep for ep in mirrors if _OVERPASS_MIRROR_COOLDOWN.get(ep, 0.0) > now]
    return tuple(healthy + cooled)


async def post_overpass_hedged(
    query_ql: str,
    *,
    user_agent: str,
    mirrors: tuple[str, ...] = OVERPASS_MIRRORS,
    timeout_s: float = 16.0,
) -> tuple[dict[str, Any] | None, str, str | None]:
    """
    Queries Overpass mirrors in parallel pairs (hedged race) with an in-memory TTL cache
    and a short cooldown for mirrors returning 429/502/503/504 or malformed bodies.
    Returns `(json_payload | None, endpoint_used, error_or_none)`.
    """
    cache_key = (query_ql, mirrors)
    now = time.monotonic()
    cached = _OVERPASS_CACHE.get(cache_key)
    if cached is not None:
        exp_ts, cached_payload, cached_ep = cached
        if now < exp_ts:
            return cached_payload, cached_ep, None
        _OVERPASS_CACHE.pop(cache_key, None)

    headers = {
        "User-Agent": user_agent,
        "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
    }
    last_error = "No reachable Overpass mirror"
    if not mirrors:
        return None, "", last_error

    ordered_mirrors = _order_overpass_mirrors(mirrors, now)

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0), headers=headers) as client:
        async def _query_one(ep: str) -> tuple[dict[str, Any] | None, str, str | None]:
            try:
                resp = await client.post(ep, data={"data": query_ql})
                if resp.status_code in (429, 502, 503, 504):
                    _OVERPASS_MIRROR_COOLDOWN[ep] = time.monotonic() + _OVERPASS_MIRROR_COOLDOWN_S
                    return None, ep, f"HTTP {resp.status_code} on {ep}"
                resp.raise_for_status()
                payload = resp.json() or {}
                _OVERPASS_MIRROR_COOLDOWN.pop(ep, None)
                return payload, ep, None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _OVERPASS_MIRROR_COOLDOWN[ep] = time.monotonic() + _OVERPASS_MIRROR_COOLDOWN_S
                return None, ep, f"{type(exc).__name__} on {ep}: {exc}"

        for i in range(0, len(ordered_mirrors), 2):
            batch = ordered_mirrors[i : i + 2]
            tasks = [asyncio.create_task(_query_one(ep)) for ep in batch]
            pending = set(tasks)
            try:
                while pending:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for t in done:
                        payload, ep, err = t.result()
                        if payload is not None and err is None:
                            for p in pending:
                                p.cancel()
                            if pending:
                                await asyncio.gather(*pending, return_exceptions=True)
                            if len(_OVERPASS_CACHE) >= _OVERPASS_CACHE_MAX:
                                oldest = min(_OVERPASS_CACHE.items(), key=lambda kv: kv[1][0])[0]
                                _OVERPASS_CACHE.pop(oldest, None)
                            _OVERPASS_CACHE[cache_key] = (time.monotonic() + _OVERPASS_CACHE_TTL_S, payload, ep)
                            return payload, ep, None
                        if err:
                            last_error = err
                            logger.warning("Overpass mirror failed (%s)", err)
            finally:
                for p in pending:
                    if not p.done():
                        p.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

    return None, mirrors[0], last_error

NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
PHOTON_SEARCH_URL = "https://photon.komoot.io/api/"

# Respect Nominatim usage policy (<= 1 req/sec)
_NOMINATIM_LOCK = asyncio.Lock()
_LAST_NOMINATIM_TS = 0.0


async def _acquire_nominatim_slot() -> None:
    global _LAST_NOMINATIM_TS
    async with _NOMINATIM_LOCK:
        now = time.monotonic()
        wait_s = 1.1 - (now - _LAST_NOMINATIM_TS)
        if wait_s > 0:
            await asyncio.sleep(wait_s)
        _LAST_NOMINATIM_TS = time.monotonic()


async def geocode_osm(
    query: str,
    *,
    country_code: str | None = None,
    limit: int = 5,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
) -> tuple[list[dict[str, Any]], str, int]:
    """
    Geocodes an address, street, business, or place via Nominatim (OSM) with automatic fallback to Photon.
    Returns (places, provider_used, duration_ms).
    """
    t0 = time.monotonic()
    cleaned = query.strip()
    if not cleaned:
        return [], "none", 0

    clamped_limit = max(1, min(8, int(limit)))
    headers = {"User-Agent": user_agent, "Accept-Language": "en"}

    async with httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=6.0), headers=headers) as client:
        # 1. Nominatim (primary)
        try:
            await _acquire_nominatim_slot()
            params: dict[str, Any] = {
                "q": cleaned,
                "format": "jsonv2",
                "addressdetails": 1,
                "limit": clamped_limit,
            }
            if country_code and len(country_code.strip()) == 2:
                params["countrycodes"] = country_code.strip().lower()

            resp = await client.get(NOMINATIM_SEARCH_URL, params=params)
            if resp.status_code == 200:
                raw_items = resp.json()
                if isinstance(raw_items, list) and raw_items:
                    places = []
                    for item in raw_items[:clamped_limit]:
                        addr = item.get("address") or {}
                        places.append(
                            {
                                "display_name": str(item.get("display_name") or ""),
                                "lat": round(float(item["lat"]), 6),
                                "lng": round(float(item["lon"]), 6),
                                "type": str(item.get("type") or item.get("class") or ""),
                                "country": str(addr.get("country") or ""),
                                "city": str(
                                    addr.get("city")
                                    or addr.get("town")
                                    or addr.get("village")
                                    or addr.get("municipality")
                                    or ""
                                ),
                                "district": str(
                                    addr.get("suburb")
                                    or addr.get("city_district")
                                    or addr.get("quarter")
                                    or addr.get("neighbourhood")
                                    or ""
                                ),
                                "road": str(addr.get("road") or ""),
                                "house_number": str(addr.get("house_number") or ""),
                                "postcode": str(addr.get("postcode") or ""),
                            }
                        )
                    return places, "nominatim", int((time.monotonic() - t0) * 1000)
        except Exception as exc:
            logger.warning("Nominatim failed for %r (%s) — falling back to Photon", cleaned, exc)

        # 2. Photon (free Komoot fallback)
        try:
            resp = await client.get(
                PHOTON_SEARCH_URL,
                params={"q": cleaned, "limit": clamped_limit},
            )
            if resp.status_code == 200:
                features = (resp.json() or {}).get("features") or []
                places = []
                for feat in features[:clamped_limit]:
                    coords = (feat.get("geometry") or {}).get("coordinates") or []
                    if len(coords) < 2:
                        continue
                    props = feat.get("properties") or {}
                    parts = [
                        props.get("name"),
                        props.get("street"),
                        props.get("housenumber"),
                        props.get("district"),
                        props.get("city"),
                        props.get("country"),
                    ]
                    display = ", ".join(str(p) for p in parts if p)
                    places.append(
                        {
                            "display_name": display,
                            "lat": round(float(coords[1]), 6),
                            "lng": round(float(coords[0]), 6),
                            "type": str(props.get("osm_value") or props.get("type") or ""),
                            "country": str(props.get("country") or ""),
                            "city": str(props.get("city") or props.get("county") or ""),
                            "district": str(props.get("district") or ""),
                            "road": str(props.get("street") or ""),
                            "house_number": str(props.get("housenumber") or ""),
                            "postcode": str(props.get("postcode") or ""),
                        }
                    )
                return places, "photon", int((time.monotonic() - t0) * 1000)
        except Exception as exc:
            logger.warning("Photon fallback failed for %r: %s", cleaned, exc)

    return [], "none", int((time.monotonic() - t0) * 1000)


async def execute_overpass_ql(
    query_ql: str,
    *,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    mirrors: tuple[str, ...] = OVERPASS_MIRRORS,
) -> dict[str, Any]:
    """
    Strictly validates the Overpass QL query (`[timeout:15]`, bounded bbox/around, `out center 25;`)
    and executes it against the Overpass API with automatic mirror failover on 429/504.
    """
    t0 = time.monotonic()
    try:
        validated_ql = validate_overpass_ql(query_ql)
    except OverpassValidationError as exc:
        return {
            "validated": False,
            "query_ql": query_ql,
            "endpoint_used": "rejected_by_validator",
            "elements_found": 0,
            "extracted_points": [],
            "error": str(exc),
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    payload, endpoint, err = await post_overpass_hedged(
        validated_ql,
        user_agent=user_agent,
        mirrors=mirrors,
        timeout_s=17.0,
    )
    if payload is not None and err is None:
        raw_elements = payload.get("elements") or []
        extracted: list[dict[str, Any]] = []
        for elem in raw_elements[:25]:
            center = elem.get("center") if isinstance(elem.get("center"), dict) else {}
            lat = elem.get("lat")
            if lat is None:
                lat = center.get("lat")
            lng = elem.get("lon")
            if lng is None:
                lng = center.get("lon")
            if lat is None or lng is None:
                continue
            tags = elem.get("tags") or {}
            label_parts = [
                tags.get("name"),
                tags.get("brand"),
                tags.get("shop") or tags.get("amenity") or tags.get("highway"),
                f"{tags.get('addr:street', '')} {tags.get('addr:housenumber', '')}".strip() or None,
                tags.get("addr:city"),
            ]
            label = " | ".join(str(p) for p in label_parts if p) or f"osm:{elem.get('type')}/{elem.get('id')}"
            extracted.append(
                {
                    "lat": round(float(lat), 6),
                    "lng": round(float(lng), 6),
                    "label": label[:180],
                    "osm_id": f"{elem.get('type', 'node')}/{elem.get('id', '')}",
                    "street": str(tags.get("addr:street") or ""),
                    "housenumber": str(tags.get("addr:housenumber") or ""),
                }
            )

        return {
            "validated": True,
            "query_ql": validated_ql,
            "endpoint_used": endpoint,
            "elements_found": len(extracted),
            "extracted_points": extracted,
            "error": None,
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    return {
        "validated": True,
        "query_ql": validated_ql,
        "endpoint_used": endpoint or (mirrors[0] if mirrors else ""),
        "elements_found": 0,
        "extracted_points": [],
        "error": err or "No reachable Overpass mirror",
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }


def _parse_osm_tag_filter(expr: str) -> str:
    """Converts 'shop=sports', 'traffic_calming=*', 'addr:housenumber~45', or 'amenity' into a safe Overpass filter."""
    cleaned = expr.strip()
    for op in ("~", "="):
        if op in cleaned:
            k, v = cleaned.split(op, 1)
            k, v = k.strip(), v.strip()
            if not _SAFE_TAG_KEY.match(k) or not _SAFE_TAG_VAL.match(v):
                raise ValueError(f"Invalid OSM filter: {expr}")
            if v == "*":
                return f'["{k}"]'
            if op == "~":
                return f'["{k}"~"{v}",i]'
            return f'["{k}"="{v}"]'
    if not _SAFE_TAG_KEY.match(cleaned):
        raise ValueError(f"Invalid OSM key: {expr}")
    return f'["{cleaned}"]'


def build_bellingcat_proximity_ql(
    *,
    center_lat: float,
    center_lng: float,
    search_radius_m: float,
    primary_tag: str,
    nearby_tags: list[str] | None = None,
    proximity_m: float = 90.0,
) -> str:
    """
    Compiles a multi-criteria spatial intersection graph inspired by `bellingcat/osm-search`
    into 100% valid Overpass QL (`[out:json][timeout:15]; ... out center 25;`).
    Supports up to 15,000 m radius so Cycle 2 can cover city centers AND outer peripheries.
    """
    radius = int(max(80, min(15000, round(search_radius_m))))
    prox = int(max(15, min(400, round(proximity_m))))
    lat_s = f"{center_lat:.6f}"
    lng_s = f"{center_lng:.6f}"

    primary_f = _parse_osm_tag_filter(primary_tag)
    extras = [_parse_osm_tag_filter(t) for t in (nearby_tags or [])[:3] if t and t.strip()]

    lines = [
        "[out:json][timeout:15];",
        f"(nwr{primary_f}(around:{radius},{lat_s},{lng_s});)->.f0;",
    ]
    current_set = "f0"
    for idx, tag_filter in enumerate(extras, start=1):
        prev_set = current_set
        next_set = f"f{idx}"
        # Filter elements in `prev_set` located within `prox` meters of a `tag_filter` element
        lines.append(f"nwr{tag_filter}(around.{prev_set}:{prox})->.near{idx};")
        lines.append(f"nwr.{prev_set}(around.near{idx}:{prox})->.{next_set};")
        current_set = next_set

    lines.append(f"nwr.{current_set};")
    lines.append("out center 25;")
    return "".join(lines)


def build_village_or_road_topology_ql(
    *,
    center_lat: float,
    center_lng: float,
    search_radius_m: float = 4500.0,
    place_type: str = "village",
    nearby_feature_tags: list[str] | None = None,
    proximity_m: float = 350.0,
) -> str:
    """
    Builds an Overpass QL query targeting villages, towns, or numbered roads located inside
    the clue convergence area that match a specific local topology
    (e.g., village + church + waterway / railway / roundabout within <= 350 m).
    """
    allowed_places = {"village", "town", "hamlet", "suburb"}
    clean_place = place_type.strip().lower()
    primary = f"place={clean_place}" if clean_place in allowed_places else place_type.strip()
    return build_bellingcat_proximity_ql(
        center_lat=center_lat,
        center_lng=center_lng,
        search_radius_m=min(15000.0, max(300.0, search_radius_m)),
        primary_tag=primary,
        nearby_tags=nearby_feature_tags or [],
        proximity_m=min(400.0, max(40.0, proximity_m)),
    )


async def search_brand_across_region_osm(
    brand_name: str,
    *,
    center_lat: float,
    center_lng: float,
    span_deg: float = 5.0,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    mirrors: tuple[str, ...] = OVERPASS_MIRRORS,
) -> dict[str, Any]:
    """
    Enumerates ALL branches of a retail chain / franchise (e.g., 'TK Laser') across an entire macro-region
    (up to 6° x 6° ~ 550 km, covering all mid-sized cities such as Ternopil, Ivano-Frankivsk, Rivne, etc.)
    to break the SEO bias toward capitals and major metropolises.
    """
    t0 = time.monotonic()
    cleaned_brand = " ".join(brand_name.strip().split())
    has_non_ascii = any(ord(ch) > 127 for ch in cleaned_brand)
    if (len(cleaned_brand) < 3 and not has_non_ascii) or len(cleaned_brand) < 2 or not _SAFE_BRAND_RE.match(cleaned_brand):
        return {
            "validated": False,
            "query_ql": "",
            "elements_found": 0,
            "branches": [],
            "error": f"Invalid or too-short brand name: {brand_name!r}",
            "duration_ms": 0,
        }

    half_span = max(0.5, min(3.2, float(span_deg) / 2.0))
    cos_lat = max(0.25, math.cos(math.radians(center_lat)))
    lng_half_span = min(12.0, half_span / cos_lat)
    south = max(-89.0, center_lat - half_span)
    north = min(89.0, center_lat + half_span)
    west = max(-179.9, center_lng - lng_half_span)
    east = min(179.9, center_lng + lng_half_span)
    escaped_brand = _escape_overpass_regex(cleaned_brand)

    query_ql = (
        f'[out:json][timeout:15][bbox:{south:.4f},{west:.4f},{north:.4f},{east:.4f}];'
        f'(nwr["name"~"{escaped_brand}",i];nwr["brand"~"{escaped_brand}",i];);'
        f'out center 50;'
    )
    payload, endpoint, err = await post_overpass_hedged(
        query_ql,
        user_agent=user_agent,
        mirrors=mirrors,
        timeout_s=16.0,
    )
    if payload is not None and err is None:
        raw_elements = payload.get("elements") or []
        branches: list[dict[str, Any]] = []
        for elem in raw_elements[:50]:
            center = elem.get("center") if isinstance(elem.get("center"), dict) else {}
            lat = elem.get("lat")
            if lat is None:
                lat = center.get("lat")
            lng = elem.get("lon")
            if lng is None:
                lng = center.get("lon")
            if lat is None or lng is None:
                continue
            tags = elem.get("tags") or {}
            city = str(tags.get("addr:city") or tags.get("addr:town") or tags.get("addr:suburb") or "")
            street = str(tags.get("addr:street") or "")
            num = str(tags.get("addr:housenumber") or "")
            name = str(tags.get("name") or tags.get("brand") or cleaned_brand)
            label = " | ".join(x for x in (name, city, f"{street} {num}".strip()) if x)
            branches.append(
                {
                    "lat": round(float(lat), 6),
                    "lng": round(float(lng), 6),
                    "name": name,
                    "city": city,
                    "street": street,
                    "housenumber": num,
                    "label": label,
                    "osm_id": f"{elem.get('type', 'node')}/{elem.get('id', '')}",
                }
            )
        return {
            "validated": True,
            "query_ql": query_ql,
            "endpoint_used": endpoint,
            "elements_found": len(branches),
            "extracted_points": branches,
            "branches": branches,
            "error": None,
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    # Fallback to QLever OSM Planet when Overpass mirrors time out (504) on wide regional brand queries
    try:
        from backend.tools.qlever_osm import search_qlever_osm_spatial

        qlever_res = await search_qlever_osm_spatial(
            center_lat=center_lat,
            center_lng=center_lng,
            search_radius_km=max(30.0, min(480.0, half_span * 111.32)),
            primary_name_contains=cleaned_brand,
            limit=35,
            user_agent=user_agent,
        )
        if qlever_res.get("elements_found", 0) > 0:
            q_pts = list(qlever_res.get("extracted_points") or [])
            return {
                "validated": True,
                "query_ql": query_ql,
                "endpoint_used": str(qlever_res.get("endpoint_used") or "qlever_osm_planet"),
                "elements_found": len(q_pts),
                "extracted_points": q_pts,
                "branches": q_pts,
                "error": None,
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
    except Exception:
        pass

    return {
        "validated": True,
        "query_ql": query_ql,
        "endpoint_used": endpoint or (mirrors[0] if mirrors else ""),
        "elements_found": 0,
        "extracted_points": [],
        "branches": [],
        "error": err or "No reachable Overpass mirror",
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }
