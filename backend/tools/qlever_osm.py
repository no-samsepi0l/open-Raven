"""QLever OSM Planet SPARQL spatial engine ($0, no API key — sub-second country/regional OSM joins).

Endpoint: https://qlever.dev/api/osm-planet (University of Freiburg, 40B+ OSM triples + libspatialjoin).
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

import httpx

from backend.providers.base import haversine_m

logger = logging.getLogger(__name__)

QLEVER_OSM_ENDPOINT = "https://qlever.dev/api/osm-planet"
_SAFE_OSM_KEY_RE = re.compile(r"^[A-Za-z0-9_:]{1,40}$")
_SAFE_OSM_VAL_RE = re.compile(r"^[^\"'\\;\n\r{}<>]{1,80}$")
_WKT_NUM_PAIR_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")

# In-memory TTL cache to avoid duplicate QLever calls within the same investigation
_QLEVER_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_QLEVER_CACHE_TTL_S = 300.0
_QLEVER_CACHE_MAX = 64


def _escape_sparql_str(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ").strip()


def parse_wkt_centroid(wkt: str) -> tuple[float, float] | None:
    """Extract a representative `(lat, lng)` centroid from a GeoSPARQL WKT POINT/LINESTRING/POLYGON literal."""
    if not wkt:
        return None
    pairs = _WKT_NUM_PAIR_RE.findall(wkt)
    if not pairs:
        return None
    lngs: list[float] = []
    lats: list[float] = []
    for raw_lng, raw_lat in pairs[:64]:
        try:
            lng_v = float(raw_lng)
            lat_v = float(raw_lat)
            if -90.0 <= lat_v <= 90.0 and -180.0 <= lng_v <= 180.0:
                lats.append(lat_v)
                lngs.append(lng_v)
        except Exception:
            continue
    if not lats:
        return None
    return round(sum(lats) / len(lats), 6), round(sum(lngs) / len(lngs), 6)


def parse_osm_tag_filter(tag_expr: str) -> tuple[str, str] | None:
    """Validate and split an OSM `key=value` filter expression cleanly for `osmkey:` SPARQL predicates."""
    cleaned = tag_expr.strip()
    if "=" not in cleaned:
        return None
    key, val = [part.strip() for part in cleaned.split("=", 1)]
    if not _SAFE_OSM_KEY_RE.match(key) or not _SAFE_OSM_VAL_RE.match(val):
        return None
    return key, val


def build_qlever_spatial_join_sparql(
    *,
    center_lat: float,
    center_lng: float,
    search_radius_km: float,
    primary_tag: str | None = None,
    primary_name_contains: str | None = None,
    secondary_tag: str | None = None,
    proximity_m: int = 200,
    limit: int = 25,
) -> str:
    """
    Build a high-speed QLever OSM Planet SPARQL query using `libspatialjoin` (`qlss:within-dist`)
    to find features matching a primary OSM tag/name (optionally within `proximity_m` of a secondary tag)
    around `(center_lat, center_lng)` up to `search_radius_km`.
    """
    radius_m = int(round(max(200.0, min(500_000.0, float(search_radius_km) * 1000.0))))
    prox_m = max(25, min(5000, int(proximity_m)))
    lim = max(1, min(40, int(limit)))

    primary_clauses: list[str] = []
    if primary_tag:
        parsed = parse_osm_tag_filter(primary_tag)
        if parsed is None:
            raise ValueError(f"Invalid primary OSM tag filter: {primary_tag!r}")
        k, v = parsed
        if v == "*":
            primary_clauses.append(f"      ?item osmkey:{k} ?p_any .")
        else:
            primary_clauses.append(f'      ?item osmkey:{k} "{_escape_sparql_str(v)}" .')

    has_name_filter = bool(primary_name_contains and primary_name_contains.strip())
    if has_name_filter:
        assert primary_name_contains is not None
        safe_name = _escape_sparql_str(primary_name_contains.strip())
        primary_clauses.append(
            "      { ?item osmkey:name ?name . } UNION { ?item osmkey:brand ?name . }\n"
            f'      FILTER(CONTAINS(LCASE(STR(?name)), LCASE("{safe_name}")))'
        )

    if not primary_tag and not has_name_filter:
        raise ValueError("Provide at least `primary_tag` or `primary_name_contains`.")

    primary_payload = "?item, ?name" if has_name_filter else "?item"
    optional_primary_name = "" if has_name_filter else "\n  OPTIONAL { ?item osmkey:name ?name . }"

    secondary_block = ""
    if secondary_tag and secondary_tag.strip():
        parsed_sec = parse_osm_tag_filter(secondary_tag)
        if parsed_sec is None:
            raise ValueError(f"Invalid secondary OSM tag filter: {secondary_tag!r}")
        sk, sv = parsed_sec
        sec_filter = (
            f"      ?near osmkey:{sk} ?s_any ."
            if sv == "*"
            else f'      ?near osmkey:{sk} "{_escape_sparql_str(sv)}" .'
        )
        secondary_block = (
            "\n  SERVICE <https://qlever.cs.uni-freiburg.de/spatialSearch/> {\n"
            "    _:config2 qlss:algorithm qlss:libspatialjoin ;\n"
            "              qlss:joinType qlss:within-dist ;\n"
            f"              qlss:maxDistance {prox_m} ;\n"
            "              qlss:left ?geom ;\n"
            "              qlss:right ?near_geom ;\n"
            "              qlss:payload ?near .\n"
            "    {\n"
            f"{sec_filter}\n"
            "      ?near geo:hasGeometry/geo:asWKT ?near_geom .\n"
            "    }\n"
            "  }\n"
            "  OPTIONAL { ?near osmkey:name ?near_name . }"
        )

    select_vars = "?item ?name ?near_name ?geom" if secondary_block else "?item ?name ?geom"
    primary_text = "\n".join(primary_clauses)

    return (
        "PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>\n"
        "PREFIX geo: <http://www.opengis.net/ont/geosparql#>\n"
        "PREFIX qlss: <https://qlever.cs.uni-freiburg.de/spatialSearch/>\n"
        f"SELECT DISTINCT {select_vars} WHERE {{\n"
        f'  BIND("POINT({center_lng:.5f} {center_lat:.5f})"^^geo:wktLiteral AS ?center)\n'
        "  SERVICE <https://qlever.cs.uni-freiburg.de/spatialSearch/> {\n"
        "    _:config1 qlss:algorithm qlss:libspatialjoin ;\n"
        "              qlss:joinType qlss:within-dist ;\n"
        f"              qlss:maxDistance {radius_m} ;\n"
        "              qlss:left ?center ;\n"
        "              qlss:right ?geom ;\n"
        f"              qlss:payload {primary_payload} .\n"
        "    {\n"
        f"{primary_text}\n"
        "      ?item geo:hasGeometry/geo:asWKT ?geom .\n"
        "    }\n"
        "  }"
        f"{optional_primary_name}"
        f"{secondary_block}\n"
        "}\n"
        f"LIMIT {lim}"
    )


async def execute_qlever_sparql(
    sparql: str,
    *,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    endpoint: str = QLEVER_OSM_ENDPOINT,
    timeout_s: float = 12.0,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[dict[str, Any] | None, str | None, int]:
    """Execute a SPARQL query against QLever OSM Planet with in-memory TTL caching."""
    t0 = time.monotonic()
    now = time.monotonic()
    cached = _QLEVER_CACHE.get(sparql)
    if cached is not None:
        if now < cached[0]:
            return cached[1], None, int((time.monotonic() - t0) * 1000)
        _QLEVER_CACHE.pop(sparql, None)

    headers = {
        "User-Agent": user_agent,
        "Accept": "application/sparql-results+json",
    }
    try:
        if http_client is not None:
            resp = await http_client.post(endpoint, data={"query": sparql}, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0), headers=headers) as client:
                resp = await client.post(endpoint, data={"query": sparql})
        if resp.status_code != 200:
            return None, f"QLever HTTP {resp.status_code}: {resp.text[:160]}", int((time.monotonic() - t0) * 1000)
        payload = resp.json() or {}
        if len(_QLEVER_CACHE) >= _QLEVER_CACHE_MAX:
            oldest = min(_QLEVER_CACHE.items(), key=lambda kv: kv[1][0])[0]
            _QLEVER_CACHE.pop(oldest, None)
        _QLEVER_CACHE[sparql] = (time.monotonic() + _QLEVER_CACHE_TTL_S, payload)
        return payload, None, int((time.monotonic() - t0) * 1000)
    except Exception as exc:
        logger.debug("QLever OSM query failed: %s", exc)
        return None, f"{type(exc).__name__}: {exc}", int((time.monotonic() - t0) * 1000)


async def search_qlever_osm_spatial(
    *,
    center_lat: float,
    center_lng: float,
    search_radius_km: float = 25.0,
    primary_tag: str | None = None,
    primary_name_contains: str | None = None,
    secondary_tag: str | None = None,
    proximity_m: int = 200,
    limit: int = 25,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Run a fast QLever OSM Planet spatial join and return normalized GeoPoints sorted by proximity."""
    try:
        sparql = build_qlever_spatial_join_sparql(
            center_lat=center_lat,
            center_lng=center_lng,
            search_radius_km=search_radius_km,
            primary_tag=primary_tag,
            primary_name_contains=primary_name_contains,
            secondary_tag=secondary_tag,
            proximity_m=proximity_m,
            limit=limit,
        )
    except ValueError as exc:
        return {
            "validated": False,
            "error": str(exc),
            "elements_found": 0,
            "extracted_points": [],
            "endpoint_used": QLEVER_OSM_ENDPOINT,
            "duration_ms": 0,
        }

    payload, err, elapsed_ms = await execute_qlever_sparql(
        sparql,
        user_agent=user_agent,
        http_client=http_client,
    )
    if err or payload is None:
        return {
            "validated": True,
            "error": err or "Empty QLever response",
            "elements_found": 0,
            "extracted_points": [],
            "endpoint_used": QLEVER_OSM_ENDPOINT,
            "duration_ms": elapsed_ms,
        }

    bindings = ((payload.get("results") or {}).get("bindings")) or []
    points: list[dict[str, float | str]] = []
    seen_coords: set[tuple[float, float]] = set()
    for row in bindings:
        wkt_val = str((row.get("geom") or {}).get("value") or "")
        coords = parse_wkt_centroid(wkt_val)
        if coords is None:
            continue
        plat, plng = coords
        dedup_key = (round(plat, 4), round(plng, 4))
        if dedup_key in seen_coords:
            continue
        seen_coords.add(dedup_key)

        name = str((row.get("name") or {}).get("value") or "").strip()
        near_name = str((row.get("near_name") or {}).get("value") or "").strip()
        item_uri = str((row.get("item") or {}).get("value") or "")
        osm_id = item_uri.rstrip("/").split("/")[-1] if item_uri else ""
        label_parts = [p for p in (name or primary_tag or "OSM feature", f"near {near_name}" if near_name else "") if p]
        dist_m = round(haversine_m(center_lat, center_lng, plat, plng), 1)
        points.append(
            {
                "label": " · ".join(label_parts),
                "lat": plat,
                "lng": plng,
                "distance_m": dist_m,
                "osm_id": osm_id,
                "source": "qlever_osm_planet",
            }
        )

    points.sort(key=lambda pt: float(pt.get("distance_m") or 0.0))
    return {
        "validated": True,
        "error": None,
        "elements_found": len(points),
        "extracted_points": points[:limit],
        "endpoint_used": QLEVER_OSM_ENDPOINT,
        "duration_ms": elapsed_ms,
    }
