"""Flora & biogeography ecological range engine ($0, no API key): iNaturalist S3 GeoModel + GBIF + Kew POWO.

Provides real physical species distribution polygons instead of LLM-guessed ellipses, distinguishes
wild/native range from ornamental/cultivated urban plantings, and exposes exact point-in-polygon
scoring for data-driven spatial intersection.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

INAT_TAXA_URL = "https://api.inaturalist.org/v1/taxa"
INAT_GEOMODEL_S3_URL = "https://inaturalist-open-data.s3.us-east-1.amazonaws.com/geomodel/geojsons/latest/{taxon_id}.geojson"
GBIF_SPECIES_MATCH_URL = "https://api.gbif.org/v1/species/match"
GBIF_OCCURRENCE_FACET_URL = "https://api.gbif.org/v1/occurrence/search"
KEW_POWO_SEARCH_URL = "https://powo.science.kew.org/api/2/search"
KEW_POWO_TAXON_URL = "https://powo.science.kew.org/api/2/taxon/{fq_id}"

# Commonly planted urban ornamental species (avoid false elimination in city parks/boulevards)
_ORNAMENTAL_HINTS: frozenset[str] = frozenset(
    {
        "trachycarpus fortunei",
        "washingtonia",
        "phoenix canariensis",
        "platanus × acerifolia",
        "platanus x acerifolia",
        "prunus serrulata",
        "ginkgo biloba",
        "jacaranda mimosifolia",
        "bougainvillea",
        "nerium oleander",
        "magnolia grandiflora",
        "cedrus deodara",
        "cupressus sempervirens",
        "eucalyptus globulus",
        "robinia pseudoacacia",
    }
)

_FLORA_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_FLORA_CACHE_TTL_S = 1800.0
_FLORA_CACHE_MAX = 48


def _point_in_ring(lng: float, lat: float, ring: list[list[float]]) -> bool:
    """Pure-Python ray-casting point-in-polygon test on a closed GeoJSON `[lng, lat]` ring."""
    n = len(ring)
    if n < 3:
        return False
    inside = False
    x1, y1 = float(ring[0][0]), float(ring[0][1])
    for i in range(1, n):
        x2, y2 = float(ring[i][0]), float(ring[i][1])
        if ((y1 > lat) != (y2 > lat)) and (
            lng < (x2 - x1) * (lat - y1) / ((y2 - y1) if abs(y2 - y1) > 1e-12 else 1e-12) + x1
        ):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _ring_bbox(ring: list[list[float]]) -> tuple[float, float, float, float] | None:
    if not ring:
        return None
    min_lng = min(float(pt[0]) for pt in ring)
    max_lng = max(float(pt[0]) for pt in ring)
    min_lat = min(float(pt[1]) for pt in ring)
    max_lat = max(float(pt[1]) for pt in ring)
    return min_lng, min_lat, max_lng, max_lat


def _iter_geojson_polygons(geojson: dict[str, Any]) -> list[list[list[list[float]]]]:
    """Extract all Polygon coordinate arrays `[outer_ring, *hole_rings]` from any GeoJSON object."""
    gtype = str(geojson.get("type") or "")
    polys: list[list[list[list[float]]]] = []
    if gtype == "FeatureCollection":
        for feat in geojson.get("features") or []:
            if isinstance(feat, dict):
                polys.extend(_iter_geojson_polygons(feat))
    elif gtype == "Feature":
        geom = geojson.get("geometry")
        if isinstance(geom, dict):
            polys.extend(_iter_geojson_polygons(geom))
    elif gtype == "Polygon":
        coords = geojson.get("coordinates")
        if isinstance(coords, list) and coords:
            polys.append(coords)
    elif gtype == "MultiPolygon":
        for poly in geojson.get("coordinates") or []:
            if isinstance(poly, list) and poly:
                polys.append(poly)
    elif gtype == "GeometryCollection":
        for sub in geojson.get("geometries") or []:
            if isinstance(sub, dict):
                polys.extend(_iter_geojson_polygons(sub))
    return polys


def point_in_geojson_geometry(lat: float, lng: float, geojson: dict[str, Any]) -> bool:
    """Return True if WGS84 `(lat, lng)` falls inside any polygon (excluding holes) of `geojson`."""
    for poly in _iter_geojson_polygons(geojson):
        outer = poly[0]
        bbox = _ring_bbox(outer)
        if bbox is None:
            continue
        min_lng, min_lat, max_lng, max_lat = bbox
        # Fast bounding-box rejection (supports ±360° shifted dateline polygons too)
        lng_candidates = (lng, lng + 360.0, lng - 360.0)
        matched_outer = False
        for test_lng in lng_candidates:
            if min_lng <= test_lng <= max_lng and min_lat <= lat <= max_lat:
                if _point_in_ring(test_lng, lat, outer):
                    # Verify point is not inside an interior hole ring
                    in_hole = any(_point_in_ring(test_lng, lat, hole) for hole in poly[1:])
                    if not in_hole:
                        matched_outer = True
                        break
        if matched_outer:
            return True
    return False


def summarize_geojson_range_zones(geojson: dict[str, Any], *, max_zones: int = 5) -> list[dict[str, float]]:
    """
    Summarize the largest polygons in an iNaturalist GeoModel GeoJSON into compact
    `(center_lat, center_lng, radius_km, bbox)` regional footprints usable by Cycle 1/2 intersection.
    """
    polys = _iter_geojson_polygons(geojson)
    scored: list[tuple[float, dict[str, float]]] = []
    for poly in polys:
        outer = poly[0]
        bbox = _ring_bbox(outer)
        if bbox is None or len(outer) < 4:
            continue
        min_lng, min_lat, max_lng, max_lat = bbox
        span_lat = max(0.05, max_lat - min_lat)
        span_lng = max(0.05, min(180.0, max_lng - min_lng))
        area_proxy = span_lat * span_lng * max(0.15, math.cos(math.radians((min_lat + max_lat) * 0.5)))
        c_lat = round((min_lat + max_lat) * 0.5, 4)
        c_lng = round((((min_lng + max_lng) * 0.5 + 180.0) % 360.0) - 180.0, 4)
        lat_km = span_lat * 111.32 * 0.5
        lng_km = span_lng * 111.32 * max(0.15, math.cos(math.radians(c_lat))) * 0.5
        radius_km = round(max(15.0, min(2800.0, math.hypot(lat_km, lng_km))), 1)
        scored.append(
            (
                area_proxy,
                {
                    "center_lat": c_lat,
                    "center_lng": c_lng,
                    "radius_km": radius_km,
                    "min_lat": round(min_lat, 3),
                    "max_lat": round(max_lat, 3),
                    "min_lng": round(min_lng, 3),
                    "max_lng": round(max_lng, 3),
                },
            )
        )
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:max_zones]]


async def _fetch_inat_taxon(client: httpx.AsyncClient, query: str) -> dict[str, Any] | None:
    try:
        resp = await client.get(INAT_TAXA_URL, params={"q": query, "per_page": 3, "is_active": "true"})
        if resp.status_code != 200:
            return None
        results = (resp.json() or {}).get("results") or []
        if not results:
            return None
        # Prefer species/genus-level taxa with highest observation count
        best = max(
            results,
            key=lambda t: (1 if t.get("rank") in ("species", "subspecies", "genus") else 0, int(t.get("observations_count") or 0)),
        )
        return best
    except Exception as exc:
        logger.debug("iNaturalist taxa lookup failed (%s): %s", query, exc)
        return None


async def _fetch_inat_geomodel(client: httpx.AsyncClient, taxon_id: int) -> dict[str, Any] | None:
    try:
        resp = await client.get(INAT_GEOMODEL_S3_URL.format(taxon_id=taxon_id))
        if resp.status_code != 200 or len(resp.content) < 40:
            return None
        # Guard against huge multi-MB world-spanning GeoJSON blobs on CPU
        if len(resp.content) > 6_500_000:
            return None
        return resp.json()
    except Exception as exc:
        logger.debug("iNaturalist GeoModel S3 fetch failed (taxon=%d): %s", taxon_id, exc)
        return None


async def _fetch_gbif_country_distribution(client: httpx.AsyncClient, scientific_name: str) -> dict[str, Any]:
    try:
        m_resp = await client.get(GBIF_SPECIES_MATCH_URL, params={"name": scientific_name})
        if m_resp.status_code != 200:
            return {}
        m_data = m_resp.json() or {}
        usage_key = m_data.get("usageKey") or m_data.get("speciesKey")
        if not usage_key:
            return {}
        o_resp = await client.get(
            GBIF_OCCURRENCE_FACET_URL,
            params={"taxonKey": usage_key, "facet": "country", "facetLimit": 15, "limit": 0},
        )
        if o_resp.status_code != 200:
            return {"gbif_taxon_key": int(usage_key)}
        o_data = o_resp.json() or {}
        facets = o_data.get("facets") or []
        countries: list[dict[str, Any]] = []
        total_occ = int(o_data.get("count") or 0)
        for f in facets:
            if f.get("field") == "COUNTRY":
                for c in (f.get("counts") or [])[:12]:
                    cnt = int(c.get("count") or 0)
                    countries.append(
                        {
                            "country_code": str(c.get("name") or ""),
                            "occurrences": cnt,
                            "share_pct": round(100.0 * cnt / max(1, total_occ), 1),
                        }
                    )
        return {
            "gbif_taxon_key": int(usage_key),
            "gbif_total_occurrences": total_occ,
            "top_countries": countries,
        }
    except Exception as exc:
        logger.debug("GBIF distribution lookup failed (%s): %s", scientific_name, exc)
        return {}


def _extract_powo_region_names(raw_regions: Any) -> list[str]:
    if not isinstance(raw_regions, list):
        return []
    names: list[str] = []
    for item in raw_regions:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip()
        elif isinstance(item, str):
            name = item.strip()
        else:
            name = ""
        if name:
            names.append(name)
    return names[:40]


async def _fetch_kew_powo_native_status(client: httpx.AsyncClient, scientific_name: str) -> dict[str, Any]:
    """Query Kew Plants of the World Online (POWO) for botanical status and native/introduced regions."""
    try:
        resp = await client.get(KEW_POWO_SEARCH_URL, params={"q": scientific_name, "f": "species_f", "perPage": 2})
        if resp.status_code != 200:
            return {}
        data = resp.json() or {}
        results = data.get("results") or []
        if not results:
            return {}
        top = results[0]
        info: dict[str, Any] = {
            "powo_name": str(top.get("name") or ""),
            "powo_family": str(top.get("family") or ""),
            "powo_accepted": bool(top.get("accepted", True)),
            "powo_native_regions": [],
            "powo_introduced_regions": [],
        }
        fq_id = str(top.get("fqId") or "").strip()
        if fq_id:
            try:
                taxon_resp = await client.get(
                    KEW_POWO_TAXON_URL.format(fq_id=fq_id),
                    params={"fields": "distribution"},
                )
                if taxon_resp.status_code == 200:
                    taxon_data = taxon_resp.json() or {}
                    dist = taxon_data.get("distribution") or {}
                    if isinstance(dist, dict):
                        info["powo_native_regions"] = _extract_powo_region_names(dist.get("natives"))
                        info["powo_introduced_regions"] = _extract_powo_region_names(dist.get("introduced"))
            except Exception as exc:
                logger.debug("Kew POWO distribution fetch failed (%s): %s", fq_id, exc)
        return info
    except Exception:
        return {}


async def lookup_flora_biogeography(
    species_query: str,
    *,
    candidate_points: list[dict[str, Any]] | None = None,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    include_geojson: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """
    Resolve a plant/tree/fauna species against iNaturalist S3 GeoModel + GBIF + Kew POWO:
      - Returns canonical scientific name, native vs ornamental caution flag, GBIF top countries,
        summarized ecological range zones, and (when `candidate_points` are passed) exact
        point-in-polygon evaluation against the real iNaturalist GeoModel GeoJSON!
    """
    t0 = time.monotonic()
    cleaned = species_query.strip()
    if len(cleaned) < 2:
        return {"found": False, "error": "Species query too short.", "duration_ms": 0}

    cache_key = cleaned.lower()
    now = time.monotonic()
    cached = _FLORA_CACHE.get(cache_key)
    base_data: dict[str, Any] | None = None
    geojson_blob: dict[str, Any] | None = None

    if cached is not None and now < cached[0]:
        base_data = dict(cached[1]["base"])
        geojson_blob = cached[1].get("geojson")
    else:
        async def _fetch_all(client: httpx.AsyncClient) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            taxon = await _fetch_inat_taxon(client, cleaned)
            sci_name = str(taxon.get("name") or cleaned).strip() if taxon else cleaned
            taxon_id = int(taxon["id"]) if taxon and taxon.get("id") is not None else None

            geomodel_task = _fetch_inat_geomodel(client, taxon_id) if taxon_id is not None else asyncio.sleep(0, result=None)
            gbif_task = _fetch_gbif_country_distribution(client, sci_name)
            powo_task = _fetch_kew_powo_native_status(client, sci_name)

            geomodel_raw, gbif_info, powo_info = await asyncio.gather(geomodel_task, gbif_task, powo_task)
            if taxon is None and not gbif_info:
                return None, None

            sci_lower = sci_name.lower()
            is_ornamental = any(hint in sci_lower for hint in _ORNAMENTAL_HINTS)
            powo_introduced = list(powo_info.get("powo_introduced_regions") or [])
            likely_ornamental_or_introduced = bool(is_ornamental or powo_introduced)
            range_zones = summarize_geojson_range_zones(geomodel_raw) if isinstance(geomodel_raw, dict) else []

            if is_ornamental:
                ornamental_note = (
                    "Frequently planted as an urban ornamental outside its native biome — do NOT hard-exclude urban parks."
                )
            elif powo_introduced:
                preview = ", ".join(powo_introduced[:6])
                ornamental_note = (
                    f"Documented by Kew POWO as introduced/cultivated in {len(powo_introduced)} region(s) "
                    f"({preview}) — avoid hard exclusion in managed or urban plantings."
                )
            else:
                ornamental_note = (
                    "Strong natural biogeographic signal when observed in wild/rural/roadside habitats."
                )

            assembled = {
                "found": True,
                "query": cleaned,
                "scientific_name": sci_name,
                "common_name": str(taxon.get("preferred_common_name") or "").strip() if taxon else "",
                "inat_taxon_id": taxon_id,
                "iconic_taxon": str(taxon.get("iconic_taxon_name") or "") if taxon else "",
                "has_geomodel_polygon": isinstance(geomodel_raw, dict),
                "geomodel_url": INAT_GEOMODEL_S3_URL.format(taxon_id=taxon_id) if taxon_id and geomodel_raw else None,
                "is_common_urban_ornamental": is_ornamental,
                "likely_ornamental_or_introduced": likely_ornamental_or_introduced,
                "ornamental_note": ornamental_note,
                "range_zones": range_zones,
                **gbif_info,
                **powo_info,
            }
            return assembled, geomodel_raw if isinstance(geomodel_raw, dict) else None

        if http_client is not None:
            base_data, geojson_blob = await _fetch_all(http_client)
        else:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(10.0, connect=4.5),
                headers={"User-Agent": user_agent},
            ) as client:
                base_data, geojson_blob = await _fetch_all(client)

        if base_data is not None:
            if len(_FLORA_CACHE) >= _FLORA_CACHE_MAX:
                oldest = min(_FLORA_CACHE.items(), key=lambda kv: kv[1][0])[0]
                _FLORA_CACHE.pop(oldest, None)
            _FLORA_CACHE[cache_key] = (
                time.monotonic() + _FLORA_CACHE_TTL_S,
                {"base": base_data, "geojson": geojson_blob},
            )

    if base_data is None:
        return {
            "found": False,
            "query": cleaned,
            "error": f"No species match found on iNaturalist/GBIF for '{cleaned}'.",
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    result = dict(base_data)
    # Score optional candidate points against the real iNaturalist GeoModel GeoJSON polygon
    if candidate_points and geojson_blob is not None:
        checks: list[dict[str, Any]] = []
        for pt in candidate_points[:20]:
            try:
                plat = float(pt["lat"])
                plng = float(pt["lng"])
            except Exception:
                continue
            inside = point_in_geojson_geometry(plat, plng, geojson_blob)
            checks.append(
                {
                    "label": str(pt.get("label") or f"{plat:.4f},{plng:.4f}"),
                    "lat": plat,
                    "lng": plng,
                    "in_ecological_range": inside,
                    "verdict": (
                        "SUPPORTED"
                        if inside
                        else (
                            "ORNAMENTAL_CAUTION"
                            if result.get("likely_ornamental_or_introduced") or result["is_common_urban_ornamental"]
                            else "OUT_OF_RANGE"
                        )
                    ),
                }
            )
        result["candidate_checks"] = checks

    if include_geojson and geojson_blob is not None:
        result["geojson"] = geojson_blob

    result["duration_ms"] = int((time.monotonic() - t0) * 1000)
    return result
