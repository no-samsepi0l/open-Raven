"""Résolution rapide de zones administratives (Régions & Villes) avec polygones GeoJSON simplifiés et cache spatial."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Literal

import httpx

from backend.tools.osm_geospatial import (
    NOMINATIM_SEARCH_URL,
    PHOTON_SEARCH_URL,
    _acquire_nominatim_slot,
)

logger = logging.getLogger(__name__)

NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
PHOTON_REVERSE_URL = "https://photon.komoot.io/reverse"

AreaScope = Literal["all", "region", "city"]
AreaType = Literal["region", "city"]

_CACHE_TTL_SECONDS = 1800.0
_MAX_SEARCH_CACHE = 256
_MAX_SPATIAL_CACHE_PER_BUCKET = 120

_SEARCH_CACHE: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}
_SPATIAL_CACHE: dict[str, list[tuple[float, dict[str, Any]]]] = {
    "country": [],
    "region": [],
    "city": [],
}

_CITY_TYPES = {
    "city",
    "town",
    "village",
    "municipality",
    "suburb",
    "borough",
    "city_district",
    "quarter",
    "hamlet",
    "locality",
}
_REGION_TYPES = {
    "country",
    "state",
    "region",
    "province",
    "county",
    "state_district",
    "administrative",
    "territory",
    "island",
    "archipelago",
}


def clear_admin_boundary_caches() -> None:
    """Vide les caches mémoire (utile pour les tests unitaires)."""
    _SEARCH_CACHE.clear()
    for bucket in _SPATIAL_CACHE.values():
        bucket.clear()


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _ring_signed_area(ring: list[list[float]]) -> float:
    """Aire signée (formule de Gauss) : > 0 = sens anti-horaire (CCW, RFC 7946 extérieur)."""
    if len(ring) < 3:
        return 0.0
    acc = 0.0
    n = len(ring)
    for i in range(n - 1):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[i + 1][0], ring[i + 1][1]
        acc += (x1 * y2) - (x2 * y1)
    return 0.5 * acc


def _decimate_ring(ring: list[Any], *, max_points: int = 200, ccw: bool = True) -> list[list[float]] | None:
    pts: list[list[float]] = []
    for coord in ring:
        if not isinstance(coord, (list, tuple)) or len(coord) < 2:
            continue
        try:
            lng = round(float(coord[0]), 5)
            lat = round(max(-85.0, min(85.0, float(coord[1]))), 5)
            pts.append([lng, lat])
        except (TypeError, ValueError):
            continue

    if len(pts) < 3:
        return None
    if pts[0] != pts[-1]:
        pts.append([pts[0][0], pts[0][1]])

    if len(pts) > max_points:
        step = (len(pts) - 1) / float(max_points - 1)
        sampled = [pts[min(len(pts) - 1, int(round(i * step)))] for i in range(max_points - 1)]
        sampled.append([sampled[0][0], sampled[0][1]])
        pts = sampled

    area = _ring_signed_area(pts)
    if abs(area) < 1e-12:
        return None
    if ccw and area < 0:
        pts.reverse()
    elif not ccw and area > 0:
        pts.reverse()
    return pts


def _bbox_area_of_ring(ring: list[list[float]]) -> float:
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def simplify_geojson_geometry(raw_geojson: dict[str, Any] | None) -> dict[str, Any] | None:
    """Nettoie, décime et garantit l'orientation RFC 7946 (CCW extérieur) pour MapLibre Globe 3D."""
    if not isinstance(raw_geojson, dict):
        return None
    gtype = raw_geojson.get("type")
    coords = raw_geojson.get("coordinates")
    if not isinstance(coords, list):
        return None

    if gtype == "Polygon":
        cleaned_rings: list[list[list[float]]] = []
        for idx, ring in enumerate(coords[:4]):
            dec = _decimate_ring(ring, max_points=220 if idx == 0 else 80, ccw=(idx == 0))
            if dec is not None:
                cleaned_rings.append(dec)
        if not cleaned_rings:
            return None
        return {"type": "Polygon", "coordinates": cleaned_rings}

    if gtype == "MultiPolygon":
        polys: list[tuple[float, list[list[list[float]]]]] = []
        for poly in coords:
            if not isinstance(poly, list) or not poly:
                continue
            outer = _decimate_ring(poly[0], max_points=160, ccw=True)
            if outer is None:
                continue
            rings = [outer]
            for hole in poly[1:3]:
                h_dec = _decimate_ring(hole, max_points=60, ccw=False)
                if h_dec is not None:
                    rings.append(h_dec)
            polys.append((_bbox_area_of_ring(outer), rings))
        if not polys:
            return None
        # Conserve les plus grands polygones (évite d'envoyer des milliers de micro-îlots)
        polys.sort(key=lambda item: item[0], reverse=True)
        top_polys = [rings for _, rings in polys[:12]]
        if len(top_polys) == 1:
            return {"type": "Polygon", "coordinates": top_polys[0]}
        return {"type": "MultiPolygon", "coordinates": top_polys}

    return None


def build_geodesic_polygon(lat: float, lng: float, radius_m: float, steps: int = 48) -> dict[str, Any]:
    """Construit un polygone circulaire géodésique CCW (fallback propre si l'API ne renvoie pas de polygone)."""
    earth_r = 6371000.0
    clamped_m = max(500.0, min(650_000.0, float(radius_m)))
    ang = clamped_m / earth_r
    safe_lat = max(-78.0, min(78.0, float(lat)))
    lat_rad = math.radians(safe_lat)
    lng_rad = math.radians(float(lng))

    ring: list[list[float]] = []
    for i in range(steps):
        bearing = -((i / float(steps)) * 2.0 * math.pi)
        sin_lat2 = math.sin(lat_rad) * math.cos(ang) + math.cos(lat_rad) * math.sin(ang) * math.cos(bearing)
        lat2 = math.asin(max(-1.0, min(1.0, sin_lat2)))
        y = math.sin(bearing) * math.sin(ang) * math.cos(lat_rad)
        x = math.cos(ang) - math.sin(lat_rad) * math.sin(lat2)
        d_lng = math.atan2(y, x)
        p_lng = round(math.degrees(lng_rad + d_lng), 5)
        p_lat = round(max(-84.0, min(84.0, math.degrees(lat2))), 5)
        ring.append([p_lng, p_lat])
    ring.append([ring[0][0], ring[0][1]])
    return {"type": "Polygon", "coordinates": [ring]}


def _point_in_ring(lng: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        intersects = ((yi > lat) != (yj > lat)) and (
            lng < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def point_in_geojson(lng: float, lat: float, geometry: dict[str, Any] | None) -> bool:
    """Teste rapidement si (lng, lat) appartient à un Polygon ou MultiPolygon GeoJSON."""
    if not isinstance(geometry, dict):
        return False
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if not isinstance(coords, list):
        return False

    if gtype == "Polygon" and coords:
        if not _point_in_ring(lng, lat, coords[0]):
            return False
        for hole in coords[1:]:
            if _point_in_ring(lng, lat, hole):
                return False
        return True

    if gtype == "MultiPolygon":
        for poly in coords:
            if not isinstance(poly, list) or not poly:
                continue
            if _point_in_ring(lng, lat, poly[0]):
                if not any(_point_in_ring(lng, lat, hole) for hole in poly[1:]):
                    return True
    return False


def _bbox_and_radius(
    raw_bbox: list[Any] | None,
    lat: float,
    lng: float,
    area_type: AreaType,
) -> tuple[list[float], float]:
    """Convertit la boundingbox Nominatim [south, north, west, east] en [min_lng, min_lat, max_lng, max_lat] + rayon."""
    if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
        try:
            south, north, west, east = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
            min_lat, max_lat = min(south, north), max(south, north)
            min_lng, max_lng = min(west, east), max(west, east)
            diag_m = _haversine_m(min_lat, min_lng, max_lat, max_lng)
            radius_m = max(1200.0, min(1_500_000.0, diag_m * 0.5))
            return [round(min_lng, 5), round(min_lat, 5), round(max_lng, 5), round(max_lat, 5)], round(radius_m, 1)
        except (TypeError, ValueError):
            pass

    default_r = 8500.0 if area_type == "city" else 85_000.0
    d_lat = default_r / 111_320.0
    d_lng = default_r / max(15_000.0, 111_320.0 * math.cos(math.radians(lat)))
    bbox = [round(lng - d_lng, 5), round(lat - d_lat, 5), round(lng + d_lng, 5), round(lat + d_lat, 5)]
    return bbox, default_r


def _classify_nominatim_area_type(item: dict[str, Any], preferred_scope: AreaScope) -> AreaType:
    addresstype = str(item.get("addresstype") or "").lower()
    osm_type = str(item.get("type") or "").lower()
    osm_class = str(item.get("class") or "").lower()
    place_rank = int(item.get("place_rank") or 0)

    if addresstype in _CITY_TYPES or osm_type in _CITY_TYPES:
        return "city"
    if addresstype in _REGION_TYPES or osm_type in _REGION_TYPES:
        if addresstype == "administrative" and place_rank >= 15:
            return "city"
        if osm_type == "administrative" and place_rank >= 15:
            return "city"
        return "region"
    if osm_class == "boundary" and place_rank >= 15:
        return "city"
    if preferred_scope == "city":
        return "city"
    return "region"


def _normalize_nominatim_item(
    item: dict[str, Any],
    *,
    preferred_scope: AreaScope,
    source: str = "nominatim",
) -> dict[str, Any] | None:
    try:
        lat = round(float(item["lat"]), 6)
        lng = round(float(item["lon"]), 6)
    except (KeyError, TypeError, ValueError):
        return None

    addr = item.get("address") or {}
    area_type = _classify_nominatim_area_type(item, preferred_scope)
    country = str(addr.get("country") or "").strip() or None
    region = str(
        addr.get("state")
        or addr.get("region")
        or addr.get("province")
        or addr.get("county")
        or ""
    ).strip() or None
    city = str(
        addr.get("city")
        or addr.get("town")
        or addr.get("municipality")
        or addr.get("village")
        or addr.get("borough")
        or ""
    ).strip() or None

    raw_name = str(item.get("name") or "").strip()
    if area_type == "city":
        short_name = raw_name or city or str(item.get("display_name") or "").split(",")[0].strip()
    else:
        short_name = raw_name or region or country or str(item.get("display_name") or "").split(",")[0].strip()
    if not short_name:
        return None

    label_parts: list[str] = [short_name]
    if area_type == "city" and region and region.lower() != short_name.lower():
        label_parts.append(region)
    if country and country.lower() != short_name.lower():
        label_parts.append(country)
    label = ", ".join(label_parts)

    bbox, radius_m = _bbox_and_radius(item.get("boundingbox"), lat, lng, area_type)
    geom = simplify_geojson_geometry(item.get("geojson"))
    if geom is None:
        geom = build_geodesic_polygon(lat, lng, radius_m)

    osm_t = str(item.get("osm_type") or "area")
    osm_id = str(item.get("osm_id") or f"{lat:.4f}_{lng:.4f}")
    return {
        "id": f"osm:{osm_t}:{osm_id}",
        "label": label,
        "short_name": short_name,
        "area_type": area_type,
        "country": country,
        "region": region,
        "city": city if area_type == "city" else None,
        "lat": lat,
        "lng": lng,
        "radius_m": radius_m,
        "bbox": bbox,
        "geojson": geom,
        "source": source,
    }


def _store_in_spatial_cache(bucket: str, area: dict[str, Any]) -> None:
    now = time.monotonic()
    entries = _SPATIAL_CACHE.setdefault(bucket, [])
    entries[:] = [
        (ts, existing)
        for ts, existing in entries
        if (now - ts) < _CACHE_TTL_SECONDS and existing.get("id") != area.get("id")
    ]
    entries.insert(0, (now, area))
    if len(entries) > _MAX_SPATIAL_CACHE_PER_BUCKET:
        del entries[_MAX_SPATIAL_CACHE_PER_BUCKET:]


def _lookup_spatial_cache(bucket: str, lat: float, lng: float) -> dict[str, Any] | None:
    now = time.monotonic()
    entries = _SPATIAL_CACHE.get(bucket, [])
    for ts, area in entries:
        if (now - ts) >= _CACHE_TTL_SECONDS:
            continue
        bbox = area.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            if not (bbox[0] <= lng <= bbox[2] and bbox[1] <= lat <= bbox[3]):
                continue
        if point_in_geojson(lng, lat, area.get("geojson")):
            return {**area, "source": "cache"}
    return None


async def search_admin_areas(
    query: str,
    *,
    scope: AreaScope = "all",
    limit: int = 6,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
) -> list[dict[str, Any]]:
    """Recherche des régions ou villes par texte et retourne leurs polygones GeoJSON prêts pour la carte."""
    cleaned = " ".join(query.strip().split())
    if len(cleaned) < 2:
        return []

    clamped_limit = max(1, min(10, int(limit)))
    cache_key = (cleaned.lower(), scope)
    now = time.monotonic()
    cached = _SEARCH_CACHE.get(cache_key)
    if cached is not None and (now - cached[0]) < _CACHE_TTL_SECONDS:
        return cached[1][:clamped_limit]

    headers = {"User-Agent": user_agent, "Accept-Language": "fr,en"}
    results: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0), headers=headers) as client:
        # 1. Nominatim (fournit les vrais contours administratifs polygon_geojson=1)
        try:
            await _acquire_nominatim_slot()
            params: dict[str, Any] = {
                "q": cleaned,
                "format": "jsonv2",
                "addressdetails": 1,
                "polygon_geojson": 1,
                "polygon_threshold": 0.005,
                "limit": min(12, clamped_limit + 4),
            }
            if scope == "city":
                params["featureType"] = "settlement"
            elif scope == "region":
                params["featureType"] = "state"

            resp = await client.get(NOMINATIM_SEARCH_URL, params=params)
            raw_items = resp.json() if resp.status_code == 200 else []
            # Si featureType="state" est trop strict (ex. pays ou département), retente sans filtre featureType
            if (not isinstance(raw_items, list) or not raw_items) and "featureType" in params:
                await _acquire_nominatim_slot()
                params.pop("featureType", None)
                resp = await client.get(NOMINATIM_SEARCH_URL, params=params)
                raw_items = resp.json() if resp.status_code == 200 else []

            if isinstance(raw_items, list):
                seen_ids: set[str] = set()
                for item in raw_items:
                    if not isinstance(item, dict):
                        continue
                    osm_class = str(item.get("class") or "").lower()
                    if osm_class not in ("boundary", "place", ""):
                        continue
                    normalized = _normalize_nominatim_item(item, preferred_scope=scope, source="nominatim")
                    if normalized is None or normalized["id"] in seen_ids:
                        continue
                    if scope != "all" and normalized["area_type"] != scope:
                        # Garde uniquement si aucun résultat exact n'est trouvé plus loin
                        continue
                    seen_ids.add(normalized["id"])
                    results.append(normalized)
                    bucket = "city" if normalized["area_type"] == "city" else "region"
                    _store_in_spatial_cache(bucket, normalized)
                    if len(results) >= clamped_limit:
                        break

                # Si le filtre strict a tout éliminé (ex. recherche d'une métropole en mode région), assouplit
                if not results:
                    for item in raw_items:
                        if not isinstance(item, dict):
                            continue
                        normalized = _normalize_nominatim_item(item, preferred_scope=scope, source="nominatim")
                        if normalized is None or normalized["id"] in seen_ids:
                            continue
                        seen_ids.add(normalized["id"])
                        results.append(normalized)
                        if len(results) >= clamped_limit:
                            break
        except Exception as exc:
            logger.warning("Nominatim search_admin_areas échec pour %r (%s) — fallback Photon", cleaned, exc)

        # 2. Fallback Photon (sans contour administratif -> polygone géodésique propre)
        if not results:
            try:
                resp = await client.get(PHOTON_SEARCH_URL, params={"q": cleaned, "limit": clamped_limit + 2})
                if resp.status_code == 200:
                    features = (resp.json() or {}).get("features") or []
                    for feat in features:
                        coords = (feat.get("geometry") or {}).get("coordinates") or []
                        if len(coords) < 2:
                            continue
                        props = feat.get("properties") or {}
                        osm_val = str(props.get("osm_value") or props.get("type") or "").lower()
                        area_type: AreaType = (
                            "city"
                            if (osm_val in _CITY_TYPES or scope == "city")
                            else "region"
                        )
                        if scope != "all" and area_type != scope:
                            continue
                        name = str(props.get("name") or props.get("city") or props.get("state") or "").strip()
                        if not name:
                            continue
                        lng, lat = round(float(coords[0]), 6), round(float(coords[1]), 6)
                        extent = props.get("extent")  # Photon: [west, north, east, south]
                        raw_bbox = (
                            [extent[3], extent[1], extent[0], extent[2]]
                            if isinstance(extent, list) and len(extent) == 4
                            else None
                        )
                        bbox, radius_m = _bbox_and_radius(raw_bbox, lat, lng, area_type)
                        country = str(props.get("country") or "").strip() or None
                        region = str(props.get("state") or props.get("county") or "").strip() or None
                        label_parts = [name]
                        if area_type == "city" and region and region.lower() != name.lower():
                            label_parts.append(region)
                        if country and country.lower() != name.lower():
                            label_parts.append(country)
                        results.append(
                            {
                                "id": f"photon:{props.get('osm_id') or f'{lat:.4f}_{lng:.4f}'}",
                                "label": ", ".join(label_parts),
                                "short_name": name,
                                "area_type": area_type,
                                "country": country,
                                "region": region,
                                "city": name if area_type == "city" else None,
                                "lat": lat,
                                "lng": lng,
                                "radius_m": radius_m,
                                "bbox": bbox,
                                "geojson": build_geodesic_polygon(lat, lng, radius_m),
                                "source": "photon",
                            }
                        )
                        if len(results) >= clamped_limit:
                            break
            except Exception as exc:
                logger.warning("Photon search_admin_areas échec pour %r : %s", cleaned, exc)

    if results:
        if len(_SEARCH_CACHE) >= _MAX_SEARCH_CACHE:
            oldest_key = min(_SEARCH_CACHE, key=lambda k: _SEARCH_CACHE[k][0])
            _SEARCH_CACHE.pop(oldest_key, None)
        _SEARCH_CACHE[cache_key] = (now, results)

    return results[:clamped_limit]


async def resolve_area_at_point(
    lat: float,
    lng: float,
    *,
    scope: AreaType = "region",
    map_zoom: float = 5.0,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
) -> dict[str, Any] | None:
    """
    Résout la région ou la ville administrative sous le pointeur (lat, lng) avec son polygone GeoJSON.
    Utilise un cache spatial point-dans-polygone en O(k) (< 1 ms) avant tout appel Nominatim.
    """
    clamped_lat = max(-85.0, min(85.0, float(lat)))
    # Normalise la longitude dans [-180, 180]
    norm_lng = ((float(lng) + 180.0) % 360.0) - 180.0

    is_country_zoom = scope == "region" and map_zoom < 3.2
    cache_bucket = "country" if is_country_zoom else scope

    # 1. Cache spatial instantané (< 1 ms si la souris reste dans la même région ou ville déjà connue)
    cached = _lookup_spatial_cache(cache_bucket, clamped_lat, norm_lng)
    if cached is not None:
        return cached

    headers = {"User-Agent": user_agent, "Accept-Language": "fr,en"}
    nominatim_zoom = 3 if is_country_zoom else (5 if scope == "region" else 10)

    async with httpx.AsyncClient(timeout=httpx.Timeout(9.0, connect=4.5), headers=headers) as client:
        # 2. Nominatim /reverse avec polygon_geojson=1
        try:
            await _acquire_nominatim_slot()
            resp = await client.get(
                NOMINATIM_REVERSE_URL,
                params={
                    "lat": f"{clamped_lat:.5f}",
                    "lon": f"{norm_lng:.5f}",
                    "zoom": nominatim_zoom,
                    "format": "jsonv2",
                    "addressdetails": 1,
                    "polygon_geojson": 1,
                    "polygon_threshold": 0.005,
                },
            )
            data = resp.json() if resp.status_code == 200 else None
            # Si on clique en plein océan -> Nominatim renvoie {"error": "Unable to geocode"}
            if isinstance(data, dict) and data.get("error"):
                return None

            # Si zoom=5 (région) ne renvoie pas de polygone ou rien de clair, essaie zoom=3 (pays)
            if (
                scope == "region"
                and not is_country_zoom
                and (not isinstance(data, dict) or not data.get("name"))
            ):
                await _acquire_nominatim_slot()
                resp = await client.get(
                    NOMINATIM_REVERSE_URL,
                    params={
                        "lat": f"{clamped_lat:.5f}",
                        "lon": f"{norm_lng:.5f}",
                        "zoom": 3,
                        "format": "jsonv2",
                        "addressdetails": 1,
                        "polygon_geojson": 1,
                        "polygon_threshold": 0.008,
                    },
                )
                data = resp.json() if resp.status_code == 200 else None

            if isinstance(data, dict) and not data.get("error"):
                normalized = _normalize_nominatim_item(data, preferred_scope=scope, source="nominatim")
                if normalized is not None:
                    # Force le type cohérent avec la portée sélectionnée pour l'UI
                    normalized["area_type"] = scope
                    _store_in_spatial_cache(cache_bucket, normalized)
                    return normalized
        except Exception as exc:
            logger.warning("Nominatim resolve_area_at_point échec (%s) — fallback Photon", exc)

        # 3. Fallback Photon /reverse
        try:
            resp = await client.get(
                PHOTON_REVERSE_URL,
                params={"lat": f"{clamped_lat:.5f}", "lon": f"{norm_lng:.5f}", "limit": 1},
            )
            if resp.status_code == 200:
                features = (resp.json() or {}).get("features") or []
                if features:
                    props = features[0].get("properties") or {}
                    country = str(props.get("country") or "").strip() or None
                    region = str(props.get("state") or props.get("county") or "").strip() or None
                    city = str(props.get("city") or props.get("name") or "").strip() or None
                    short_name = (
                        (city or region or country)
                        if scope == "city"
                        else (country if is_country_zoom else (region or country or city))
                    )
                    if short_name:
                        default_r = 7500.0 if scope == "city" else (240_000.0 if is_country_zoom else 75_000.0)
                        d_lat = default_r / 111_320.0
                        d_lng = default_r / max(15_000.0, 111_320.0 * math.cos(math.radians(clamped_lat)))
                        bbox = [
                            round(norm_lng - d_lng, 5),
                            round(clamped_lat - d_lat, 5),
                            round(norm_lng + d_lng, 5),
                            round(clamped_lat + d_lat, 5),
                        ]
                        radius_m = default_r
                        label_parts = [short_name]
                        if scope == "city" and region and region.lower() != short_name.lower():
                            label_parts.append(region)
                        if country and country.lower() != short_name.lower():
                            label_parts.append(country)
                        fallback_area = {
                            "id": f"photon:{scope}:{short_name.lower()}",
                            "label": ", ".join(label_parts),
                            "short_name": short_name,
                            "area_type": scope,
                            "country": country,
                            "region": region,
                            "city": short_name if scope == "city" else None,
                            "lat": round(clamped_lat, 6),
                            "lng": round(norm_lng, 6),
                            "radius_m": radius_m,
                            "bbox": bbox,
                            "geojson": build_geodesic_polygon(clamped_lat, norm_lng, radius_m),
                            "source": "photon",
                        }
                        _store_in_spatial_cache(cache_bucket, fallback_area)
                        return fallback_area
        except Exception as exc:
            logger.warning("Photon reverse fallback échec : %s", exc)

    return None
