"""Connecteurs OpenStreetMap gratuits : Overpass QL (validé + miroirs) et géocodage Nominatim / Photon."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

import httpx

from backend.tools.overpass_validator import OverpassValidationError, validate_overpass_ql

logger = logging.getLogger(__name__)

_SAFE_TAG_KEY = re.compile(r"^[A-Za-z0-9_:]{1,40}$")
_SAFE_TAG_VAL = re.compile(r"^[^\"'\\;\n\r]{1,60}$")

OVERPASS_MIRRORS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
PHOTON_SEARCH_URL = "https://photon.komoot.io/api/"

# Respect de la politique Nominatim (<= 1 req / seconde)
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
    Géocode une adresse, rue, commerce ou lieu via Nominatim (OSM) avec fallback automatique sur Photon.
    Retourne (places, provider_used, duration_ms).
    """
    t0 = time.monotonic()
    cleaned = query.strip()
    if not cleaned:
        return [], "none", 0

    clamped_limit = max(1, min(8, int(limit)))
    headers = {"User-Agent": user_agent, "Accept-Language": "fr,en"}

    async with httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=6.0), headers=headers) as client:
        # 1. Nominatim (primaire)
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
            logger.warning("Nominatim échec pour %r (%s) — fallback Photon", cleaned, exc)

        # 2. Photon (fallback gratuit Komoot)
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
            logger.warning("Photon fallback échec pour %r : %s", cleaned, exc)

    return [], "none", int((time.monotonic() - t0) * 1000)


async def execute_overpass_ql(
    query_ql: str,
    *,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    mirrors: tuple[str, ...] = OVERPASS_MIRRORS,
) -> dict[str, Any]:
    """
    Valide strictement la requête Overpass QL (`[timeout:15]`, bbox/around borné, `out center 25;`)
    puis l'exécute sur Overpass API avec bascule automatique sur miroirs en cas de 429/504.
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

    headers = {
        "User-Agent": user_agent,
        "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
    }
    last_error = "Aucun miroir Overpass joignable"

    async with httpx.AsyncClient(timeout=httpx.Timeout(17.0, connect=5.0), headers=headers) as client:
        for endpoint in mirrors:
            try:
                resp = await client.post(endpoint, data={"data": validated_ql})
                if resp.status_code in (429, 502, 503, 504):
                    last_error = f"HTTP {resp.status_code} sur {endpoint}"
                    logger.warning("Miroir Overpass saturé (%s) — essai miroir suivant", last_error)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                raw_elements = payload.get("elements") or []
                extracted: list[dict[str, Any]] = []
                for elem in raw_elements[:25]:
                    lat = elem.get("lat")
                    lng = elem.get("lon")
                    if (lat is None or lng is None) and isinstance(elem.get("center"), dict):
                        lat = elem["center"].get("lat")
                        lng = elem["center"].get("lon")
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
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_error = f"{type(exc).__name__} sur {endpoint}: {exc}"
                logger.warning("Échec Overpass sur %s : %s", endpoint, exc)
                continue

    return {
        "validated": True,
        "query_ql": validated_ql,
        "endpoint_used": mirrors[0] if mirrors else "",
        "elements_found": 0,
        "extracted_points": [],
        "error": last_error,
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }


def _parse_osm_tag_filter(expr: str) -> str:
    """Convertit 'shop=sports', 'addr:housenumber~45' ou 'amenity' en filtre Overpass sécurisé."""
    cleaned = expr.strip()
    for op in ("~", "="):
        if op in cleaned:
            k, v = cleaned.split(op, 1)
            k, v = k.strip(), v.strip()
            if not _SAFE_TAG_KEY.match(k) or not _SAFE_TAG_VAL.match(v):
                raise ValueError(f"Filtre OSM invalide : {expr}")
            if op == "~":
                return f'["{k}"~"{v}",i]'
            return f'["{k}"="{v}"]'
    if not _SAFE_TAG_KEY.match(cleaned):
        raise ValueError(f"Clé OSM invalide : {expr}")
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
    Compile un graphe d'intersection spatiale multi-critères inspiré de `bellingcat/osm-search`
    en Overpass QL 100 % valide (`[out:json][timeout:15]; ... out center 25;`).
    """
    radius = int(max(80, min(5000, round(search_radius_m))))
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
        # Filtre les éléments de `prev_set` situés à moins de `prox` mètres d'un élément `tag_filter`
        lines.append(f"nwr{tag_filter}(around.{prev_set}:{prox})->.near{idx};")
        lines.append(f"nwr.{prev_set}(around.near{idx}:{prox})->{next_set};")
        current_set = next_set

    lines.append(f"nwr.{current_set};")
    lines.append("out center 25;")
    return "".join(lines)
