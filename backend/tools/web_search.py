"""Recherche Web OSINT gratuite via DuckDuckGo (ddgs) et Wikipedia / Wikidata."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx
from ddgs import DDGS

logger = logging.getLogger(__name__)


def _run_ddgs_sync(query: str, region: str, max_results: int) -> list[dict[str, str]]:
    """Exécute ddgs.text de manière synchrone sans le moteur wikipedia cassé sur wt-wt."""
    clean_results: list[dict[str, str]] = []
    # Évite `backend="auto"` qui déclenche wt.wikipedia.org (DNSError) quand region="wt-wt"
    for backend in ("duckduckgo", "yahoo", "bing"):
        try:
            with DDGS(timeout=12) as ddgs:
                raw = ddgs.text(
                    query,
                    region=region or "wt-wt",
                    safesearch="moderate",
                    max_results=max_results,
                    backend=backend,
                )
            if raw:
                for item in raw[:max_results]:
                    clean_results.append(
                        {
                            "title": str(item.get("title") or "").strip()[:180],
                            "url": str(item.get("href") or item.get("url") or "").strip()[:300],
                            "snippet": str(item.get("body") or item.get("snippet") or "").strip()[:360],
                        }
                    )
                if clean_results:
                    return clean_results
        except Exception as exc:
            logger.debug("ddgs backend=%s échec pour %r : %s", backend, query, exc)
            continue
    return clean_results


async def search_web_ddgs(
    query: str,
    *,
    region: str = "wt-wt",
    max_results: int = 6,
    timeout_s: float = 18.0,
) -> tuple[list[dict[str, str]], int]:
    """Recherche Web gratuite via ddgs. Retourne (snippets, duration_ms)."""
    t0 = time.monotonic()
    cleaned_query = query.strip()
    if not cleaned_query:
        return [], 0

    clamped_max = max(1, min(10, int(max_results)))
    try:
        results = await asyncio.wait_for(
            asyncio.to_thread(_run_ddgs_sync, cleaned_query, region, clamped_max),
            timeout=timeout_s,
        )
    except asyncio.TimeoutError:
        logger.warning("Timeout ddgs (%ss) pour la requête : %r", timeout_s, cleaned_query)
        results = []
    except Exception as exc:
        logger.warning("Erreur ddgs pour %r : %s", cleaned_query, exc)
        results = []

    duration_ms = int((time.monotonic() - t0) * 1000)
    return results, duration_ms


async def lookup_wikipedia_and_wikidata(
    query: str,
    *,
    lang: str = "en",
    limit: int = 4,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
) -> tuple[list[dict[str, Any]], int]:
    """Interroge Wikipedia (recherche + coordonnées) et Wikidata (entités + P625) gratuitement."""
    t0 = time.monotonic()
    cleaned_query = query.strip()
    if not cleaned_query:
        return [], 0

    safe_lang = "".join(ch for ch in lang.lower() if ch.isalpha())[:5] or "en"
    clamped_limit = max(1, min(6, int(limit)))
    headers = {"User-Agent": user_agent}
    snippets: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=6.0), headers=headers) as client:
        wiki_task = client.get(
            f"https://{safe_lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": cleaned_query,
                "gsrlimit": clamped_limit,
                "prop": "extracts|coordinates|info",
                "exintro": "1",
                "explaintext": "1",
                "exsentences": "3",
                "inprop": "url",
                "format": "json",
            },
        )
        wd_task = client.get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbsearchentities",
                "search": cleaned_query,
                "language": safe_lang,
                "limit": min(3, clamped_limit),
                "format": "json",
            },
        )
        wiki_res, wd_res = await asyncio.gather(wiki_task, wd_task, return_exceptions=True)

        if isinstance(wiki_res, httpx.Response) and wiki_res.status_code == 200:
            pages = (wiki_res.json().get("query") or {}).get("pages") or {}
            for page in sorted(pages.values(), key=lambda p: p.get("index", 999)):
                coords = (page.get("coordinates") or [{}])[0]
                lat = coords.get("lat")
                lng = coords.get("lon")
                extract = str(page.get("extract") or "").strip().replace("\n", " ")[:340]
                if lat is not None and lng is not None:
                    extract = f"[GPS: {lat:.6f}, {lng:.6f}] {extract}"
                snippets.append(
                    {
                        "source": "wikipedia",
                        "title": str(page.get("title") or "").strip(),
                        "url": str(page.get("fullurl") or "").strip(),
                        "snippet": extract,
                        "lat": lat,
                        "lng": lng,
                    }
                )

        if isinstance(wd_res, httpx.Response) and wd_res.status_code == 200:
            entities = wd_res.json().get("search") or []
            entity_ids = [e.get("id") for e in entities if e.get("id")]
            coords_by_qid: dict[str, tuple[float, float]] = {}

            if entity_ids:
                try:
                    claims_resp = await client.get(
                        "https://www.wikidata.org/w/api.php",
                        params={
                            "action": "wbgetentities",
                            "ids": "|".join(entity_ids[:3]),
                            "props": "claims",
                            "format": "json",
                        },
                    )
                    if claims_resp.status_code == 200:
                        ent_map = claims_resp.json().get("entities") or {}
                        for qid, ent in ent_map.items():
                            p625 = ((ent.get("claims") or {}).get("P625") or [])
                            if p625:
                                val = ((p625[0].get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}
                                if "latitude" in val and "longitude" in val:
                                    coords_by_qid[qid] = (float(val["latitude"]), float(val["longitude"]))
                except Exception:
                    pass

            for entity in entities:
                qid = str(entity.get("id") or "")
                desc = str(entity.get("description") or "").strip()
                lat, lng = coords_by_qid.get(qid, (None, None))
                if lat is not None and lng is not None:
                    desc = f"[GPS: {lat:.6f}, {lng:.6f}] {desc}"
                snippets.append(
                    {
                        "source": "wikidata",
                        "title": f"{entity.get('label', qid)} ({qid})",
                        "url": f"https://www.wikidata.org/wiki/{qid}" if qid else "",
                        "snippet": desc[:300],
                        "lat": lat,
                        "lng": lng,
                    }
                )

    duration_ms = int((time.monotonic() - t0) * 1000)
    return snippets, duration_ms


async def search_wikidata_spatial_around(
    lat: float,
    lng: float,
    *,
    radius_km: float = 1.5,
    lang: str = "fr",
    limit: int = 12,
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
) -> tuple[list[dict[str, Any]], int]:
    """
    Interroge le service SPARQL géospatial Wikidata (`wikibase:around`, 0 €, sans clé)
    pour extraire monuments, gares, places, églises et bâtiments notables autour d'un point.
    """
    t0 = time.monotonic()
    clamped_km = max(0.1, min(15.0, float(radius_km)))
    clamped_limit = max(3, min(20, int(limit)))
    safe_lang = "".join(ch for ch in lang.lower() if ch.isalpha())[:5] or "en"

    sparql = f"""
    SELECT ?place ?placeLabel ?placeDescription ?location ?dist WHERE {{
      SERVICE wikibase:around {{
        ?place wdt:P625 ?location .
        bd:serviceParam wikibase:center "Point({lng:.6f} {lat:.6f})"^^geo:wktLiteral .
        bd:serviceParam wikibase:radius "{clamped_km:.2f}" .
        bd:serviceParam wikibase:distance ?dist .
      }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "{safe_lang},it,en,fr". }}
    }}
    ORDER BY ASC(?dist)
    LIMIT {clamped_limit}
    """

    headers = {
        "User-Agent": user_agent,
        "Accept": "application/sparql-results+json",
    }
    items: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=5.0), headers=headers) as client:
            resp = await client.get("https://query.wikidata.org/sparql", params={"query": sparql})
            if resp.status_code == 200:
                bindings = ((resp.json().get("results") or {}).get("bindings")) or []
                for row in bindings:
                    loc_wkt = str((row.get("location") or {}).get("value") or "")
                    p_lat, p_lng = None, None
                    if loc_wkt.startswith("Point(") and loc_wkt.endswith(")"):
                        parts = loc_wkt[6:-1].split()
                        if len(parts) == 2:
                            p_lng, p_lat = round(float(parts[0]), 6), round(float(parts[1]), 6)
                    uri = str((row.get("place") or {}).get("value") or "")
                    label = str((row.get("placeLabel") or {}).get("value") or "")
                    desc = str((row.get("placeDescription") or {}).get("value") or "")
                    dist_km = float((row.get("dist") or {}).get("value") or 0.0)
                    items.append(
                        {
                            "title": label,
                            "url": uri,
                            "snippet": f"[{int(dist_km * 1000)}m] {desc} ({p_lat}, {p_lng})".strip(),
                            "lat": p_lat,
                            "lng": p_lng,
                        }
                    )
    except Exception as exc:
        logger.warning("Wikidata SPARQL around échec : %s", exc)

    return items, int((time.monotonic() - t0) * 1000)
