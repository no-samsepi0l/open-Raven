"""Fabrique du ToolBundle OSINT/OSM (ddgs, Wikipedia/Wikidata, Nominatim/Photon, Overpass QL) pour Gemini."""

from __future__ import annotations

import uuid
from typing import Any

from google.genai import types

from backend.agents.base import AgentContext, ToolBundle
from backend.core.config import Settings, get_settings
from backend.schemas.investigation import OverpassQueryRecord, WebSearchRecord
from backend.tools.osm_geospatial import build_bellingcat_proximity_ql, execute_overpass_ql, geocode_osm
from backend.tools.solar_calc import compute_solar_position, parse_exif_datetime
from backend.tools.web_search import (
    lookup_wikipedia_and_wikidata,
    search_web_ddgs,
    search_wikidata_spatial_around,
)


MAX_WEB_SEARCHES_PER_CYCLE = 6


def build_default_tool_bundle(settings: Settings | None = None) -> ToolBundle:
    """Construit les déclarations d'outils Gemini + handlers asynchrones réels (0 €)."""
    cfg = settings or get_settings()

    declarations = [
        types.FunctionDeclaration(
            name="web_search",
            description=(
                "Effectue une recherche Web gratuite via DuckDuckGo (ddgs) pour identifier une enseigne, "
                "un commerce, un texte OCR, un numéro de voirie, un téléphone ou un repère urbain afin de trouver "
                "l'adresse exacte (quartier, rue, numéro)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Requête de recherche ciblée (ex. '\"GYD sport\" Roma 45' ou '\"PALLOTTO\" Roma').",
                    ),
                    "region": types.Schema(
                        type=types.Type.STRING,
                        description="Code région optionnel (ex. 'it-it', 'fr-fr', 'wt-wt'). Défaut: 'wt-wt'.",
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="wiki_lookup",
            description=(
                "Interroge gratuitement Wikipedia et Wikidata pour identifier un monument, une place, "
                "une gare, une église ou un quartier connu et récupérer ses coordonnées GPS officielles."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="Nom du lieu, monument ou entité."),
                    "lang": types.Schema(
                        type=types.Type.STRING,
                        description="Code langue ISO 639-1 (ex. 'fr', 'en', 'it', 'de'). Défaut: 'en'.",
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="geocode_place",
            description=(
                "Géocode une adresse, une rue, un carrefour, un commerce ou un quartier via OpenStreetMap "
                "(Nominatim avec fallback Photon) pour obtenir des coordonnées exactes (lat, lng) et le détail "
                "d'adresse (quartier, rue, numéro)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Adresse complète ou lieu précis (ex. 'Via ..., 45, Roma, Italia').",
                    ),
                    "country_code": types.Schema(
                        type=types.Type.STRING,
                        description="Code pays ISO2 optionnel (ex. 'it', 'fr', 'de').",
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="run_overpass_ql",
            description=(
                "Exécute une requête Overpass QL sur OpenStreetMap lorsque plusieurs contraintes spatiales "
                "coexistent (ex. magasin de sport + numéro 45, ou pharmacie + arrêt de tram dans un rayon de 100 m). "
                "OBLIGATOIRE : doit inclure `[out:json][timeout:15];`, une `bbox` réduite (<=0.5°) ou `(around:R,lat,lng)` "
                "avec R<=5000, et se terminer strictement par `out center 25;`."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "purpose": types.Schema(
                        type=types.Type.STRING,
                        description="Objectif court en français de cette requête spatiale.",
                    ),
                    "query_ql": types.Schema(
                        type=types.Type.STRING,
                        description="Requête Overpass QL complète respectant [out:json][timeout:15]; ... out center 25;",
                    ),
                },
                required=["purpose", "query_ql"],
            ),
        ),
        types.FunctionDeclaration(
            name="osm_proximity_search",
            description=(
                "Outil combinatoire inspiré de Bellingcat OSM Search : trouve dans OpenStreetMap les lieux exacts "
                "où un critère principal (ex. 'addr:housenumber=45' ou 'shop=sports') coexiste à proximité immédiate "
                "(ex. <= 90 m) d'un ou plusieurs autres éléments (ex. ['amenity=cafe', 'highway=residential']). "
                "Zéro erreur de syntaxe Overpass."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "purpose": types.Schema(type=types.Type.STRING, description="Objectif de cette intersection OSM."),
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Latitude du centre de recherche."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Longitude du centre de recherche."),
                    "search_radius_m": types.Schema(
                        type=types.Type.NUMBER,
                        description="Rayon global autour du centre en mètres (100 à 5000).",
                    ),
                    "primary_tag": types.Schema(
                        type=types.Type.STRING,
                        description="Tag OSM principal (ex. 'addr:housenumber=45', 'shop=sports', 'name~GYD').",
                    ),
                    "nearby_tags": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Jusqu'à 3 tags OSM voisins requis à proximité (ex. ['shop', 'highway=residential']).",
                    ),
                    "proximity_m": types.Schema(
                        type=types.Type.NUMBER,
                        description="Distance maximale en mètres entre les éléments (défaut 90).",
                    ),
                },
                required=["purpose", "center_lat", "center_lng", "search_radius_m", "primary_tag"],
            ),
        ),
        types.FunctionDeclaration(
            name="wikidata_spatial_search",
            description=(
                "Interroge le graphe géospatial Wikidata SPARQL (wikibase:around) pour lister monuments, places, "
                "gares, stations de métro, églises et bâtiments notables dans un rayon donné autour de (lat, lng)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "lat": types.Schema(type=types.Type.NUMBER, description="Latitude."),
                    "lng": types.Schema(type=types.Type.NUMBER, description="Longitude."),
                    "radius_km": types.Schema(type=types.Type.NUMBER, description="Rayon en km (0.2 à 10.0)."),
                },
                required=["lat", "lng"],
            ),
        ),
    ]

    async def _handle_web_search(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        region = str(args.get("region") or "wt-wt").strip()
        norm_key = " ".join(query.lower().split())
        if not norm_key:
            return {"query": query, "result_count": 0, "results": [], "error": "Requête vide."}

        if norm_key in ctx.executed_web_queries:
            return {
                "query": query,
                "skipped": True,
                "result_count": 0,
                "results": [],
                "message": "Requête déjà exécutée précédemment — essaie une autre piste ou un autre outil (geocode_place / run_overpass_ql).",
            }

        cycle = ctx.state.current_cycle
        used_this_cycle = ctx.cycle_web_search_counts.get(cycle, 0)
        if used_this_cycle >= MAX_WEB_SEARCHES_PER_CYCLE:
            return {
                "query": query,
                "budget_reached": True,
                "result_count": 0,
                "results": [],
                "message": (
                    f"Budget de {MAX_WEB_SEARCHES_PER_CYCLE} recherches web atteint pour le cycle {cycle}. "
                    "Passe immédiatement à geocode_place, run_overpass_ql (filtre addr:housenumber dans le quartier) ou à la synthèse."
                ),
            }

        ctx.executed_web_queries.add(norm_key)
        ctx.cycle_web_search_counts[cycle] = used_this_cycle + 1

        snippets, duration_ms = await search_web_ddgs(query, region=region, max_results=6)
        record = WebSearchRecord(
            id=f"ws_{uuid.uuid4().hex[:8]}",
            cycle=cycle,
            source="duckduckgo",
            query=query,
            result_count=len(snippets),
            snippets=snippets,
            duration_ms=duration_ms,
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return {"query": query, "result_count": len(snippets), "results": snippets}

    async def _handle_wiki_lookup(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        lang = str(args.get("lang") or "en").strip()
        snippets, duration_ms = await lookup_wikipedia_and_wikidata(
            query,
            lang=lang,
            limit=4,
            user_agent=cfg.http_user_agent,
        )
        compact = [
            {
                "title": str(s.get("title") or ""),
                "url": str(s.get("url") or ""),
                "snippet": str(s.get("snippet") or ""),
            }
            for s in snippets
        ]
        record = WebSearchRecord(
            id=f"wk_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="wikipedia",
            query=f"[{lang}] {query}",
            result_count=len(snippets),
            snippets=compact,
            duration_ms=duration_ms,
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return {"query": query, "lang": lang, "results": snippets}

    async def _handle_geocode_place(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        country_code = str(args.get("country_code") or "").strip() or None
        places, provider_used, duration_ms = await geocode_osm(
            query,
            country_code=country_code,
            limit=5,
            user_agent=cfg.http_user_agent,
        )
        return {
            "query": query,
            "provider": provider_used,
            "duration_ms": duration_ms,
            "count": len(places),
            "places": places,
        }

    async def _handle_overpass_ql(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        purpose = str(args.get("purpose") or "Requête spatiale OSM").strip()
        query_ql = str(args.get("query_ql") or "").strip()
        outcome = await execute_overpass_ql(query_ql, user_agent=cfg.http_user_agent)

        record = OverpassQueryRecord(
            id=f"ovp_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            purpose=purpose,
            query_ql=outcome["query_ql"],
            endpoint_used=outcome["endpoint_used"],
            validated=outcome["validated"],
            elements_found=outcome["elements_found"],
            extracted_points=outcome["extracted_points"],
            error=outcome["error"],
            duration_ms=outcome["duration_ms"],
        )
        ctx.state.overpass_queries.append(record)
        ctx.emit("overpass_query", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_osm_proximity(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        purpose = str(args.get("purpose") or "Intersection Bellingcat OSM").strip()
        try:
            ql = build_bellingcat_proximity_ql(
                center_lat=float(args["center_lat"]),
                center_lng=float(args["center_lng"]),
                search_radius_m=float(args.get("search_radius_m", 1500)),
                primary_tag=str(args["primary_tag"]),
                nearby_tags=[str(x) for x in (args.get("nearby_tags") or [])],
                proximity_m=float(args.get("proximity_m", 90)),
            )
        except Exception as exc:
            return {"validated": False, "error": str(exc), "extracted_points": []}

        outcome = await execute_overpass_ql(ql, user_agent=cfg.http_user_agent)
        record = OverpassQueryRecord(
            id=f"ovp_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            purpose=f"[Bellingcat OSM] {purpose}",
            query_ql=outcome["query_ql"],
            endpoint_used=outcome["endpoint_used"],
            validated=outcome["validated"],
            elements_found=outcome["elements_found"],
            extracted_points=outcome["extracted_points"],
            error=outcome["error"],
            duration_ms=outcome["duration_ms"],
        )
        ctx.state.overpass_queries.append(record)
        ctx.emit("overpass_query", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_wikidata_spatial(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        lat = float(args["lat"])
        lng = float(args["lng"])
        radius_km = float(args.get("radius_km", 1.5))
        items, duration_ms = await search_wikidata_spatial_around(
            lat, lng, radius_km=radius_km, user_agent=cfg.http_user_agent
        )
        record = WebSearchRecord(
            id=f"wd_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="wikidata",
            query=f"SPARQL around ({lat:.4f}, {lng:.4f}) ±{radius_km:.1f}km",
            result_count=len(items),
            snippets=[
                {"title": str(x.get("title") or ""), "url": str(x.get("url") or ""), "snippet": str(x.get("snippet") or "")}
                for x in items
            ],
            duration_ms=duration_ms,
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")

        solar_info = None
        if ctx.state.exif and ctx.state.exif.datetime_original:
            dt = parse_exif_datetime(ctx.state.exif.datetime_original)
            if dt:
                az, el = compute_solar_position(lat, lng, dt)
                solar_info = {"sun_azimuth_deg": az, "sun_elevation_deg": el}
        return {"count": len(items), "places": items, "solar_check": solar_info}

    return ToolBundle(
        declarations=declarations,
        handlers={
            "web_search": _handle_web_search,
            "wiki_lookup": _handle_wiki_lookup,
            "geocode_place": _handle_geocode_place,
            "run_overpass_ql": _handle_overpass_ql,
            "osm_proximity_search": _handle_osm_proximity,
            "wikidata_spatial_search": _handle_wikidata_spatial,
        },
    )
