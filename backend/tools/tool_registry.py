"""Fabrique du ToolBundle OSINT/OSM (ddgs, Wikipedia/Wikidata, Nominatim/Photon, Overpass QL) pour Gemini."""

from __future__ import annotations

import uuid
from typing import Any

from google.genai import types

from backend.agents.base import AgentContext, ToolBundle
from backend.core.config import Settings, get_settings
from backend.schemas.investigation import OverpassQueryRecord, WebSearchRecord
from backend.tools.dem_horizon import match_horizon_on_dem
from backend.tools.osm_geometry_matcher import search_osm_road_geometry
from backend.tools.osm_geospatial import (
    build_bellingcat_proximity_ql,
    build_village_or_road_topology_ql,
    execute_overpass_ql,
    geocode_osm,
    search_brand_across_region_osm,
)
from backend.tools.reverse_image import reverse_image_search_and_verify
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
        types.FunctionDeclaration(
            name="reverse_image_search",
            description=(
                "Recherche d'image inversée critique (Google Images/Lens si clé SerpApi + Wikimedia Commons + DuckDuckGo Images) "
                "avec vérification visuelle multimodale stricte : NE VALIDE UN RÉSULTAT QUE SI L'IDENTITÉ PHYSIQUE EXACTE DU BÂTIMENT "
                "OU DU LIEU EST >= 95 %. En dessous de 95 %, l'outil rejette automatiquement les faux sosies."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "visual_query": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Description visuelle/OCR précise du bâtiment, église, château, monument, devanture ou relief distinctif "
                            "à rechercher par correspondance d'image."
                        ),
                    ),
                    "crop_bbox": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.INTEGER),
                        description="Optionnel : bounding box [ymin, xmin, ymax, xmax] sur [0, 1000] isolant le bâtiment/monument cible.",
                    ),
                },
                required=["visual_query"],
            ),
        ),
        types.FunctionDeclaration(
            name="osm_village_topology_search",
            description=(
                "Trouve les villages, bourgs ou petites communes exactes dans la zone d'intersection des indices "
                "en croisant le type de localité ('village', 'town', 'hamlet' ou route 'ref~D 12') avec les éléments "
                "topologiques visibles autour (ex. ['amenity=place_of_worship', 'waterway', 'railway', 'junction=roundabout']). "
                "Idéal pour ne jamais se tromper de village sur Street View / Geotastic."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "purpose": types.Schema(type=types.Type.STRING, description="Objectif de la recherche de village/topologie."),
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Latitude du centre de convergence."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Longitude du centre de convergence."),
                    "search_radius_m": types.Schema(type=types.Type.NUMBER, description="Rayon en mètres (500 à 5000)."),
                    "place_or_road_tag": types.Schema(
                        type=types.Type.STRING,
                        description="Ex. 'village', 'hamlet', 'town', ou tag routier 'ref~SP 14'.",
                    ),
                    "nearby_features": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Éléments proches requis (ex. ['amenity=place_of_worship', 'waterway=river']).",
                    ),
                },
                required=["purpose", "center_lat", "center_lng", "place_or_road_tag"],
            ),
        ),
        types.FunctionDeclaration(
            name="osm_road_geometry_search",
            description=(
                "Matcher géométrique vectoriel sur les polylignes routières OpenStreetMap : trouve les tronçons exacts "
                "dont l'orientation boussole (`road_azimuth_deg` en degrés 0..360), le sens du virage au fond "
                "(`curve_direction`: 'straight', 'left', 'right', 'any') et la présence éventuelle d'un carrefour "
                "reproduisent la géométrie vue sur la photo."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "purpose": types.Schema(type=types.Type.STRING, description="Objectif de la recherche géométrique."),
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Latitude du centre."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Longitude du centre."),
                    "search_radius_m": types.Schema(type=types.Type.NUMBER, description="Rayon en mètres (300 à 5000)."),
                    "road_azimuth_deg": types.Schema(
                        type=types.Type.NUMBER,
                        description="Azimut boussole de la route devant la caméra (0=Nord, 90=Est, 180=Sud, 270=Ouest).",
                    ),
                    "curve_direction": types.Schema(
                        type=types.Type.STRING,
                        description="Sens du virage visible au loin : 'straight', 'left', 'right' ou 'any'.",
                    ),
                    "highway_filter": types.Schema(
                        type=types.Type.STRING,
                        description="Classes OSM séparées par '|' (ex. 'secondary|tertiary|unclassified').",
                    ),
                    "require_junction_ahead": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="True si un carrefour ou rond-point est visible devant la caméra.",
                    ),
                },
                required=["purpose", "center_lat", "center_lng", "road_azimuth_deg"],
            ),
        ),
        types.FunctionDeclaration(
            name="dem_horizon_search",
            description=(
                "Triangulation d'horizon 3D par lancer de rayons sur Modèle Numérique de Terrain (tuiles AWS Terrarium 0 €) : "
                "compare la hauteur angulaire (`observed_max_angle_deg`) et la forme de la ligne de crête/montagne "
                "(`observed_shape`: 'flat', 'rising_left_to_right', 'rising_right_to_left', 'central_peak', 'valley_u', 'ridge_wall') "
                "selon la direction de visée `viewing_azimuth_deg` pour localiser la vallée ou le piémont exact."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Latitude centrale."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Longitude centrale."),
                    "search_radius_km": types.Schema(type=types.Type.NUMBER, description="Rayon d'analyse en km (2 à 20)."),
                    "viewing_azimuth_deg": types.Schema(
                        type=types.Type.NUMBER,
                        description="Direction boussole vers laquelle l'horizon est observé (0..360).",
                    ),
                    "observed_max_angle_deg": types.Schema(
                        type=types.Type.NUMBER,
                        description="Angle vertical estimé du relief au-dessus de l'horizontale en degrés (ex. 0.5 plat, 5 collines, 14 montagne).",
                    ),
                    "observed_shape": types.Schema(
                        type=types.Type.STRING,
                        description="Forme de la silhouette : 'flat', 'rising_left_to_right', 'rising_right_to_left', 'central_peak', 'valley_u', 'ridge_wall'.",
                    ),
                },
                required=["center_lat", "center_lng", "viewing_azimuth_deg", "observed_max_angle_deg"],
            ),
        ),
        types.FunctionDeclaration(
            name="osm_regional_brand_search",
            description=(
                "Énumère TOUTES les succursales d'une enseigne / franchise commerciale (ex. 'TK Laser') à travers "
                "toute une macro-région (jusqu'à 550 km autour du centre de convergence, incluant toutes les villes "
                "moyennes et secondaires comme Ternopil, Ivano-Frankivsk, Rivne, etc.) pour ne jamais être piégé par "
                "le biais SEO des seules capitales."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "brand_name": types.Schema(type=types.Type.STRING, description="Nom exact de l'enseigne (ex. 'TK Laser')."),
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Latitude centrale de la région."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Longitude centrale de la région."),
                    "span_deg": types.Schema(type=types.Type.NUMBER, description="Largeur régionale en degrés (2.0 à 6.0)."),
                },
                required=["brand_name", "center_lat", "center_lng"],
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

    async def _handle_reverse_image(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        visual_query = str(args.get("visual_query") or "").strip()
        raw_bbox = args.get("crop_bbox")
        crop_bbox = (
            [int(x) for x in raw_bbox[:4]]
            if isinstance(raw_bbox, list) and len(raw_bbox) == 4
            else None
        )
        outcome, duration_ms = await reverse_image_search_and_verify(
            visual_query=visual_query,
            ctx=ctx,
            crop_bbox_0_1000=crop_bbox,
            serpapi_api_key=cfg.serpapi_api_key,
            user_agent=cfg.http_user_agent,
        )
        verified_list = outcome.get("verified_matches") or []
        snippets = (
            [
                {
                    "title": f"[VALIDÉ {m['identity_score']}%] {m['title']}",
                    "url": str(m.get("url") or ""),
                    "snippet": str(m.get("justification") or ""),
                }
                for m in verified_list
            ]
            if outcome.get("accepted")
            else [
                {
                    "title": f"[REJETÉ < 95% (max {outcome.get('best_rejected_score', 0)}%)] Sosies écartés",
                    "url": "",
                    "snippet": str(outcome.get("message") or ""),
                }
            ]
        )
        record = WebSearchRecord(
            id=f"rev_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="reverse_image",
            query=f"[Reverse >=95%] {visual_query}",
            result_count=len(verified_list),
            snippets=snippets,
            duration_ms=duration_ms,
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_village_topology(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        purpose = str(args.get("purpose") or "Topologie village/route OSM").strip()
        try:
            ql = build_village_or_road_topology_ql(
                center_lat=float(args["center_lat"]),
                center_lng=float(args["center_lng"]),
                search_radius_m=float(args.get("search_radius_m", 4000)),
                place_type=str(args["place_or_road_tag"]),
                nearby_feature_tags=[str(x) for x in (args.get("nearby_features") or [])],
            )
        except Exception as exc:
            return {"validated": False, "error": str(exc), "extracted_points": []}

        outcome = await execute_overpass_ql(ql, user_agent=cfg.http_user_agent)
        record = OverpassQueryRecord(
            id=f"ovp_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            purpose=f"[Village/Topo] {purpose}",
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

    async def _handle_road_geometry(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        purpose = str(args.get("purpose") or "Matcher géométrique route OSM").strip()
        curve_raw = str(args.get("curve_direction") or "any").strip().lower()
        curve_dir = curve_raw if curve_raw in ("straight", "left", "right", "any") else "any"
        outcome = await search_osm_road_geometry(
            center_lat=float(args["center_lat"]),
            center_lng=float(args["center_lng"]),
            search_radius_m=float(args.get("search_radius_m", 3000)),
            road_azimuth_deg=float(args["road_azimuth_deg"]),
            curve_direction=curve_dir,  # type: ignore[arg-type]
            highway_filter=str(args.get("highway_filter") or "primary|secondary|tertiary|unclassified|residential"),
            require_junction_ahead=bool(args.get("require_junction_ahead", False)),
            user_agent=cfg.http_user_agent,
        )
        record = OverpassQueryRecord(
            id=f"ovp_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            purpose=f"[Géométrie Route] {purpose}",
            query_ql=str(outcome.get("query_ql") or ""),
            endpoint_used=str(outcome.get("endpoint_used") or ""),
            validated=bool(outcome.get("validated", True)),
            elements_found=int(outcome.get("elements_found", 0)),
            extracted_points=list(outcome.get("extracted_points") or []),
            error=outcome.get("error"),
            duration_ms=int(outcome.get("duration_ms", 0)),
        )
        ctx.state.overpass_queries.append(record)
        ctx.emit("overpass_query", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_dem_horizon(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        raw_shape = str(args.get("observed_shape") or "ridge_wall").strip().lower()
        valid_shapes = {
            "flat",
            "rising_left_to_right",
            "rising_right_to_left",
            "central_peak",
            "valley_u",
            "ridge_wall",
        }
        shape = raw_shape if raw_shape in valid_shapes else "ridge_wall"
        outcome = await match_horizon_on_dem(
            center_lat=float(args["center_lat"]),
            center_lng=float(args["center_lng"]),
            search_radius_km=float(args.get("search_radius_km", 10.0)),
            viewing_azimuth_deg=float(args["viewing_azimuth_deg"]),
            observed_max_angle_deg=float(args["observed_max_angle_deg"]),
            observed_shape=shape,  # type: ignore[arg-type]
            user_agent=cfg.http_user_agent,
        )
        best_locs = outcome.get("best_locations") or []
        snippets = [
            {
                "title": f"Score Horizon {loc['dem_horizon_score']}% · ({loc['lat']}, {loc['lng']})",
                "url": "",
                "snippet": (
                    f"Alt. obs {loc['observer_elevation_m']}m | crête max {loc['max_elevation_angle_deg']}° "
                    f"({loc['profile_shape']}) à {loc['ridge_distance_km']} km"
                ),
            }
            for loc in best_locs[:4]
        ]
        record = WebSearchRecord(
            id=f"dem_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="dem_horizon",
            query=(
                f"MNT 3D cap {float(args['viewing_azimuth_deg']):.0f}° · "
                f"crête ~{float(args['observed_max_angle_deg']):.1f}° ({shape})"
            ),
            result_count=len(best_locs),
            snippets=snippets,
            duration_ms=int(outcome.get("duration_ms", 0)),
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_regional_brand(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        brand = str(args.get("brand_name") or "").strip()
        outcome = await search_brand_across_region_osm(
            brand,
            center_lat=float(args["center_lat"]),
            center_lng=float(args["center_lng"]),
            span_deg=float(args.get("span_deg", 5.0)),
            user_agent=cfg.http_user_agent,
        )
        record = OverpassQueryRecord(
            id=f"ovp_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            purpose=f"[Succursales Régionales] {brand}",
            query_ql=str(outcome.get("query_ql") or ""),
            endpoint_used=str(outcome.get("endpoint_used") or ""),
            validated=bool(outcome.get("validated", True)),
            elements_found=int(outcome.get("elements_found", 0)),
            extracted_points=list(outcome.get("extracted_points") or []),
            error=outcome.get("error"),
            duration_ms=int(outcome.get("duration_ms", 0)),
        )
        ctx.state.overpass_queries.append(record)
        ctx.emit("overpass_query", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    return ToolBundle(
        declarations=declarations,
        handlers={
            "web_search": _handle_web_search,
            "wiki_lookup": _handle_wiki_lookup,
            "geocode_place": _handle_geocode_place,
            "run_overpass_ql": _handle_overpass_ql,
            "osm_proximity_search": _handle_osm_proximity,
            "wikidata_spatial_search": _handle_wikidata_spatial,
            "reverse_image_search": _handle_reverse_image,
            "osm_village_topology_search": _handle_village_topology,
            "osm_road_geometry_search": _handle_road_geometry,
            "dem_horizon_search": _handle_dem_horizon,
            "osm_regional_brand_search": _handle_regional_brand,
        },
    )
