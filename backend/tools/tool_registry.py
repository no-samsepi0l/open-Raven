"""Factory for the OSINT/OSM ToolBundle (ddgs, Wikipedia/Wikidata, Nominatim/Photon, Overpass QL) for Gemini."""

from __future__ import annotations

import time
import uuid
from typing import Any

from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, ToolBundle
from backend.core.config import Settings, get_settings
from backend.schemas.investigation import OverpassQueryRecord, WebSearchRecord
from backend.tools.dem_horizon import match_horizon_on_dem
from backend.tools.image_utils import crop_bbox_for_zoom
from backend.tools.local_ocr import extract_ocr_from_image_async, is_local_ocr_available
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


class _RawZoomInspectionOutput(BaseModel):
    exact_ocr_texts: list[str] = Field(default_factory=list)
    visual_details: str = ""
    symbols_or_markings: list[str] = Field(default_factory=list)
    geographic_hints: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


def build_default_tool_bundle(settings: Settings | None = None) -> ToolBundle:
    """Builds Gemini tool declarations and real async handlers ($0 free tier)."""
    cfg = settings or get_settings()

    declarations = [
        types.FunctionDeclaration(
            name="web_search",
            description=(
                "Performs a free web search via DuckDuckGo (ddgs) to identify a storefront, "
                "business, OCR text, street number, phone number, or urban landmark and locate "
                "the exact address (district, street, house number)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Targeted search query (e.g. '\"GYD sport\" Roma 45' or '\"PALLOTTO\" Roma').",
                    ),
                    "region": types.Schema(
                        type=types.Type.STRING,
                        description="Optional region code (e.g. 'it-it', 'fr-fr', 'wt-wt'). Default: 'wt-wt'.",
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="wiki_lookup",
            description=(
                "Queries Wikipedia and Wikidata for free to identify a landmark, square, "
                "train station, church, or known district and retrieve its official GPS coordinates."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="Name of the place, landmark, or entity."),
                    "lang": types.Schema(
                        type=types.Type.STRING,
                        description="ISO 639-1 language code (e.g. 'en', 'fr', 'it', 'de'). Default: 'en'.",
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="geocode_place",
            description=(
                "Geocodes an address, street, intersection, business, or neighborhood via OpenStreetMap "
                "(Nominatim with Photon fallback) to retrieve exact coordinates (lat, lng) and structured "
                "address details (district, street, house number)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Full address or specific place (e.g. 'Via ..., 45, Roma, Italia').",
                    ),
                    "country_code": types.Schema(
                        type=types.Type.STRING,
                        description="Optional ISO2 country code (e.g. 'it', 'fr', 'de').",
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="run_overpass_ql",
            description=(
                "Executes an Overpass QL query on OpenStreetMap when multiple spatial constraints "
                "coexist (e.g. sports shop + house number 45, or pharmacy + tram stop within a 100 m radius). "
                "REQUIRED: must include `[out:json][timeout:15];`, a small `bbox` (<=0.5°) or `(around:R,lat,lng)` "
                "with R<=5000, and end strictly with `out center 25;`."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "purpose": types.Schema(
                        type=types.Type.STRING,
                        description="Short description of the goal of this spatial query.",
                    ),
                    "query_ql": types.Schema(
                        type=types.Type.STRING,
                        description="Complete Overpass QL query conforming to [out:json][timeout:15]; ... out center 25;",
                    ),
                },
                required=["purpose", "query_ql"],
            ),
        ),
        types.FunctionDeclaration(
            name="osm_proximity_search",
            description=(
                "Combinatorial tool inspired by Bellingcat OSM Search: finds exact locations in OpenStreetMap "
                "where a primary criterion (e.g. 'addr:housenumber=45' or 'shop=sports') coexists in close proximity "
                "(e.g. <= 90 m) to one or more other features (e.g. ['amenity=cafe', 'highway=residential']). "
                "Zero Overpass syntax errors."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "purpose": types.Schema(type=types.Type.STRING, description="Goal of this OSM spatial intersection."),
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Search center latitude."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Search center longitude."),
                    "search_radius_m": types.Schema(
                        type=types.Type.NUMBER,
                        description="Overall search radius around center in meters (100 to 5000).",
                    ),
                    "primary_tag": types.Schema(
                        type=types.Type.STRING,
                        description="Primary OSM tag (e.g. 'addr:housenumber=45', 'shop=sports', 'name~GYD').",
                    ),
                    "nearby_tags": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Up to 3 nearby OSM tags required in proximity (e.g. ['shop', 'highway=residential']).",
                    ),
                    "proximity_m": types.Schema(
                        type=types.Type.NUMBER,
                        description="Maximum distance in meters between features (default 90).",
                    ),
                },
                required=["purpose", "center_lat", "center_lng", "search_radius_m", "primary_tag"],
            ),
        ),
        types.FunctionDeclaration(
            name="wikidata_spatial_search",
            description=(
                "Queries the Wikidata SPARQL geospatial graph (wikibase:around) to list monuments, squares, "
                "train stations, metro stops, churches, and notable buildings within a given radius around (lat, lng)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "lat": types.Schema(type=types.Type.NUMBER, description="Latitude."),
                    "lng": types.Schema(type=types.Type.NUMBER, description="Longitude."),
                    "radius_km": types.Schema(type=types.Type.NUMBER, description="Radius in km (0.2 to 10.0)."),
                },
                required=["lat", "lng"],
            ),
        ),
        types.FunctionDeclaration(
            name="reverse_image_search",
            description=(
                "Critical reverse image search (Google Images/Lens if a SerpApi key is set + Wikimedia Commons + DuckDuckGo Images) "
                "with strict multimodal visual verification: ONLY ACCEPTS A RESULT IF THE EXACT PHYSICAL IDENTITY OF THE BUILDING "
                "OR PLACE IS >= 95%. Below 95%, the tool automatically rejects lookalikes."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "visual_query": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Precise visual/OCR description of the distinctive building, church, castle, monument, storefront, or terrain feature "
                            "to search by image match."
                        ),
                    ),
                    "crop_bbox": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.INTEGER),
                        description="Optional: bounding box [ymin, xmin, ymax, xmax] on [0, 1000] isolating the target building/landmark.",
                    ),
                },
                required=["visual_query"],
            ),
        ),
        types.FunctionDeclaration(
            name="osm_village_topology_search",
            description=(
                "Finds exact villages, towns, or small municipalities inside the clue convergence zone "
                "by intersecting locality type ('village', 'town', 'hamlet', or road 'ref~D 12') with visible "
                "surrounding topological features (e.g. ['amenity=place_of_worship', 'waterway', 'railway', 'junction=roundabout']). "
                "Ideal for never picking the wrong village on Street View / Geotastic."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "purpose": types.Schema(type=types.Type.STRING, description="Goal of the village/topology search."),
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Convergence center latitude."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Convergence center longitude."),
                    "search_radius_m": types.Schema(type=types.Type.NUMBER, description="Radius in meters (500 to 5000)."),
                    "place_or_road_tag": types.Schema(
                        type=types.Type.STRING,
                        description="E.g. 'village', 'hamlet', 'town', or road tag 'ref~SP 14'.",
                    ),
                    "nearby_features": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Required nearby features (e.g. ['amenity=place_of_worship', 'waterway=river']).",
                    ),
                },
                required=["purpose", "center_lat", "center_lng", "place_or_road_tag"],
            ),
        ),
        types.FunctionDeclaration(
            name="osm_road_geometry_search",
            description=(
                "Vector geometric matcher on OpenStreetMap road polylines: finds exact stretches "
                "whose compass heading (`road_azimuth_deg` in degrees 0..360), curve direction ahead "
                "(`curve_direction`: 'straight', 'left', 'right', 'any'), and optional junction ahead "
                "reproduce the road geometry visible in the photo."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "purpose": types.Schema(type=types.Type.STRING, description="Goal of the geometric road search."),
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Center latitude."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Center longitude."),
                    "search_radius_m": types.Schema(type=types.Type.NUMBER, description="Radius in meters (300 to 5000)."),
                    "road_azimuth_deg": types.Schema(
                        type=types.Type.NUMBER,
                        description="Compass azimuth of the road ahead of the camera (0=North, 90=East, 180=South, 270=West).",
                    ),
                    "curve_direction": types.Schema(
                        type=types.Type.STRING,
                        description="Direction of the curve visible ahead: 'straight', 'left', 'right', or 'any'.",
                    ),
                    "highway_filter": types.Schema(
                        type=types.Type.STRING,
                        description="Pipe-separated OSM highway classes (e.g. 'secondary|tertiary|unclassified').",
                    ),
                    "require_junction_ahead": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="True if an intersection or roundabout is visible ahead of the camera.",
                    ),
                },
                required=["purpose", "center_lat", "center_lng", "road_azimuth_deg"],
            ),
        ),
        types.FunctionDeclaration(
            name="dem_horizon_search",
            description=(
                "3D horizon triangulation via raycasting on a Digital Elevation Model (free AWS Terrarium tiles): "
                "compares the angular elevation (`observed_max_angle_deg`) and silhouette shape of the ridge/mountain line "
                "(`observed_shape`: 'flat', 'rising_left_to_right', 'rising_right_to_left', 'central_peak', 'valley_u', 'ridge_wall') "
                "along `viewing_azimuth_deg` to pinpoint the exact valley or foothill."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Center latitude."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Center longitude."),
                    "search_radius_km": types.Schema(type=types.Type.NUMBER, description="Analysis radius in km (2 to 20)."),
                    "viewing_azimuth_deg": types.Schema(
                        type=types.Type.NUMBER,
                        description="Compass direction toward which the horizon is viewed (0..360).",
                    ),
                    "observed_max_angle_deg": types.Schema(
                        type=types.Type.NUMBER,
                        description="Estimated vertical angle of the terrain above horizontal in degrees (e.g. 0.5 flat, 5 hills, 14 mountains).",
                    ),
                    "observed_shape": types.Schema(
                        type=types.Type.STRING,
                        description="Silhouette shape: 'flat', 'rising_left_to_right', 'rising_right_to_left', 'central_peak', 'valley_u', 'ridge_wall'.",
                    ),
                },
                required=["center_lat", "center_lng", "viewing_azimuth_deg", "observed_max_angle_deg"],
            ),
        ),
        types.FunctionDeclaration(
            name="osm_regional_brand_search",
            description=(
                "Enumerates ALL branches of a retail chain / franchise (e.g. 'TK Laser') across "
                "an entire macro-region (up to 550 km around the convergence center, covering all mid-sized "
                "and secondary cities such as Ternopil, Ivano-Frankivsk, Rivne, etc.) so you are never trapped by "
                "capital-city SEO bias."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "brand_name": types.Schema(type=types.Type.STRING, description="Exact brand/chain name (e.g. 'TK Laser')."),
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Region center latitude."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Region center longitude."),
                    "span_deg": types.Schema(type=types.Type.NUMBER, description="Regional span in degrees (2.0 to 6.0)."),
                },
                required=["brand_name", "center_lat", "center_lng"],
            ),
        ),
        types.FunctionDeclaration(
            name="zoom_inspect_image",
            description=(
                "High-resolution active zoom (DeepEyes / GeoVista method): crops a specific "
                "`bbox` ([ymin, xmin, ymax, xmax] on [0..1000]) from the ORIGINAL full-resolution photo, "
                "upscales it (with optional horizontal mirror for shop-window reflections and contrast boost), "
                "and reads license plates, signs, street numbers, bollards, utility poles, or blurry storefronts in detail."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "bbox": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.INTEGER),
                        description="Normalized [ymin, xmin, ymax, xmax] box on [0..1000].",
                    ),
                    "focus_question": types.Schema(
                        type=types.Type.STRING,
                        description="What to read or verify in this zoom crop (e.g. 'Read the phone prefix and name on the plaque').",
                    ),
                    "flip_horizontal": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="True to un-mirror text reflected in a shop window or rearview mirror.",
                    ),
                    "enhance_contrast": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="True to enhance contrast and sharpness on distant or dark text.",
                    ),
                },
                required=["bbox", "focus_question"],
            ),
        ),
    ]

    async def _handle_web_search(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        region = str(args.get("region") or "wt-wt").strip()
        norm_key = " ".join(query.lower().split())
        if not norm_key:
            return {"query": query, "result_count": 0, "results": [], "error": "Empty query."}

        if norm_key in ctx.executed_web_queries:
            return {
                "query": query,
                "skipped": True,
                "result_count": 0,
                "results": [],
                "message": "Query already executed earlier — try another lead or tool (geocode_place / run_overpass_ql).",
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
                    f"Budget of {MAX_WEB_SEARCHES_PER_CYCLE} web searches reached for cycle {cycle}. "
                    "Switch immediately to geocode_place, run_overpass_ql (filter addr:housenumber in the district), or synthesis."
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
        purpose = str(args.get("purpose") or "OSM spatial query").strip()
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
        purpose = str(args.get("purpose") or "Bellingcat OSM intersection").strip()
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
            raw_tags = ctx.state.exif.raw_tags or {}
            offset_str = (
                raw_tags.get("EXIF OffsetTimeOriginal")
                or raw_tags.get("EXIF OffsetTime")
                or raw_tags.get("EXIF OffsetTimeDigitized")
            )
            dt = parse_exif_datetime(ctx.state.exif.datetime_original, offset_str=offset_str)
            if dt:
                az, el = compute_solar_position(lat, lng, dt, assume_local_solar_tz=True)
                solar_info = {
                    "sun_azimuth_deg": az,
                    "sun_elevation_deg": el,
                    "timezone_source": "exif_offset" if dt.tzinfo is not None else "estimated_local_longitude",
                }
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
                    "title": f"[VERIFIED {m['identity_score']}%] {m['title']}",
                    "url": str(m.get("url") or ""),
                    "snippet": str(m.get("justification") or ""),
                }
                for m in verified_list
            ]
            if outcome.get("accepted")
            else [
                {
                    "title": f"[REJECTED < 95% (max {outcome.get('best_rejected_score', 0)}%)] Lookalikes discarded",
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
        purpose = str(args.get("purpose") or "OSM village/road topology").strip()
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
        purpose = str(args.get("purpose") or "OSM road geometry matcher").strip()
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
            purpose=f"[Road Geometry] {purpose}",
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
                "title": f"Horizon Score {loc['dem_horizon_score']}% · ({loc['lat']}, {loc['lng']})",
                "url": "",
                "snippet": (
                    f"Obs. elev. {loc['observer_elevation_m']}m | max ridge {loc['max_elevation_angle_deg']}° "
                    f"({loc['profile_shape']}) at {loc['ridge_distance_km']} km"
                ),
            }
            for loc in best_locs[:4]
        ]
        record = WebSearchRecord(
            id=f"dem_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="dem_horizon",
            query=(
                f"3D DEM heading {float(args['viewing_azimuth_deg']):.0f}° · "
                f"ridge ~{float(args['observed_max_angle_deg']):.1f}° ({shape})"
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
            purpose=f"[Regional Branches] {brand}",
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

    async def _handle_zoom_inspect(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        t0 = time.monotonic()
        raw_bbox = args.get("bbox")
        if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
            return {"zoomed": False, "error": "Invalid bbox: provide [ymin, xmin, ymax, xmax] on [0..1000]."}
        try:
            bbox_tuple = (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3]))
        except Exception:
            return {"zoomed": False, "error": "Non-integer bbox coordinates."}

        focus_q = str(args.get("focus_question") or "Read all visible OCR text, plates, signs, or micro-clues.").strip()
        flip_h = bool(args.get("flip_horizontal", False))
        enhance = bool(args.get("enhance_contrast", True))
        src_bytes = ctx.full_res_image_bytes or ctx.gemini_image_bytes
        crop_bytes = crop_bbox_for_zoom(
            src_bytes,
            bbox_tuple,
            flip_horizontal=flip_h,
            enhance_contrast=enhance,
            max_size=960,
        )
        if not crop_bytes:
            return {"zoomed": False, "error": "Unable to crop this region."}

        # Local optical OCR via RapidOCR (~120 ms CPU) directly on the HD crop before VLM call
        local_ocr_hits: list[dict[str, Any]] = []
        if is_local_ocr_available():
            try:
                local_ocr_hits = await extract_ocr_from_image_async(
                    crop_bytes,
                    try_mirror=False,
                    min_score=0.55,
                    max_side=960,
                )
            except Exception:
                local_ocr_hits = []
        local_ocr_texts = [str(h["text"]).strip() for h in local_ocr_hits if str(h.get("text") or "").strip()]
        ocr_context_line = (
            f"Local optical OCR (RapidOCR PP-OCRv6) detected on this zoom: {', '.join(repr(t) for t in local_ocr_texts[:8])} "
            "(confirm or correct visually).\n"
            if local_ocr_texts
            else ""
        )

        prompt = (
            "HIGH-RESOLUTION ZOOM INSPECTION (native crop from original photo):\n"
            f"Investigator question: {focus_q}\n"
            f"Horizontal mirror already applied: {'YES' if flip_h else 'NO'}.\n"
            f"{ocr_context_line}"
            "STRICTLY transcribe every genuinely readable character/digit/symbol without inventing anything "
            "(use '?' for an unreadable character), describe physical details (bollard shape, pole holes, "
            "plate colors, logo, arrows, sign typeface), and list compatible countries/regions."
        )
        try:
            parsed, used_model = await ctx.gateway.generate_structured(
                contents=[types.Part.from_bytes(data=crop_bytes, mime_type="image/jpeg"), prompt],
                response_schema=_RawZoomInspectionOutput,
                config=ctx.state.config,
                role="fast",
                system_instruction=(
                    "You are an ultra-precise OSINT optical reader and micro-detail inspector. "
                    "Never guess blurry text: faithfully transcribe only what is visibly present."
                ),
                thinking_level="low",
                max_output_tokens=4096,
                api_keys=ctx.api_keys,
                paid_api_key=ctx.paid_api_key,
                openrouter_api_keys=ctx.openrouter_api_keys,
                timeout_override_s=ctx.call_timeout_seconds(floor_s=8.0, ceiling_s=18.0, reserve_s=6.0),
                deadline_monotonic=ctx.sub_deadline(18.0, reserve_s=6.0, libre_max_s=24.0),
                on_model_switch=None,
            )
        except Exception as exc:
            if local_ocr_texts:
                # Graceful fallback: if the VLM fails but RapidOCR read crisp text, return local readings
                if ctx.state.forensic_report is not None:
                    for t in local_ocr_texts:
                        if t not in ctx.state.forensic_report.ocr_strings:
                            ctx.state.forensic_report.ocr_strings.append(t)
                return {
                    "zoomed": True,
                    "bbox": list(bbox_tuple),
                    "flip_horizontal": flip_h,
                    "model_used": "rapidocr_local_fallback",
                    "exact_ocr_texts": local_ocr_texts,
                    "local_rapidocr_texts": local_ocr_texts,
                    "visual_details": f"Local RapidOCR reading only (VLM fallback: {exc}).",
                    "symbols_or_markings": [],
                    "geographic_hints": [],
                    "confidence": 0.65,
                }
            return {"zoomed": False, "error": f"Zoom inspection failed: {exc}"}

        clean_ocr = [t.strip() for t in parsed.exact_ocr_texts if t and t.strip()]
        for h_item in local_ocr_hits:
            t_loc = str(h_item.get("text") or "").strip()
            if t_loc and float(h_item.get("score") or 0.0) >= 0.75 and t_loc not in clean_ocr:
                clean_ocr.append(t_loc)
        if ctx.state.forensic_report is not None:
            for t in clean_ocr:
                if t not in ctx.state.forensic_report.ocr_strings:
                    ctx.state.forensic_report.ocr_strings.append(t)

        duration_ms = int((time.monotonic() - t0) * 1000)
        summary_snip = parsed.visual_details.strip() or ", ".join(clean_ocr[:4])
        record = WebSearchRecord(
            id=f"zm_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="zoom_inspect",
            query=f"[HD Zoom {list(bbox_tuple)}{' · Mirror' if flip_h else ''}] {focus_q[:90]}",
            result_count=len(clean_ocr) + len(parsed.symbols_or_markings),
            snippets=[
                {
                    "title": f"OCR: {', '.join(clean_ocr[:4])}" if clean_ocr else "HD Visual Details",
                    "url": "",
                    "snippet": summary_snip[:240],
                }
            ],
            duration_ms=duration_ms,
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")

        return {
            "zoomed": True,
            "bbox": list(bbox_tuple),
            "flip_horizontal": flip_h,
            "model_used": used_model,
            "exact_ocr_texts": clean_ocr,
            "local_rapidocr_texts": local_ocr_texts,
            "visual_details": parsed.visual_details.strip(),
            "symbols_or_markings": [s.strip() for s in parsed.symbols_or_markings if s and s.strip()],
            "geographic_hints": [g.strip() for g in parsed.geographic_hints if g and g.strip()],
            "confidence": round(float(parsed.confidence), 2),
        }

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
            "zoom_inspect_image": _handle_zoom_inspect,
        },
    )
