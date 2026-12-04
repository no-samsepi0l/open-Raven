"""Factory for the OSINT/OSM ToolBundle (ddgs, Wikipedia/Wikidata, Nominatim/Photon, Overpass QL) for Gemini."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, ToolBundle
from backend.core.config import Settings, get_settings
from backend.providers.mapillary import MapillaryProvider
from backend.schemas.investigation import OverpassQueryRecord, WebSearchRecord
from backend.tools.crossview_osm import match_ground_to_osm_bev
from backend.tools.dem_horizon import match_horizon_on_dem
from backend.tools.flora_biogeography import lookup_flora_biogeography
from backend.tools.geometa_rag import search_geometa_kb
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
from backend.tools.overture_places import search_overture_places
from backend.tools.qlever_osm import search_qlever_osm_spatial
from backend.tools.reverse_image import reverse_image_search_and_verify
from backend.tools.solar_calc import compute_solar_position, parse_exif_datetime
from backend.tools.weather_archive import evaluate_shadow_ratio_band, verify_historical_weather_batch
from backend.tools.web_search import (
    lookup_wikipedia_and_wikidata,
    search_web_ddgs,
    search_wikidata_spatial_around,
)


logger = logging.getLogger(__name__)

MAX_WEB_SEARCHES_PER_CYCLE = 6


def _append_spatial_anchor(
    ctx: AgentContext,
    *,
    lat: Any,
    lng: Any,
    label: str,
    source: str,
) -> None:
    """Safely append a verified spatial anchor `{lat, lng, label, source}` to `ctx.spatial_anchor_points` if present."""
    anchors = getattr(ctx, "spatial_anchor_points", None)
    if not isinstance(anchors, list):
        return
    try:
        lat_f = float(lat)
        lng_f = float(lng)
    except (TypeError, ValueError):
        return
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lng_f <= 180.0):
        return
    anchors.append(
        {
            "lat": round(lat_f, 6),
            "lng": round(lng_f, 6),
            "label": str(label or source)[:180],
            "source": source,
        }
    )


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
                    "observed_skyline_profile": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.NUMBER),
                        description="Optional array of observed ridgeline elevation angles (deg) from left (-30°) to right (+30°).",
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
        types.FunctionDeclaration(
            name="qlever_osm_spatial_search",
            description=(
                "Ultra-fast QLever OSM Planet SPARQL spatial join ($0, 40B+ OSM triples): finds OSM features "
                "matching a primary tag (`key=value`, e.g. 'shop=bakery') and/or name substring, optionally "
                "within `proximity_m` meters of a secondary tag (e.g. 'railway=tram_stop' or 'waterway=river') "
                "across a wide regional radius up to 400 km without Overpass 504 timeouts."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Center latitude."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Center longitude."),
                    "search_radius_km": types.Schema(type=types.Type.NUMBER, description="Search radius in km (1 to 400)."),
                    "primary_tag": types.Schema(
                        type=types.Type.STRING,
                        description="Primary OSM tag filter `key=value` (e.g. 'shop=bakery', 'amenity=pharmacy').",
                    ),
                    "primary_name_contains": types.Schema(
                        type=types.Type.STRING,
                        description="Optional case-insensitive substring matching OSM name or brand.",
                    ),
                    "secondary_tag": types.Schema(
                        type=types.Type.STRING,
                        description="Optional nearby OSM tag filter `key=value` (e.g. 'railway=tram_stop').",
                    ),
                    "proximity_m": types.Schema(
                        type=types.Type.INTEGER,
                        description="Maximum distance in meters between primary and secondary features (default 200).",
                    ),
                },
                required=["center_lat", "center_lng"],
            ),
        ),
        types.FunctionDeclaration(
            name="overture_places_search",
            description=(
                "Queries Overture Maps Foundation (90M+ global commercial POIs via PMTiles HTTP Range, $0) "
                "around a candidate district or street to locate storefronts, restaurants, brands, and businesses "
                "that may be missing from OpenStreetMap."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Center latitude."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Center longitude."),
                    "radius_m": types.Schema(type=types.Type.NUMBER, description="Radius in meters (150 to 12000)."),
                    "name_query": types.Schema(
                        type=types.Type.STRING,
                        description="Optional business/brand name substring to match (e.g. 'Carrefour', 'Boulangerie').",
                    ),
                    "category_query": types.Schema(
                        type=types.Type.STRING,
                        description="Optional POI category substring (e.g. 'bakery', 'pharmacy', 'hotel', 'cafe').",
                    ),
                },
                required=["center_lat", "center_lng"],
            ),
        ),
        types.FunctionDeclaration(
            name="flora_biogeography_search",
            description=(
                "Queries real ecological range polygons from iNaturalist Open Data S3 GeoModel + GBIF country "
                "histograms + Kew POWO ($0) for an observed tree, plant, or fauna species. Flags urban ornamentals "
                "and optionally verifies whether candidate coordinates lie inside the real species distribution polygon."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "species_query": types.Schema(
                        type=types.Type.STRING,
                        description="Scientific or common species name (e.g. 'Pinus pinea', 'Betula pendula', 'Eucalyptus globulus').",
                    ),
                    "candidate_points": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "label": types.Schema(type=types.Type.STRING, description="Candidate name."),
                                "lat": types.Schema(type=types.Type.NUMBER, description="Latitude."),
                                "lng": types.Schema(type=types.Type.NUMBER, description="Longitude."),
                            },
                            required=["lat", "lng"],
                        ),
                        description="Optional list of candidate coordinates to test directly against the real species polygon.",
                    ),
                },
                required=["species_query"],
            ),
        ),
        types.FunctionDeclaration(
            name="historical_weather_verify",
            description=(
                "Batch-verifies historical weather (Open-Meteo Archive, $0) across up to 30 candidate cities in ONE "
                "call for the photo's capture date (`YYYY-MM-DD`) and optional local hour: checks archived cloud cover, "
                "precipitation, snow depth, and temperature against observed sky/ground clues (plus optional ShadowFinder "
                "shadow-length ratio solar elevation check)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "date_iso": types.Schema(type=types.Type.STRING, description="Capture date in YYYY-MM-DD format."),
                    "hour_local": types.Schema(type=types.Type.INTEGER, description="Optional local hour (0..23)."),
                    "observed_condition": types.Schema(
                        type=types.Type.STRING,
                        description="Observed sky/weather: 'clear_sunny', 'partly_cloudy', 'overcast', 'rain_wet', 'snow_ground', or 'unknown'.",
                    ),
                    "observed_shadow_ratio": types.Schema(
                        type=types.Type.NUMBER,
                        description="Optional shadow_length / object_height ratio for Bellingcat ShadowFinder solar elevation check.",
                    ),
                    "candidates": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "label": types.Schema(type=types.Type.STRING, description="City/candidate label."),
                                "lat": types.Schema(type=types.Type.NUMBER, description="Latitude."),
                                "lng": types.Schema(type=types.Type.NUMBER, description="Longitude."),
                            },
                            required=["lat", "lng"],
                        ),
                        description="Candidate locations to check simultaneously.",
                    ),
                },
                required=["date_iso", "candidates"],
            ),
        ),
        types.FunctionDeclaration(
            name="geometa_lookup",
            description=(
                "Instant offline GeoMeta RAG knowledge base ($0, < 2 ms): looks up physical geolocation signatures "
                "(bollards, utility poles, license plates, chevrons, pedestrian signs, road markings, street plaques, "
                "postboxes, scripts/diacritics, phone prefixes) and returns ranked countries + disambiguation checklists."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Visual feature description (e.g. 'white bollard double orange reflector', 'diagonal yellow black pole to ground').",
                    ),
                    "category": types.Schema(
                        type=types.Type.STRING,
                        description="Optional category: 'bollard', 'utility_pole', 'license_plate', 'road_marking', 'road_sign', 'street_furniture', 'language_script', 'architecture', 'business_sign'.",
                    ),
                    "region_hint": types.Schema(
                        type=types.Type.STRING,
                        description="Optional macro-region context (e.g. 'Central Europe', 'East Asia').",
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="crossview_osm_match",
            description=(
                "Zero-Street-View Ground-to-OSM Bird's-Eye View (BEV) structural matcher ($0): calibrates camera "
                "intrinsics/horizon, projects the ground photo into a metric BEV corridor, and scores candidate "
                "road poses and intersections against local OSM road polylines and building footprints."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "center_lat": types.Schema(type=types.Type.NUMBER, description="Search center latitude."),
                    "center_lng": types.Schema(type=types.Type.NUMBER, description="Search center longitude."),
                    "search_radius_m": types.Schema(
                        type=types.Type.NUMBER,
                        description="Search radius in meters (150 to 1500, default 800).",
                    ),
                    "road_azimuth_deg": types.Schema(
                        type=types.Type.NUMBER,
                        description="Optional compass azimuth of the road ahead of the camera (0..360).",
                    ),
                    "road_curve_ahead": types.Schema(
                        type=types.Type.STRING,
                        description="Optional road curve visible ahead: 'straight', 'left', 'right', or 'unknown'.",
                    ),
                },
                required=["center_lat", "center_lng"],
            ),
        ),
        types.FunctionDeclaration(
            name="mapillary_vtp_features_search",
            description=(
                "Queries Mapillary v4 Vector Tiles (street-level coverage, traffic signs, and street furniture: "
                "bollards, utility poles, streetlights, crosswalks) within `radius_m` meters around (lat, lng)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "lat": types.Schema(type=types.Type.NUMBER, description="Center latitude."),
                    "lng": types.Schema(type=types.Type.NUMBER, description="Center longitude."),
                    "radius_m": types.Schema(
                        type=types.Type.NUMBER,
                        description="Search radius in meters (default 350).",
                    ),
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
            return {"query": query, "result_count": 0, "results": [], "error": "Empty query."}

        if norm_key in ctx.executed_web_queries:
            prev_record = next(
                (
                    rec
                    for rec in reversed(ctx.state.web_searches)
                    if rec.source == "duckduckgo" and " ".join(rec.query.lower().split()) == norm_key
                ),
                None,
            ) or next(
                (
                    rec
                    for rec in reversed(ctx.state.web_searches)
                    if " ".join(rec.query.lower().split()) == norm_key
                ),
                None,
            )
            if prev_record is not None:
                cached_results = [
                    dict(item) if isinstance(item, dict) else {"snippet": str(item)}
                    for item in prev_record.snippets
                ]
                return {
                    "query": query,
                    "cached_replay": True,
                    "result_count": len(cached_results),
                    "results": cached_results,
                    "message": (
                        "Replaying cached results from an earlier search — "
                        "do not repeat this query; try another lead or tool (geocode_place / run_overpass_ql)."
                    ),
                }
            return {
                "query": query,
                "cached_replay": True,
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
        for pl in places:
            _append_spatial_anchor(
                ctx,
                lat=pl.get("lat"),
                lng=pl.get("lng"),
                label=str(pl.get("display_name") or query),
                source=f"geocode_{provider_used}",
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
        for item in items:
            if item.get("lat") is not None and item.get("lng") is not None:
                _append_spatial_anchor(
                    ctx,
                    lat=item.get("lat"),
                    lng=item.get("lng"),
                    label=str(item.get("title") or "Wikidata place"),
                    source="wikidata_spatial",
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
        raw_profile = args.get("observed_skyline_profile")
        obs_profile: list[float] | None = None
        if isinstance(raw_profile, list) and len(raw_profile) >= 3:
            try:
                obs_profile = [float(v) for v in raw_profile]
            except (TypeError, ValueError):
                obs_profile = None

        outcome = await match_horizon_on_dem(
            center_lat=float(args["center_lat"]),
            center_lng=float(args["center_lng"]),
            search_radius_km=float(args.get("search_radius_km", 10.0)),
            viewing_azimuth_deg=float(args["viewing_azimuth_deg"]),
            observed_max_angle_deg=float(args.get("observed_max_angle_deg", 12.0)),
            observed_shape=shape,  # type: ignore[arg-type]
            observed_skyline_profile=obs_profile,
            user_agent=cfg.http_user_agent,
        )
        best_locs = outcome.get("best_locations") or []
        for loc in best_locs[:5]:
            _append_spatial_anchor(
                ctx,
                lat=loc.get("lat"),
                lng=loc.get("lng"),
                label=f"DEM Horizon {loc.get('horizon_score', 0)}% ({loc.get('simulated_shape', shape)})",
                source="dem_horizon",
            )
        snippets = [
            {
                "title": f"Horizon Score {loc.get('horizon_score', 0)}% · ({loc.get('lat')}, {loc.get('lng')})",
                "url": "",
                "snippet": (
                    f"Obs. elev. {loc.get('observer_elevation_m', '?')}m | max ridge {loc.get('simulated_max_angle_deg', '?')}° "
                    f"({loc.get('simulated_shape', shape)}) at {loc.get('ridge_distance_km', '?')} km"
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
            except Exception as exc:
                logger.debug("RapidOCR zoom pass skipped: %s", exc)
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

    async def _handle_qlever_osm(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        center_lat = float(args.get("center_lat", 0.0))
        center_lng = float(args.get("center_lng", 0.0))
        radius_km = float(args.get("search_radius_km") or 25.0)
        primary_tag = str(args.get("primary_tag") or "").strip() or None
        primary_name = str(args.get("primary_name_contains") or "").strip() or None
        secondary_tag = str(args.get("secondary_tag") or "").strip() or None
        proximity_m = int(args.get("proximity_m") or 200)

        outcome = await search_qlever_osm_spatial(
            center_lat=center_lat,
            center_lng=center_lng,
            search_radius_km=radius_km,
            primary_tag=primary_tag,
            primary_name_contains=primary_name,
            secondary_tag=secondary_tag,
            proximity_m=proximity_m,
            limit=25,
            user_agent=ctx.http_user_agent,
        )
        pts = list(outcome.get("extracted_points") or [])
        q_desc = " + ".join(p for p in (primary_tag, primary_name, f"near {secondary_tag} ({proximity_m}m)" if secondary_tag else "") if p)
        ovp_pts: list[dict[str, float | str]] = []
        for pt in pts:
            _append_spatial_anchor(
                ctx,
                lat=pt.get("lat"),
                lng=pt.get("lng"),
                label=str(pt.get("label") or "OSM match"),
                source="qlever_osm",
            )
            if pt.get("lat") is not None and pt.get("lng") is not None:
                try:
                    ovp_pts.append(
                        {
                            "lat": round(float(pt["lat"]), 6),
                            "lng": round(float(pt["lng"]), 6),
                            "label": str(pt.get("label") or "OSM match")[:180],
                            "osm_id": str(pt.get("osm_id") or ""),
                            "source": "qlever_osm",
                        }
                    )
                except (TypeError, ValueError):
                    continue
        if ovp_pts:
            ctx.state.overpass_queries.append(
                OverpassQueryRecord(
                    id=f"qlv_ovp_{uuid.uuid4().hex[:8]}",
                    cycle=ctx.state.current_cycle,
                    purpose=f"[QLever OSM ±{radius_km:.0f}km] {q_desc}",
                    query_ql=f"/* QLever SPARQL */ {q_desc}",
                    endpoint_used=str(outcome.get("endpoint_used") or "https://qlever.dev/api/osm-planet"),
                    validated=bool(outcome.get("validated", True)),
                    elements_found=len(ovp_pts),
                    extracted_points=ovp_pts,
                    error=outcome.get("error"),
                    duration_ms=int(outcome.get("duration_ms", 0)),
                )
            )
        record = WebSearchRecord(
            id=f"qlv_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="qlever_osm",
            query=f"[QLever ±{radius_km:.0f}km] {q_desc}",
            result_count=len(pts),
            snippets=[
                {
                    "title": str(pt.get("label") or "OSM match"),
                    "url": "",
                    "snippet": f"({pt['lat']}, {pt['lng']}) · {pt.get('distance_m', 0)} m",
                }
                for pt in pts[:5]
            ],
            duration_ms=int(outcome.get("duration_ms", 0)),
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_overture_places(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        center_lat = float(args.get("center_lat", 0.0))
        center_lng = float(args.get("center_lng", 0.0))
        radius_m = float(args.get("radius_m") or 1500.0)
        name_q = str(args.get("name_query") or "").strip()
        cat_q = str(args.get("category_query") or "").strip()

        outcome = await search_overture_places(
            center_lat=center_lat,
            center_lng=center_lng,
            radius_m=radius_m,
            name_query=name_q,
            category_query=cat_q,
            limit=20,
            user_agent=ctx.http_user_agent,
        )
        places = list(outcome.get("places") or [])
        q_desc = " · ".join(p for p in (name_q, cat_q) if p) or "all POIs"
        ovp_pts: list[dict[str, float | str]] = []
        for pl in places:
            lbl = f"{pl.get('name') or 'POI'} ({pl.get('category') or 'POI'})"
            _append_spatial_anchor(
                ctx,
                lat=pl.get("lat"),
                lng=pl.get("lng"),
                label=lbl,
                source="overture_places",
            )
            if pl.get("lat") is not None and pl.get("lng") is not None:
                try:
                    ovp_pts.append(
                        {
                            "lat": round(float(pl["lat"]), 6),
                            "lng": round(float(pl["lng"]), 6),
                            "label": lbl[:180],
                            "source": "overture_places",
                        }
                    )
                except (TypeError, ValueError):
                    continue
        if ovp_pts:
            ctx.state.overpass_queries.append(
                OverpassQueryRecord(
                    id=f"ovt_ovp_{uuid.uuid4().hex[:8]}",
                    cycle=ctx.state.current_cycle,
                    purpose=f"[Overture Places ±{radius_m:.0f}m] {q_desc}",
                    query_ql=f"/* Overture PMTiles */ {q_desc}",
                    endpoint_used=f"overture:{outcome.get('release') or 'latest'}",
                    validated=True,
                    elements_found=len(ovp_pts),
                    extracted_points=ovp_pts,
                    error=outcome.get("error"),
                    duration_ms=int(outcome.get("duration_ms", 0)),
                )
            )
        record = WebSearchRecord(
            id=f"ovt_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="overture_places",
            query=f"[Overture ±{radius_m:.0f}m] {q_desc}",
            result_count=len(places),
            snippets=[
                {
                    "title": f"{pl['name']} ({pl.get('category') or 'POI'})",
                    "url": "",
                    "snippet": f"({pl['lat']}, {pl['lng']}) · {pl['distance_m']} m · conf {pl.get('confidence', 0.75)}",
                }
                for pl in places[:5]
            ],
            duration_ms=int(outcome.get("duration_ms", 0)),
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_flora_biogeography(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        species_q = str(args.get("species_query") or "").strip()
        raw_pts = args.get("candidate_points")
        cand_pts = raw_pts if isinstance(raw_pts, list) else None

        outcome = await lookup_flora_biogeography(
            species_q,
            candidate_points=cand_pts,
            user_agent=ctx.http_user_agent,
            include_geojson=True,
        )
        raw_inat_gj = outcome.pop("inaturalist_geojson", None)
        raw_gj = outcome.pop("geojson", None)
        geojson_poly = (
            raw_inat_gj
            if isinstance(raw_inat_gj, dict)
            else (raw_gj if isinstance(raw_gj, dict) else None)
        )
        flora_polygons = getattr(ctx, "flora_polygons", None)
        if isinstance(flora_polygons, list) and geojson_poly is not None:
            species_name = str(outcome.get("scientific_name") or outcome.get("species_name") or species_q).strip()
            taxon_id = (
                outcome.get("inat_taxon_id")
                if outcome.get("inat_taxon_id") is not None
                else outcome.get("taxon_id")
            )
            likely_ornamental = bool(
                outcome.get("likely_ornamental_or_introduced")
                or outcome.get("is_common_urban_ornamental")
            )
            flora_polygons.append(
                {
                    "species_name": species_name,
                    "geojson": geojson_poly,
                    "likely_ornamental": likely_ornamental,
                    "taxon_id": taxon_id,
                    "range_zones": list(outcome.get("range_zones") or []),
                }
            )
        top_countries = outcome.get("top_countries") or []
        country_str = ", ".join(f"{c['country_code']} ({c['share_pct']}%)" for c in top_countries[:5])
        record = WebSearchRecord(
            id=f"flr_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="flora_biogeography",
            query=f"[Flora iNaturalist/GBIF] {species_q}",
            result_count=len(outcome.get("range_zones") or []) + len(top_countries),
            snippets=[
                {
                    "title": f"{outcome.get('scientific_name') or species_q}"
                    + (" (GeoModel polygon)" if outcome.get("has_geomodel_polygon") else ""),
                    "url": str(outcome.get("geomodel_url") or ""),
                    "snippet": f"Top GBIF: {country_str or 'N/A'} | {outcome.get('ornamental_note') or ''}"[:240],
                }
            ]
            if outcome.get("found")
            else [],
            duration_ms=int(outcome.get("duration_ms", 0)),
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_historical_weather(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        date_iso = str(args.get("date_iso") or "").strip()
        raw_hour = args.get("hour_local")
        hour_local = int(raw_hour) if raw_hour is not None else None
        obs_cond = str(args.get("observed_condition") or "unknown").strip()
        if obs_cond not in ("clear_sunny", "partly_cloudy", "overcast", "rain_wet", "snow_ground", "unknown"):
            obs_cond = "unknown"
        raw_cands = args.get("candidates")
        cands = raw_cands if isinstance(raw_cands, list) else []

        outcome = await verify_historical_weather_batch(
            candidates=cands,
            date_iso=date_iso,
            hour_local=hour_local,
            observed_condition=obs_cond,  # type: ignore[arg-type]
            user_agent=ctx.http_user_agent,
        )

        # Optional Bellingcat ShadowFinder geometric inversion when shadow ratio is supplied
        raw_shadow_ratio = args.get("observed_shadow_ratio")
        if raw_shadow_ratio is not None:
            try:
                shadow_r = float(raw_shadow_ratio)
                exif_dt = ctx.state.exif.datetime_original if ctx.state.exif else None
                if exif_dt:
                    raw_tags = (ctx.state.exif.raw_tags or {}) if ctx.state.exif else {}
                    offset_str = (
                        raw_tags.get("EXIF OffsetTimeOriginal")
                        or raw_tags.get("EXIF OffsetTime")
                        or raw_tags.get("EXIF OffsetTimeDigitized")
                    )
                    outcome["shadow_ratio_band"] = evaluate_shadow_ratio_band(
                        candidates=cands,
                        datetime_str=exif_dt,
                        observed_shadow_ratio=shadow_r,
                        utc_offset_str=offset_str,
                    )
                elif date_iso:
                    approx_hour = max(0, min(23, int(hour_local))) if hour_local is not None else 12
                    norm_d = str(outcome.get("date") or date_iso).strip()
                    approx_dt = f"{norm_d.replace('-', ':')} {approx_hour:02d}:00:00"
                    outcome["shadow_ratio_band"] = evaluate_shadow_ratio_band(
                        candidates=cands,
                        datetime_str=approx_dt,
                        observed_shadow_ratio=shadow_r,
                        utc_offset_str=None,
                    )
                    outcome["shadow_time_approximate"] = True
            except Exception as exc:
                logger.warning("ShadowFinder solar elevation check failed: %s", exc)

        res_rows = outcome.get("results") or []
        weather_checks = getattr(ctx, "weather_checks", None)
        if isinstance(weather_checks, list):
            cand_rows = outcome.get("candidates") or res_rows
            weather_checks.append(
                {
                    "date_iso": str(outcome.get("date") or date_iso),
                    "hour_local": hour_local,
                    "observed_condition": obs_cond,
                    "candidates": list(cand_rows),
                    "shadow_ratio_band": list(outcome.get("shadow_ratio_band") or []),
                }
            )
        record = WebSearchRecord(
            id=f"wth_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="weather_archive",
            query=f"[Open-Meteo {date_iso} · {obs_cond}] {len(cands)} candidates",
            result_count=len(res_rows),
            snippets=[
                {
                    "title": f"{r['label']}: {r['verdict']} ({r['consistency_score']:.2f})",
                    "url": "",
                    "snippet": str(r.get("explanation") or "")[:200],
                }
                for r in res_rows[:5]
            ],
            duration_ms=int(outcome.get("duration_ms", 0)),
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_geometa_lookup(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        t0 = time.monotonic()
        query = str(args.get("query") or "").strip()
        category = str(args.get("category") or "").strip() or None
        region_hint = str(args.get("region_hint") or "").strip() or None
        outcome = search_geometa_kb(query, category=category, region_hint=region_hint, top_k=5)
        duration_ms = int((time.monotonic() - t0) * 1000)

        matches = outcome.get("matches") or []
        top_c = ", ".join(r["country"] for r in (outcome.get("country_rankings") or [])[:4])
        record = WebSearchRecord(
            id=f"gmt_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="geometa_rag",
            query=f"[GeoMeta RAG{f' · {category}' if category else ''}] {query[:80]}",
            result_count=len(matches),
            snippets=[
                {
                    "title": f"{m['title']} ({', '.join(m['primary_countries'] or m['countries'][:2])})",
                    "url": "",
                    "snippet": str(m.get("disambiguation") or m.get("signature") or "")[:220],
                }
                for m in matches[:4]
            ]
            or ([{"title": f"Countries: {top_c}", "url": "", "snippet": "Offline GeoMeta RAG"}] if top_c else []),
            duration_ms=duration_ms,
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return outcome

    async def _handle_crossview_osm_match(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        t0 = time.monotonic()
        center_lat = float(args["center_lat"])
        center_lng = float(args["center_lng"])
        search_radius_m = float(args.get("search_radius_m") or 800.0)
        raw_az = args.get("road_azimuth_deg")
        road_azimuth_deg = float(raw_az) if raw_az is not None else None
        raw_curve = str(args.get("road_curve_ahead") or "unknown").strip().lower()
        road_curve_ahead = raw_curve if raw_curve in ("straight", "left", "right", "unknown") else "unknown"

        calib, matches = await match_ground_to_osm_bev(
            ctx.gemini_image_bytes,
            center_lat=center_lat,
            center_lng=center_lng,
            search_radius_m=search_radius_m,
            exif=ctx.state.exif,
            road_azimuth_deg=road_azimuth_deg,
            road_curve_ahead=road_curve_ahead,
            user_agent=ctx.http_user_agent,
        )
        duration_ms = int((time.monotonic() - t0) * 1000)

        serialized_matches = [
            {
                "item_id": m.item_id,
                "label": m.label,
                "lat": m.lat,
                "lng": m.lng,
                "heading_deg": m.heading_deg,
                "bev_score": m.bev_score,
                "road_alignment": m.road_alignment,
                "building_alignment": m.building_alignment,
                "intersection_match": m.intersection_match,
                "osm_geometry_score": m.osm_geometry_score,
                "backend": m.backend,
                "distance_from_center_m": m.distance_from_center_m,
            }
            for m in matches
        ]
        for m in matches[:5]:
            _append_spatial_anchor(
                ctx,
                lat=m.lat,
                lng=m.lng,
                label=f"[BEV {m.bev_score}%] {m.label}",
                source="crossview_osm",
            )

        az_txt = f" · az {road_azimuth_deg:.0f}°" if road_azimuth_deg is not None else ""
        record = WebSearchRecord(
            id=f"cvb_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="crossview_osm",
            query=f"[CrossView OSM BEV ±{search_radius_m:.0f}m{az_txt}] ({center_lat:.5f}, {center_lng:.5f})",
            result_count=len(serialized_matches),
            snippets=[
                {
                    "title": f"BEV {m.bev_score}% · {m.label}",
                    "url": "",
                    "snippet": (
                        f"({m.lat}, {m.lng}) heading {m.heading_deg}° | "
                        f"road={m.road_alignment:.2f}, bldg={m.building_alignment:.2f}, "
                        f"junction_match={m.intersection_match}"
                    ),
                }
                for m in matches[:5]
            ],
            duration_ms=duration_ms,
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return {
            "available": True,
            "camera_calibration": calib.to_dict(),
            "result_count": len(serialized_matches),
            "matches": serialized_matches,
            "duration_ms": duration_ms,
        }

    async def _handle_mapillary_vtp_features(args: dict[str, Any], ctx: AgentContext) -> dict[str, Any]:
        t0 = time.monotonic()
        lat = float(args["lat"])
        lng = float(args["lng"])
        radius_m = float(args.get("radius_m") or 350.0)

        provider = MapillaryProvider(
            access_token=cfg.mapillary_access_token,
            user_agent=cfg.http_user_agent,
        )
        outcome = await provider.fetch_vtp_coverage_and_objects(lat, lng, radius_m=radius_m)
        duration_ms = int((time.monotonic() - t0) * 1000)

        nearest = list(outcome.get("nearest_features") or [])
        for feat in nearest[:5]:
            _append_spatial_anchor(
                ctx,
                lat=feat.get("lat"),
                lng=feat.get("lng"),
                label=f"[Mapillary {feat.get('category') or 'feature'}] {feat.get('value') or ''}",
                source="mapillary_vtp",
            )

        signs_dict = outcome.get("traffic_signs") or {}
        furniture_dict = outcome.get("street_furniture") or {}
        snippets: list[dict[str, str]] = []
        if not outcome.get("configured"):
            snippets.append(
                {
                    "title": "Mapillary VTP not configured",
                    "url": "",
                    "snippet": "MAPILLARY_ACCESS_TOKEN is not set; skipped vector tile feature lookup.",
                }
            )
        else:
            if signs_dict:
                top_signs = ", ".join(f"{k}×{v}" for k, v in list(signs_dict.items())[:5])
                snippets.append({"title": "Traffic signs", "url": "", "snippet": top_signs[:240]})
            if furniture_dict:
                top_furn = ", ".join(f"{k}×{v}" for k, v in list(furniture_dict.items())[:5])
                snippets.append({"title": "Street furniture", "url": "", "snippet": top_furn[:240]})
            if not snippets:
                snippets.append(
                    {
                        "title": f"Coverage points: {outcome.get('coverage_count', 0)}",
                        "url": "",
                        "snippet": f"Mapillary VTP around ({lat:.5f}, {lng:.5f}) ±{radius_m:.0f}m",
                    }
                )

        result_count = len(nearest) + int(outcome.get("coverage_count") or 0)
        record = WebSearchRecord(
            id=f"vtp_{uuid.uuid4().hex[:8]}",
            cycle=ctx.state.current_cycle,
            source="mapillary_vtp",
            query=f"[Mapillary VTP ±{radius_m:.0f}m] ({lat:.5f}, {lng:.5f})",
            result_count=result_count,
            snippets=snippets,
            duration_ms=duration_ms,
        )
        ctx.state.web_searches.append(record)
        ctx.emit("web_search", record.model_dump(mode="json"), agent="GeoHypothesizerAgent")
        return {**outcome, "duration_ms": duration_ms}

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
            "qlever_osm_spatial_search": _handle_qlever_osm,
            "overture_places_search": _handle_overture_places,
            "flora_biogeography_search": _handle_flora_biogeography,
            "historical_weather_verify": _handle_historical_weather,
            "geometa_lookup": _handle_geometa_lookup,
            "crossview_osm_match": _handle_crossview_osm_match,
            "mapillary_vtp_features_search": _handle_mapillary_vtp_features,
        },
    )
