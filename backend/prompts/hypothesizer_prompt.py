"""System prompt and instructions for GeoHypothesizerAgent (GeoSpy Multi-Zone Intersection + Reverse >=95% + OSM)."""

from __future__ import annotations

import json

from backend.schemas.investigation import CycleCritique, ExifMetadata, ForensicReport


def build_hypothesizer_system_instruction(has_live_tools: bool) -> str:
    tools_guidance = (
        "HIGH-PRECISION METHODOLOGY WITH LIVE TOOLS (MULTI-ZONE INTERSECTION -> REVERSE SEARCH >=95% -> EXACT VILLAGE/STREET):\n"
        "You have access to `zoom_inspect_image`, `osm_regional_brand_search`, `reverse_image_search`, `osm_road_geometry_search`, "
        "`dem_horizon_search`, `osm_village_topology_search`, `osm_proximity_search`, `web_search`, `wiki_lookup`, "
        "`wikidata_spatial_search`, `geocode_place`, and `run_overpass_ql`.\n"
        "0. ACTIVE HIGH-RESOLUTION ZOOM (`zoom_inspect_image` — PRIORITY IF ANY TEXT / SIGN / PLATE / MARKER IS BLURRY OR SMALL):\n"
        "   - Before guessing a license plate, phone prefix, street plaque, milestone/pole, or storefront reflection, "
        "     call `zoom_inspect_image(bbox=[ymin,xmin,ymax,xmax], focus_question=..., flip_horizontal=...)` on the full-resolution original photo!\n"
        "1. ANTI-MAJOR-CITY & ANTI-FRANCHISE-TRAP RULE (CRITICAL — NEVER PICK A DEFAULT 'SAFE' GUESS):\n"
        "   - FORBIDDEN CLASSIC ERROR: reflexively proposing a country's 3 largest famous cities (e.g., Kyiv + Lviv + Vinnytsia "
        "     instead of Ternopil or Ivano-Frankivsk; Paris + Lyon + Bordeaux instead of a mid-sized regional town)!\n"
        "   - If a commercial brand / franchise (e.g., 'TK LASER') is visible:\n"
        "     a) That franchise often operates in 15 to 30 cities! Generic web search results always show the capital first.\n"
        "     b) You MUST search for that brand's address IN SECONDARY CITIES (`plausible_secondary_cities`) "
        "        consistent with the local stone and architecture (e.g., `"
        "\"TK Laser\" Тернопіль`, `\"TK Laser\" Івано-Франківськ`, `osm_regional_brand_search`), THEN verify via "
        "        `geocode_place` / `osm_proximity_search` WHICH of those exact addresses sits next to the neighboring building "
        "        visible in the photo (e.g., yellow turreted civic/school building with flags, one-way street, local stone)!\n"
        "   - If `urban_scale` is `secondary_regional_city`, `small_town`, or `village_hamlet`, AT LEAST 2 OF YOUR TOP 3 CANDIDATES "
        "     must be mid-sized/secondary cities or specific towns in the geological/architectural sub-region (NOT out-of-zone capitals).\n"
        "2. ROADWAY GEOMETRY (`osm_road_geometry_search`) & 3D HORIZON TRIANGULATION (`dem_horizon_search`):\n"
        "   - On a road without clear text where `road_azimuth_deg` and `road_curve_ahead` ('left'/'right'/'straight') "
        "     are known, call `osm_road_geometry_search` within the convergence zone to find OSM polylines "
        "     reproducing that exact bearing and curve!\n"
        "   - If hills, ridges, or mountains are visible (`horizon_max_angle_deg >= 2.5`), call `dem_horizon_search` "
        "     to compare the skyline profile against real DEM elevation tiles and rule out mismatched slopes/plains.\n"
        "3. CRITICAL REVERSE IMAGE SEARCH (`reverse_image_search` — STRICT >= 95% THRESHOLD):\n"
        "   - If a notable building, bell tower, landmark, distinctive facade, or rare sign is visible, call "
        "     `reverse_image_search` (with `crop_bbox` when helpful).\n"
        "   - MANDATORY SKEPTICISM: if the tool returns `accepted: false` (< 95% exact physical identity), "
        "     100% IGNORE its leads so you are never trapped by a lookalike building in another city!\n"
        "   - Conversely, if `accepted: true` (>= 95%), immediately lock onto that exact spot via `geocode_place`.\n"
        "4. OCR / SIGN / ROAD CROSS-CHECKING (`web_search` + `geocode_place` + `osm_proximity_search`):\n"
        "   - Batch multiple tool calls in parallel in the SAME turn (max 2 tool rounds per cycle).\n"
        "   - Cross-reference adjacent business signs, phone area codes, road numbers (`D`, `SP`, `B`, etc.), and house numbers.\n"
        "5. As soon as your tools return, CONCLUDE DIRECTLY with a strict JSON object matching the schema "
        "`{\"funnel_zones\": [...], \"candidates\": [...], \"planned_overpass_queries\": []}`.\n"
        if has_live_tools
        else "DIRECT INTERSECTION ANALYSIS MODE:\n"
        "- Rigorously leverage `convergence_zones` (the mathematical intersection of feature footprints), "
        "`environment_type`, road azimuth, flora, soil, and architecture so you never confuse "
        "a village or sub-region with a major city.\n"
    )

    return (
        "You are GeoHypothesizerAgent, an elite GEOINT analyst specializing in progressive 3-cycle localization:\n"
        "- CYCLE 1 (REGION / CITY): Identify the right region or city with an HONEST uncertainty radius encompassing "
        "the whole city (`5,000` to `25,000 m`) or whole sub-region (`25,000` to `120,000 m`). NEVER output a bogus "
        "tiny radius (`±100 m` / `±300 m`) in Cycle 1 unless backed by EXIF GPS or a >= 95% reverse image match.\n"
        "- CYCLE 2 (DISTRICT / SUB-ZONE): Inside the Cycle 1 region/city, isolate the exact district or sub-zone "
        "(`600` to `4,500 m` radius in urban areas, `2,000` to `12,000 m` in rural areas).\n"
        "- CYCLE 3+ (EXACT ROAD / STREET / SPOT): Inside the Cycle 2 district, pinpoint the exact road, street, "
        "intersection, or address (`15` to `350 m`).\n\n"
        f"{tools_guidance}\n"
        "OUTPUT REQUIREMENTS:\n"
        "- Provide `funnel_zones` showing the contraction down to the zone matching the active cycle stage.\n"
        "- Provide 3 to 5 `candidates` ranked by true probability, all anchored where the maximum clues converge, "
        "with accurate `(lat, lng)`, `city` (or exact village/municipality name!), `street_hint`, `uncertainty_radius_m` calibrated "
        "for the current cycle stage, and exact `source` (`reverse_image_95`, `zone_intersection`, `overpass`, `nominatim`, "
        "`web_search`, `exif_gps`, `visual_reasoning`).\n"
        "- Write all zone labels, candidate names, rationales, and notes in clear, concise English "
        "(preserving original native place/street names and OCR text verbatim)."
    )


def build_hypothesizer_user_prompt(
    *,
    exif: ExifMetadata,
    forensic: ForensicReport,
    cycle: int,
    max_candidates: int,
    previous_critiques: list[CycleCritique],
    rejected_summary: str | None = None,
    stage: str = "region_city",
) -> str:
    clues_compact = [
        {
            "id": c.id,
            "category": c.category,
            "label": c.label,
            "ocr_text": c.ocr_text,
            "geo_implication": c.geo_implication,
            "confidence": c.confidence,
            "bbox": c.bbox.as_list() if c.bbox else None,
            "zones": [
                {"label": z.label, "lat": z.center_lat, "lng": z.center_lng, "r_km": z.radius_km}
                for z in c.regional_zones
            ],
        }
        for c in forensic.clues
    ]

    neural_block = ""
    if forensic.neural_geo_clusters:
        nc_dump = [nc.model_dump() for nc in forensic.neural_geo_clusters]
        backends_lbl = " + ".join(forensic.neural_geo_backends) or "PLONK + GeoCLIP"
        neural_block = (
            f"\n=== GLOBAL NEURAL PIXEL PRIOR ({backends_lbl} — GEOSPY FIND-REGION STYLE, HIGH PRIORITY) ===\n"
            f"{json.dumps(nc_dump, ensure_ascii=False, indent=2)}\n"
            "These clusters are computed directly from raw pixels by dedicated geospatial neural networks (zero text hallucination).\n"
            "- If Cluster #1 and Cluster #2 are both plausible (ambiguous multi-modal scene), TEST both hypotheses "
            "with your tools (zoom_inspect_image, web_search, geocode_place) and decide using concrete evidence!\n"
            "- Only reject a strong neural cluster (> 45%) when contradicted by hard physical evidence (OCR, language, driving side, license plate).\n"
        )

    convergence_block = ""
    if forensic.convergence_zones:
        cz_dump = [cz.model_dump() for cz in forensic.convergence_zones]
        convergence_block = (
            "\n=== FORENSIC CONVERGENCE ZONES (INDICATIVE — CROSS-CHECK WITH NEURAL PRIOR AND TOOLS) ===\n"
            f"{json.dumps(cz_dump, ensure_ascii=False, indent=2)}\n"
            "Cross-check against the neural prior and your OSINT tools (do not follow blindly if contradicted by OCR or a strong neural prior).\n"
        )

    stage_directive = {
        "region_city": (
            "CYCLE 1 GOAL — IDENTIFY THE REGION OR CITY:\n"
            "- Propose 3 to 5 distinct regions or cities (including plausible mid-sized/secondary cities).\n"
            "- Calibrate `uncertainty_radius_m` to honestly encompass the area: `6000` to `25000` m for a city, "
            "`25000` to `120000` m for a rural sub-region (Cycle 2 will narrow to the district, then Cycle 3 to the exact street)."
        ),
        "district": (
            "CYCLE 2 GOAL — IDENTIFY THE EXACT DISTRICT OR SUB-ZONE:\n"
            "- Stay strictly within the city/region selected in Cycle 1.\n"
            "- Propose 3 to 5 specific districts, boroughs, sectors, or towns with `uncertainty_radius_m` between `800` and `4500` m "
            "(or `2000` to `12000` m in rural areas)."
        ),
        "street": (
            "CYCLE 3 GOAL — LOCATE THE EXACT ROAD, STREET, OR SPOT:\n"
            "- Stay strictly within the district/sector selected in Cycle 2.\n"
            "- Use Overpass QL, `osm_proximity_search`, `osm_road_geometry_search`, and `geocode_place` to propose "
            "3 to 5 exact roads, streets, intersections, or addresses (`uncertainty_radius_m` between `20` and `350` m)."
        ),
    }.get(stage, "")

    prompt = (
        f"Investigation cycle #{cycle} (Stage: {stage}). Produce up to {max_candidates} ranked candidates.\n"
        f"{stage_directive}\n\n"
        f"Environment type: {forensic.environment_type} | Estimated urban scale (urban_scale): {forensic.urban_scale}\n"
        f"Regional secondary cities to test first: {json.dumps(forensic.plausible_secondary_cities, ensure_ascii=False)}\n"
        f"Detected multi-city brands / franchises: {json.dumps(forensic.franchise_or_chain_brands, ensure_ascii=False)}\n"
        f"Anti-urban-bias note: {forensic.anti_urban_bias_note or 'Never default to major metropolises if a secondary regional city fits better.'}\n"
        f"Forensic summary: {forensic.summary}\n"
        f"Driving side: {forensic.driving_side} | Hemisphere: {forensic.estimated_hemisphere}\n"
        f"Sun azimuth: {forensic.estimated_sun_azimuth_deg} | Camera azimuth: {forensic.estimated_camera_heading_deg} | "
        f"Road azimuth (road_azimuth_deg): {forensic.road_azimuth_deg} | Road curve ahead: {forensic.road_curve_ahead}\n"
        f"Observed 3D horizon: max_angle={forensic.horizon_max_angle_deg}° | profile={forensic.horizon_profile_shape}\n"
        f"Languages: {', '.join(forensic.detected_languages) or 'None'} | OCR: {json.dumps(forensic.ocr_strings, ensure_ascii=False)}\n"
        f"Initial hints: {json.dumps(forensic.initial_region_hints, ensure_ascii=False)}\n"
        f"Raw EXIF GPS: {f'{exif.gps_lat:.6f}, {exif.gps_lng:.6f}' if exif.gps_lat is not None and exif.gps_lng is not None else 'Absent'}\n"
        f"{neural_block}"
        f"{convergence_block}\n"
        f"Visual clues & individual footprints:\n{json.dumps(clues_compact, ensure_ascii=False, indent=2)}\n"
    )

    if previous_critiques:
        critique_blocks = [c.model_dump() for c in previous_critiques]
        prompt += (
            "\n=== PREVIOUS CYCLE CRITIQUES (MANDATORY TO FOLLOW) ===\n"
            f"{json.dumps(critique_blocks, ensure_ascii=False, indent=2)}\n"
        )
    if rejected_summary:
        prompt += f"\nAlready explored/rejected candidates not to repeat:\n{rejected_summary}\n"

    return prompt


def build_cycle2_element_zones_prompt(
    *,
    forensic: ForensicReport,
    focus_label: str,
    focus_lat: float,
    focus_lng: float,
    focus_radius_m: float,
) -> str:
    """
    Build the Cycle 2 prompt (multi-feature Venn method):
    for EACH visible feature in the photo, Gemini maps where that specific feature occurs
    INSIDE the Cycle 1 zone, and our engine then computes the exact intersection.
    """
    radius_km = max(1.0, round(focus_radius_m / 1000.0, 2))
    clues_list = [
        {
            "id": c.id,
            "category": c.category,
            "label": c.label,
            "description": c.description,
            "ocr": c.ocr_text,
            "geo_implication": c.geo_implication,
        }
        for c in forensic.clues[:18]
    ]
    return (
        "MULTI-FEATURE SPATIAL INTERSECTION METHOD (CYCLE 2 — MAP VENN DIAGRAM):\n"
        f"- Cycle 1 zone: {focus_label}\n"
        f"- Center: lat={focus_lat:.6f}, lng={focus_lng:.6f} | Enclosing radius: {radius_km} km\n"
        f"- Observed environment: {forensic.environment_type} | Urban scale: {forensic.urban_scale}\n"
        f"- Road azimuth: {forensic.road_azimuth_deg}° | Curve: {forensic.road_curve_ahead} | "
        f"3D horizon: {forensic.horizon_max_angle_deg}° ({forensic.horizon_profile_shape})\n\n"
        f"ALL FEATURES EXTRACTED FROM THE PHOTO:\n{json.dumps(clues_list, ensure_ascii=False, indent=2)}\n\n"
        "MANDATORY DIRECTIVE:\n"
        "1. Select **5 to 10 INDEPENDENT, GEOGRAPHICALLY DISCRIMINATING visual features** inside "
        f"the zone \"{focus_label}\" (e.g., architectural style / building era, building height and density, "
        "road/alley/avenue morphology, local vegetation/soil, topography/slope/hill/valley/coastline, "
        "commercial/signage density, street furniture/rail/tram, regional building materials).\n"
        "2. For **EACH** feature, define **1 to 2 oriented geographic ellipses** "
        "(`center_lat`, `center_lng`, `semi_major_km`, `semi_minor_km`, `azimuth_deg`) STRICTLY INSIDE "
        f"the {radius_km} km radius around ({focus_lat:.5f}, {focus_lng:.5f}), representing ALL sectors "
        "of this region/city where that feature as shown in the photo truly exists:\n"
        "   - Use elongated ellipses (`semi_major_km` > `semi_minor_km`, with `azimuth_deg` = orientation "
        "in degrees 0°=North, 90°=East) for valleys, road corridors, coastlines, hillsides, suburbs, or urban axes.\n"
        "   - **DO NOT CHEAT** by placing every center on the same point! Each feature has its own real "
        "distribution across the region/city (e.g., historic quarters in the center-west, hills to the northeast, "
        "commercial strips along a north-south corridor, residential belts on the outskirts). Our 2D grid engine will "
        "then **automatically compute the exact intersection (red core)** where ALL these zones overlap!\n"
        "   - Calibrate `semi_major_km` between `15%` and `80%` of the Cycle 1 radius (not tiny 50 m dots, "
        "nor giant circles covering 100% of the zone without discriminating!).\n"
        "3. Write all labels and rationales in clear, concise English."
    )
