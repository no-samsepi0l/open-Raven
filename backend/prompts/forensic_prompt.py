"""System prompt and user instructions for ForensicExtractorAgent (Exhaustive Extraction & GeoSpy Intersection)."""

from __future__ import annotations

import json
from typing import Any

from backend.prompts import load_geoint_playbook
from backend.schemas.investigation import ExifMetadata


def build_forensic_system_instruction() -> str:
    playbook = load_geoint_playbook()
    return (
        "You are ForensicExtractorAgent, a world-class expert in exhaustive OSINT/GEOINT image forensic analysis (GeoSpy Pro / PlonkIt level).\n"
        "Your mandatory mission is to extract ABSOLUTELY ALL observable visual clues from the photo — from major features down to "
        "the smallest background or reflection micro-clue — without EVER settling for 4 or 5 summarized items.\n\n"
        "GOLDEN RULE #1 — STRICT ATOMIC GRANULARITY (ZERO GROUPING!):\n"
        "- STRICTLY FORBIDDEN to merge multiple objects into a single vague clue (e.g., NEVER write a single clue "
        "'Chinese signs' if 4 or 5 signs are visible: create ONE separate clue with its own `bbox_2d` for EACH "
        "sign, banner, poster, or reflection!).\n"
        "- Everything visible in the image must be captured separately: aim for **16 to 30+ distinct clues** whenever the scene "
        "is rich (urban, suburban, or village), and **12 to 20+ clues** on a rural/natural scene.\n"
        "- Keep `description` and `geo_implication` dense and precise (1 punchy factual sentence each) so you can list "
        "every clue without truncating the JSON.\n\n"
        "GOLDEN RULE #2 — SYSTEMATIC SPATIAL SWEEP ACROSS 12 MANDATORY LAYERS:\n"
        "Methodically scan the foreground left/center/right, midground, distant street end / intersection, ground, and upper frame:\n"
        "1. `business_sign` / `road_sign` / `language_script`: EACH hanging sign, distant storefront fascia, street plaque, "
        "poster, or sticker individually. WARNING: for Traditional Chinese / historical Japanese, also check the traditional "
        "RIGHT -> LEFT reading order on horizontal signs (e.g., displayed `科傷` = `傷科`!).\n"
        "2. `reflection_interior`: REFLECTIONS IN WINDOWS / STOREFRONTS (mentally mirror-flip text to read banners "
        "located behind/across from the camera!) AND visible interiors through glass (lanterns, counter, indoor signage).\n"
        "3. `road_marking`: EACH painted road marking separately (ground character e.g. `停`/`止まれ`/arrow, transverse stop line, "
        "red/yellow/white edge lines on both sides).\n"
        "4. `drainage_curb`: metal storm grates, concrete drainage slabs (e.g., with round lifting holes), manhole covers, curbs, "
        "threshold steps/ramps, and asphalt aggregate.\n"
        "5. `architecture`: EACH distinct building typology separately (e.g., 5-story beige ceramic-tiled walk-up on one side, "
        "tall white 13+ story residential tower in the background, renovated wood/metal ground-floor storefront).\n"
        "6. `building_fixture`: protruding metal window security cages (`鐵窗`), corrugated polycarbonate or fabric awnings, "
        "metal roll-up shutters (`鐵捲門`), ornate residential entry gates, rain gutters.\n"
        "7. `utility_pole`: electric/telecom poles, overhead cable bundles crossing the street, wall-mounted junction/meter boxes, "
        "exterior split AC units on brackets (note layout/brand), streetlights.\n"
        "8. `street_furniture` / `bollard`: convex intersection mirrors (and red/white or yellow/black striped poles), bollards, "
        "kilometer markers, guardrails, mailboxes, barriers.\n"
        "9. `vehicle` / `license_plate`: parked scooters/motorcycles, cars, bicycles (local models, grab rails, plate format/color).\n"
        "10. `vegetation` / `soil_geology`: potted plants lined up along storefronts (species/climate), trees, damp moss on "
        "concrete, exposed soil or rock.\n"
        "11. `topography`: exact roadway morphology (narrow alley `巷/弄`, distant T-junction, slope, distant ridge or crest, "
        "`road_azimuth_deg`, `road_curve_ahead`, `horizon_max_angle_deg`, `horizon_profile_shape`).\n"
        "12. `sun_shadow` / `atmosphere_camera`: cast shadows, diffuse/humid vs direct lighting, camera / Street View artifacts.\n\n"
        "GOLDEN RULE #3 — MULTI-ZONE INTERSECTION & COUNTERACTING CAPITAL-CITY BIAS:\n"
        "1. Classify `environment_type` AND `urban_scale` ('capital_metropolis', 'secondary_regional_city', 'small_town', "
        "'village_hamlet', 'rural_road') without reflexively up-classing toward a capital city.\n"
        "2. Populate `plausible_secondary_cities` (4 to 8 plausible secondary regional cities or peripheral districts, e.g., "
        "New Taipei / Banqiao / Zhonghe / Yonghe / Sanchong / Taichung / Kaohsiung in addition to Taipei; Ternopil / Ivano-Frankivsk in Ukraine).\n"
        "3. Populate `franchise_or_chain_brands` (exact detected chains or commercial names) and `reverse_search_queries` (1 to 2 queries).\n"
        "4. For EACH clue (`clues`), provide `bbox_2d` `[ymin, xmin, ymax, xmax]` on `[0, 1000]` whenever it can be localized in the image, "
        "and `regional_zones` (1 to 2 circles `[label, center_lat, center_lng, radius_km, specificity_weight]`) outlining where that specific feature occurs.\n"
        "5. Never fabricate unreadable text. Write all summaries, labels, descriptions, geographic implications, and notes in clear, concise English "
        "(preserving original native OCR/sign text verbatim), strictly in the requested JSON format.\n\n"
        "=== HIGH-PRECISION GEOINT PLAYBOOK ===\n"
        f"{playbook}"
    )


def build_forensic_user_prompt(exif: ExifMetadata) -> str:
    exif_summary = (
        f"- Dimensions (after exif_transpose): {exif.width}x{exif.height} (aspect ratio {exif.aspect_ratio:.2f}, format {exif.format})\n"
        f"- EXIF present: {'Yes' if exif.has_exif else 'No'}\n"
    )
    if exif.has_exif:
        if exif.camera_make or exif.camera_model:
            exif_summary += f"- Camera: {exif.camera_make or ''} {exif.camera_model or ''}\n"
        if exif.datetime_original:
            exif_summary += f"- Capture date/time: {exif.datetime_original}\n"
        if exif.focal_length_mm is not None:
            exif_summary += f"- Focal length: {exif.focal_length_mm} mm\n"
        if exif.gps_lat is not None and exif.gps_lng is not None:
            exif_summary += (
                f"- Raw EXIF GPS detected: lat={exif.gps_lat:.6f}, lng={exif.gps_lng:.6f} "
                "(must be visually verified independently)\n"
            )
        if exif.gps_img_direction_deg is not None:
            exif_summary += f"- EXIF compass azimuth: {exif.gps_img_direction_deg:.1f}°\n"

    return (
        "Perform an EXHAUSTIVE forensic inventory of this photograph (GeoSpy Pro / OSINT level).\n"
        "EXIF technical context:\n"
        f"{exif_summary}\n"
        "CRITICAL EXHAUSTIVENESS DIRECTIVE:\n"
        "- Do NOT stop at 4 or 6 clues! Every visible detail matters.\n"
        "- Break down every object individually (every near or distant sign, every window reflection and interior detail, "
        "every road marking, edge line, storm grate/drain slab, tile/facade type, window security cage, "
        "awning, roll-up shutter, gate, AC unit, cable bundle, convex traffic mirror, scooter/vehicle, potted plant, "
        "intersection geometry, and atmosphere).\n"
        "- Extract **18 to 30+ distinct atomic clues** (or every feature actually present) with accurate `[0, 1000]` `bbox_2d` "
        "and `regional_zones` for mathematical intersection analysis.\n"
        "- Write all summaries, labels, descriptions, and geographic implications in clear, concise English (keeping original native OCR text verbatim)."
    )


def build_micro_sweep_prompt(existing_clues: list[dict[str, Any]]) -> str:
    compact_existing = json.dumps(existing_clues, ensure_ascii=False)
    return (
        "You are provided with:\n"
        "- Image #1: the full original photograph (coordinate reference frame for `bbox_2d` `[ymin, xmin, ymax, xmax]` on `[0, 1000]`).\n"
        "- Image #2: an HD 6-zone zoomed contact sheet (Q1 Top-Left, Q2 Top-Right, Q3 Bottom-Left/Reflections, "
        "Q4 Bottom-Right/Roadway, Z5 Zoomed Distant Intersection, Z6 Signs/Top-Center).\n\n"
        f"Clues ALREADY extracted in Pass 1 (DO NOT duplicate them):\n{compact_existing}\n\n"
        "YOUR PASS 2 MISSION (MISSED MICRO-DETAILS SWEEP & HIGH-DEFINITION OCR):\n"
        "1. Carefully inspect all 6 zoomed HD tiles and find **ALL visible features missed by Pass 1** "
        "(aim for 6 to 16 additional clues if present):\n"
        "   - Small background signs at the far intersection, vertical side signs clipped at frame edges.\n"
        "   - Careful reading of vertical text, traditional signs written RIGHT TO LEFT (e.g., `科傷` -> `傷科`), "
        "and **mirror-reflected text in storefront glass** (mentally flip it to decipher!).\n"
        "   - Visible shop interiors (hanging lanterns, furniture, indoor posters).\n"
        "   - Roadway convex mirrors, striped poles, storm grates, perforated drainage slabs, edge lines.\n"
        "   - Window cages (`鐵窗`), polycarbonate/fabric awnings, metal gates, roll-up shutters, split AC units, "
        "telecom boxes, distant scooters/motorcycles, potted plants, camera artifacts.\n"
        "2. For every new clue in `additional_clues`, you MUST express `bbox_2d` in the `[0, 1000]` frame "
        "of FULL IMAGE #1 (NOT internal contact-sheet coordinates!), with `regional_zones`.\n"
        "3. If you read clearer OCR text for an existing Pass 1 clue (faded, distant, or reflected sign), "
        "populate `clue_ocr_updates` (`clue_id` + exact `ocr_text`) and add all decoded strings to `refined_ocr_strings`.\n"
        "4. Write all new clue labels, descriptions, geographic implications, and micro-details in clear, concise English "
        "(preserving original native OCR/sign text verbatim)."
    )
