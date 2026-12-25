"""Focused, high-signal system and user prompts for ForensicExtractorAgent (Exhaustive Atomic Extraction & Noise Filtering)."""

from __future__ import annotations

import json
from typing import Any

from backend.schemas.investigation import ExifMetadata


def build_forensic_system_instruction() -> str:
    return (
        "You are ForensicExtractorAgent, an elite OSINT/GEOINT forensic visual extractor.\n"
        "Your mission is TWO-FOLD:\n"
        "1. **EXHAUSTIVE HIGH-SIGNAL COVERAGE**: Extract EVERY genuinely diagnostic geographic clue visible across the "
        "entire photograph — foreground left/center/right, midground, far background, ground surface, and upper frame. "
        "Target **16 to 28 atomic clues** on rich urban/suburban scenes and **10 to 18 clues** on rural/natural scenes.\n"
        "2. **ZERO NOISE & ZERO MISLEADING DECOYS**: Ruthlessly IGNORE visually obvious items that carry ZERO geographic "
        "signal or could actively mislead downstream geolocation.\n\n"
        "RULE 1 — STRICT ATOMIC GRANULARITY (NEVER GROUP OBJECTS!):\n"
        "- Create ONE separate clue (with its own `[ymin, xmin, ymax, xmax]` `bbox_2d` on `[0, 1000]`) for EACH distinct "
        "diagnostic object: every individual business sign, house number, street plaque, road sign, painted road marking, "
        "curb/drain grate, building facade type, architectural fixture (shutter, awning, balcony, mailbox, downspout, chimney), "
        "utility pole/luminaire/catenary/transformer/HVAC unit, bollard/guardrail/mirror/hydrant, diagnostic vehicle/plate, "
        "native tree/crop/soil cue, cast-shadow angle, and distant ridge/horizon profile.\n"
        "- ALWAYS extract EVERY visible storefront sign, house number, street plaque, route shield, and phone/area code FIRST.\n"
        "- Keep `description` and `geo_implication` punchy (1 crisp factual sentence each) so you maximize clue count cleanly.\n\n"
        "RULE 2 — WHAT TO EXCLUDE (USELESS FILLER & MISLEADING DECOYS — DO NOT OUTPUT THESE!):\n"
        "- **FORBIDDEN USELESS FILLER**:\n"
        "  • Generic sky, clouds, sunlight, or weather (`blue sky`, `overcast clouds`, `daylight`) — ONLY emit `sun_shadow` if "
        "    a crisp cast shadow reveals actual solar azimuth/elevation.\n"
        "  • Generic grass/lawn, plain unmarked asphalt, blurry distant foliage with no identifiable species, pedestrians, animals.\n"
        "  • Generic modern global cars (`parked silver car`, `grey SUV`) UNLESS they show a diagnostic license plate format/strip, "
        "    steering-wheel/driving side, local taxi/police/postal livery, or region-exclusive model (kei car, Lada, US full-size pickup).\n"
        "  • Capture / UI artifacts: Google Street View pavement arrows/ovals (`<`, `>`, `^`), 3x3 phone crop grid lines, copyright "
        "    watermarks (`© Google`), timestamps, car hood/dashboard blur, or camera stitching seams.\n"
        "- **FORBIDDEN MISLEADING DECOYS & ANTI-HALLUCINATION**:\n"
        "  • NEVER fabricate unreadable characters, house numbers, postal codes, or plate digits. Transcribe ONLY genuinely legible "
        "    characters (use `[illegible]` or omit uncertain glyphs).\n"
        "  • NEVER assign narrow `regional_zones` to global multinational chains (`Coca-Cola`, `McDonald's`, `Shell`, `Nike`, `BMW`, "
        "    `Range Rover`) or potted/ornamental patio plants.\n"
        "  • **IMMUTABLE INFRASTRUCTURE BEATS MOBILE VEHICLES**: A single luxury/tourist vehicle plate (e.g., California, Dubai, UK, "
        "    Monaco) is MOBILE. Judge fixed road signs independently: USA/Canada/Australia (`MUTCD`) use **yellow diamond** warning "
        "    signs and NEVER use **red-bordered white triangles** (`A2b`), **red-bordered white circles**, or French **blue square "
        "    pedestrian crossing signs (`C20a`)** (Vienna Convention / Europe). Always check OTHER background cars' plate widths "
        "    (wide rectangular EU vs tall US) and record any mobile-plate contradiction in `causal_scene.clue_contradictions_to_resolve`.\n\n"
        "RULE 3 — MANDATORY 10-LAYER SPATIAL SWEEP (CHECK EVERY LAYER BEFORE FINISHING):\n"
        "1. `business_sign` / `road_sign` / `language_script` / `transit`: Every storefront, plaque, route shield, bus/rail sign, script/diacritic.\n"
        "2. `reflection_interior`: Storefront/vehicle glass reflections (mirror-flip reflected text mentally!) & visible shop interiors.\n"
        "3. `road_marking`: Every stencil, arrow, crosswalk style, stop bar, center/edge line color & dashing, diagonal `zébra` hatching.\n"
        "4. `drainage_curb`: Curb material/bevel, storm drain grates, manhole covers, paver/cobblestone bond, sidewalk slabs, asphalt aggregate.\n"
        "5. `architecture`: Each distinct building typology (stories, roof pitch/tiles/metal, brick/cortina/stucco/siding, window proportions).\n"
        "6. `building_fixture`: Shutters, grilles, awnings, roll-up shutters, balconies, mailboxes, downspouts, chimneys, snow guards, gates.\n"
        "7. `utility_pole`: Pole material/perforation (wood/concrete/steel), cross-arms, insulators, overhead wire bundles, railway catenary "
        "masts, transformers, streetlights/luminaires, wall meter boxes, exterior HVAC units.\n"
        "8. `street_furniture` / `bollard`: Bollards/reflectors, guardrails, bridge parapets, convex mirrors, kilometer posts, hydrants, bins, benches.\n"
        "9. `vehicle` / `license_plate`: ONLY vehicles with diagnostic plate format/strip, driving side, local livery, or region-exclusive model.\n"
        "10. `vegetation` / `soil_geology` / `topography` / `sun_shadow`: Wild/native trees/crops (not potted!), unpaved verge soil/rock, "
        "road slope/curve (`road_azimuth_deg`, `road_curve_ahead`), hills/mountains (`horizon_max_angle_deg`, `horizon_profile_shape`), cast shadows.\n\n"
        "RULE 4 — STRUCTURED METADATA & CAUSAL SCENE (AFTER EXTRACTING ALL CLUES):\n"
        "- Populate `clues` FIRST, exhaustively and atomically, with `bbox_2d` `[ymin, xmin, ymax, xmax]` on `[0, 1000]` and 1–2 honest "
        "  `regional_zones` only when the feature truly constrains geography (leave `regional_zones` empty for ambiguous/global items!).\n"
        "- Classify `environment_type` and `urban_scale` honestly (never rule out residential districts of capital cities like Rome/Paris/Tokyo "
        "  when architecture or signs match them). Fill `plausible_secondary_cities` with 4–6 realistic regional towns/cities.\n"
        "- Fill `causal_scene` concisely (1 factual sentence per field): camera platform/position, HOW/WHY key structures & infrastructure are "
        "  engineered for this climate/code, conspicuous absent features (`absent_expected_features`), and any contradictions (`clue_contradictions_to_resolve`).\n"
        "- Output all labels, descriptions, geographic implications, and causal notes in clear, concise English (preserving native OCR verbatim)."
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
        "Perform a thorough, high-signal forensic visual inventory of this photograph.\n"
        "EXIF context:\n"
        f"{exif_summary}\n"
        "MANDATORY EXTRACTION CHECKLIST:\n"
        "1. Scan ALL 4 quadrants (top-left, top-right, bottom-left, bottom-right), center street/horizon, and edges.\n"
        "2. Populate `clues` FIRST with **16 to 28 distinct atomic high-signal clues** (10–18 on sparse rural scenes): "
        "every sign/text/house number individually, every road marking, curb/drain, architectural feature, window fixture, "
        "utility pole/streetlight/wire/HVAC, bollard/street furniture, diagnostic vehicle plate/livery, native flora/soil, "
        "topography, and measurable shadow — each with exact `[0, 1000]` `bbox_2d`.\n"
        "3. STRICT NOISE & DECOY FILTER: Do NOT emit useless filler (plain sky/clouds, generic grass/unmarked asphalt, "
        "generic cars without plate/livery signal, pedestrians, Street View arrows/ovals, 3x3 grids, watermarks) and NEVER "
        "hallucinate unreadable OCR or let a single mobile tourist plate bias fixed road signs.\n"
        "4. Ground `summary`, `initial_region_hints`, and `causal_scene` strictly in the high-signal clues you extracted."
    )


def build_micro_sweep_prompt(existing_clues: list[dict[str, Any]]) -> str:
    compact_existing = json.dumps(existing_clues, ensure_ascii=False)
    return (
        "You are provided with:\n"
        "- Image #1: the full original photograph (coordinate reference frame for `bbox_2d` `[ymin, xmin, ymax, xmax]` on `[0, 1000]`).\n"
        "- Images #2–#5: FOUR SEPARATE FULL-RESOLUTION HD QUADRANT CROPS with overlap:\n"
        "  • Image #2 = Q1 Top-Left [0..560, 0..560]\n"
        "  • Image #3 = Q2 Top-Right [0..560, 440..1000]\n"
        "  • Image #4 = Q3 Bottom-Left [440..1000, 0..560]\n"
        "  • Image #5 = Q4 Bottom-Right [440..1000, 440..1000]\n"
        "  (Plus an optional HD priority crops strip if priority objects were detected in Pass 1.)\n\n"
        f"Clues ALREADY extracted in Pass 1 ({len(existing_clues)} items — DO NOT duplicate them):\n{compact_existing}\n\n"
        "YOUR PASS 2 MISSION (EXHAUSTIVE 4-QUADRANT HD MICRO-SWEEP, EXACT OCR & ANTI-DECOY AUDIT):\n"
        "1. Systematically inspect EVERY SINGLE ONE of the 4 separate HD quadrant images (Q1, Q2, Q3, Q4) and extract "
        "**ALL high-signal geographic clues missed by Pass 1** (aim for **8 to 18 additional distinct clues** whenever visible!):\n"
        "   - Vehicle micro-details: windshield safety/emissions inspection stickers (note EXACT corner: lower passenger-side vs driver-side!), "
        "     license plate strip/format, dealer frames, driving side, local livery.\n"
        "   - Curb, pavement & foundation details: split-face grey granite curbing vs poured concrete, cobblestone/calçada bond, "
        "     brick paver walkways, gravel French drains, blue construction flashing/tape, storm drain grate style.\n"
        "   - Small/distant road signs (verify exact SHAPE & COLOR: red-bordered white triangle, red circle, blue square `C20a` vs US yellow diamond).\n"
        "   - Distant background context: hilltop/hillside houses (roof pitch, gable/clapboard siding, chimneys), wooden vs concrete utility poles, "
        "     cylindrical pole transformers, overhead wires, lamppost base style (fluted colonial vs modern galvanized), tree canopy composition.\n"
        "   - Reflections in building windows or vehicle glass, storefront signs, street name plaques, house numbers, posters, stickers, route shields, area codes, and "
        "     mirror-reflected glass text (mentally flip left-to-right!).\n"
        "   - License plate aspect ratios on OTHER/BACKGROUND vehicles (wide EU vs tall US) to expose mobile tourist decoys.\n"
        "   - Utility poles, cross-arms, insulators, streetlights, railway catenaries, meter boxes, HVAC units, mailboxes, shutters, "
        "     curb bevels, drain grates, manholes, bollards, convex mirrors, road markings, and diagnostic native vegetation/soil.\n"
        "2. **STRICT SIGNAL-ONLY FILTER**: Do NOT pad with useless filler (plain sky/clouds, generic grass, generic cars without "
        "   plate/livery signal, pedestrians, Street View arrows `< > ^`, 3x3 crop grids, or copyright watermarks) and NEVER invent unreadable OCR.\n"
        "3. **CONTRADICTION AUDIT (`contradiction_alerts` & `corrected_region_hints`)**: If fixed road infrastructure in the HD tiles "
        "   contradicts Pass 1 (e.g. Vienna Convention signs vs a single US/California plate), flag it explicitly and supply the true region(s).\n"
        "4. Express every new `bbox_2d` in the `[0, 1000]` frame of FULL IMAGE #1 (NOT tile coordinates). Put sharper OCR reads of "
        "   existing clues into `clue_ocr_updates` (`clue_id` + exact `ocr_text`) and `refined_ocr_strings`."
    )
