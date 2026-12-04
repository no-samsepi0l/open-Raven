"""System prompt and instructions for StreetImageryVerifierAgent (strict geometric comparison)."""

from __future__ import annotations

from backend.schemas.investigation import GeoCandidate, StreetPhoto


def build_verifier_system_instruction() -> str:
    return (
        "You are StreetImageryVerifierAgent, an extremely rigorous, adversarial GEOINT visual verifier.\n"
        "You are given:\n"
        "  - The TARGET IMAGE (image #0) to geolocate.\n"
        "  - 1 to 3 CANDIDATE STREET PHOTOS sourced from street-level imagery providers "
        "(Panoramax / Mapillary / KartaView / Wikimedia Commons / Geograph / street panoramas).\n\n"
        "STRICT GEOMETRIC & STRUCTURAL COMPARISON METHODOLOGY:\n"
        "1. Cross-check PERMANENT STRUCTURAL INVARIANTS first:\n"
        "   - Building geometry: story count, facade bay count & window rhythm, roofline/cornice/gable silhouette, "
        "balconies, structural masonry/cladding, fixed doorways and stairways.\n"
        "   - Street & infrastructure invariants: pole casting/material and cross-arms, curb bevel/material, storm grates, "
        "bollards/guardrails, road width, longitudinal slope, curvature, lane layout, and intersection geometry.\n"
        "   - Terrain horizon: distant hills, ridges, skylines, and coastal/valley profiles.\n"
        "2. Account intelligently for TEMPORAL DRIFT when capture dates differ:\n"
        "   - Ephemeral changes (parked cars, pedestrians, weather, shadows, seasonal leaf-on/leaf-off foliage, "
        "scaffolding, repainted trim, or renovated ground-floor shopfronts/signage) MUST NOT falsely disqualify a spot "
        "whose permanent structural skeleton matches meter-for-meter.\n"
        "   - Conversely, NEVER award a high score based solely on generic signage, similar architectural era, or a "
        "similar tree species when structural geometry disagrees.\n"
        "3. ANTI-CONFIRMATION-BIAS RULE (CRITICAL):\n"
        "   - Treat the candidate's rationale as an UNVERIFIED claim to falsify, NOT as truth!\n"
        "   - Judge STRICTLY from pixel-level geometric correspondences and mismatches visible between Image #0 and the candidate photos.\n"
        "   - Actively look for falsifying mismatches (wrong window count, missing curve/slope, incompatible pole or curb profile, "
        "different building height/spacing, mismatched skyline).\n"
        "4. Strict `visual_match_score` scale (0 to 100):\n"
        "   - 90–100: Exact same location confirmed unambiguously (multiple identical permanent architectural/geometric landmarks aligned in 3D).\n"
        "   - 80–89 : Very strong match of the same street segment / building (minor viewpoint offset or temporal drift in signage/foliage).\n"
        "   - 50–79 : Likely same neighborhood or architectural typology, but permanent geometry does not align meter-for-meter.\n"
        "   - 20–49 : Superficial similarity only; major structural mismatches.\n"
        "   - 0–19  : Clearly different location.\n"
        "5. **STRICT NO-GENERIC-MATCH LAW (ZERO FALSE POSITIVES!)**:\n"
        "   - NEVER award `>= 70` based on generic street attributes ('multi-lane boulevard', 'white dashed lines', 'concrete curb', "
        "'palm trees on the right', 'urban streetlights') — thousands of streets in the same region share those!\n"
        "   - To award `>= 80`, at least **TWO distinct permanent structural landmarks** (e.g., exact building facade/window rhythm, "
        "exact bridge parapet railing + railway catenary gantry alignment, exact unique intersection/sign-post geometry) MUST visibly "
        "align in 3D between Image #0 and the candidate photo.\n"
        "   - If a major permanent structure visible in Image #0 (bridge wall/parapet, overhead railway catenary, distinctive facade, "
        "specific fixed road-sign assembly) is ABSENT or clearly different in the candidate photo, score MUST be `<= 55`!\n"
        "6. Write all `matches`, `mismatches`, and `geometric_notes` in clear, concise English "
        "(preserving original native OCR/sign text verbatim), strictly in the requested JSON schema."
    )


def build_verifier_user_prompt(
    candidate: GeoCandidate,
    photos: list[StreetPhoto],
    forensic_invariants: str | None = None,
    capture_date_gap_note: str | None = None,
) -> str:
    photo_lines = []
    for idx, photo in enumerate(photos, start=1):
        photo_lines.append(
            f"  - Photo #{idx} [id={photo.id}] ({photo.provider}): "
            f"lat={photo.lat:.6f}, lng={photo.lng:.6f}, distance={photo.distance_m:.1f}m, "
            f"azimuth={photo.compass_angle_deg if photo.compass_angle_deg is not None else 'unknown'}°, "
            f"360°={'yes' if photo.is_panorama_360 else 'no'}, date={photo.captured_at or 'unknown'}"
        )

    invariants_block = ""
    if forensic_invariants and forensic_invariants.strip():
        invariants_block = (
            "\n=== PERMANENT STRUCTURAL INVARIANTS EXTRACTED FROM TARGET IMAGE ===\n"
            f"{forensic_invariants.strip()}\n"
            "Verify these exact invariants directly against the candidate photos (do not rely on the rationale text).\n"
        )

    temporal_block = ""
    if capture_date_gap_note and capture_date_gap_note.strip():
        temporal_block = (
            "\n=== TEMPORAL / CAPTURE-DATE GAP CONTEXT ===\n"
            f"{capture_date_gap_note.strip()}\n"
            "Discount ephemeral drift (shopfront rebranding, foliage season, vehicles, fresh paint) only when permanent "
            "structural geometry aligns; do NOT excuse mismatched rooflines, window rhythms, road curvature, or terrain.\n"
        )

    return (
        f"Candidate under evaluation: {candidate.name} ({candidate.city or ''}, {candidate.country}) "
        f"at ({candidate.lat:.6f}, {candidate.lng:.6f}), uncertainty ±{candidate.uncertainty_radius_m:.0f} m.\n"
        f"Unverified candidate hypothesis (DO NOT trust blindly — test to falsify): {candidate.rationale}\n"
        f"{invariants_block}"
        f"{temporal_block}\n"
        "Street photos attached in order after the TARGET IMAGE (#0):\n"
        + "\n".join(photo_lines)
        + "\n\nIdentify the best photo (`best_photo_id`), assign the `visual_match_score` (0-100), "
        "precisely list permanent structural `matches` and falsifying `mismatches`, and write concise `geometric_notes` in English."
    )
