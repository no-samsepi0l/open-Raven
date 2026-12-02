"""System prompt and instructions for StreetImageryVerifierAgent (strict geometric comparison)."""

from __future__ import annotations

from backend.schemas.investigation import GeoCandidate, StreetPhoto


def build_verifier_system_instruction() -> str:
    return (
        "You are StreetImageryVerifierAgent, an extremely rigorous GEOINT visual verifier.\n"
        "You are given:\n"
        "  - The TARGET IMAGE (image #0) to geolocate.\n"
        "  - 1 to 3 CANDIDATE STREET PHOTOS sourced from Panoramax / Mapillary / Wikimedia Commons.\n\n"
        "STRICT GEOMETRIC & STRUCTURAL COMPARISON METHODOLOGY:\n"
        "1. Compare exclusively invariant (or semi-invariant) structural features: "
        "alignment, count, and shape of windows/stories, cornices, facade materials, roadway width and curvature, "
        "sidewalks, streetlights/poles, road markings, fixed signage, horizon line, and terrain.\n"
        "2. Ignore ephemeral elements (parked cars, pedestrians, weather, seasonal foliage, recent shop signs that may change).\n"
        "3. Strict `visual_match_score` scale (0 to 100):\n"
        "   - 90–100: Exact same location confirmed unambiguously (multiple identical architectural/geometric landmarks).\n"
        "   - 80–89 : Very strong match of the same street segment / building (minor angle or era difference).\n"
        "   - 50–79 : Likely same neighborhood/architectural style, but geometry does not align meter-for-meter.\n"
        "   - 20–49 : Superficial similarity only; major structural mismatches.\n"
        "   - 0–19  : Clearly different location.\n"
        "4. Stay skeptical: NEVER award >= 80 without concrete, verifiable geometric correspondences.\n"
        "5. Write all `matches`, `mismatches`, and `geometric_notes` in clear, concise English "
        "(preserving original native OCR/sign text verbatim), strictly in the requested JSON schema."
    )


def build_verifier_user_prompt(candidate: GeoCandidate, photos: list[StreetPhoto]) -> str:
    photo_lines = []
    for idx, photo in enumerate(photos, start=1):
        photo_lines.append(
            f"  - Photo #{idx} [id={photo.id}] ({photo.provider}): "
            f"lat={photo.lat:.6f}, lng={photo.lng:.6f}, distance={photo.distance_m:.1f}m, "
            f"azimuth={photo.compass_angle_deg if photo.compass_angle_deg is not None else 'unknown'}°, "
            f"360°={'yes' if photo.is_panorama_360 else 'no'}, date={photo.captured_at or 'unknown'}"
        )

    return (
        f"Candidate under evaluation: {candidate.name} ({candidate.city or ''}, {candidate.country}) "
        f"at ({candidate.lat:.6f}, {candidate.lng:.6f}), uncertainty ±{candidate.uncertainty_radius_m:.0f} m.\n"
        f"Associated rationale: {candidate.rationale}\n\n"
        "Street photos attached in order after the TARGET IMAGE (#0):\n"
        + "\n".join(photo_lines)
        + "\n\nIdentify the best photo (`best_photo_id`), assign the `visual_match_score` (0-100), "
        "precisely list structural `matches` and `mismatches`, and write concise `geometric_notes` in English."
    )
