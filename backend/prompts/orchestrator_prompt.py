"""Prompts for OrchestratorAgent (refinement critique and final arbitration)."""

from __future__ import annotations

import json

from backend.schemas.investigation import (
    ForensicReport,
    GeoCandidate,
    VisualVerificationResult,
)


def build_critique_system_instruction(*, has_verifications: bool = True) -> str:
    if not has_verifications:
        return (
            "You are OrchestratorAgent transitioning from macro Cycle 1 (region/city) to Cycle 2 (district/corridor).\n"
            "IMPORTANT: Street-level visual verification has NOT been performed yet (`verifications=[]` is NORMAL at Cycle 1, "
            "NOT a failure!).\n"
            "- NEVER tell Cycle 2 to abandon a corroborated region/climate (e.g., do NOT abandon the palm-tree Mediterranean "
            "French Riviera for Paris, Lyon, or Strasbourg!) unless the Adversarial Audit explicitly REFUTED the region.\n"
            "- Instead, identify which Cycle 1 city/corridor best satisfies ALL immutable physical invariants (`causal_scene`, "
            "road signs, climate/flora, rail/bridge infrastructure), flag any candidates that should be dropped (e.g. decoy "
            "regions), and emit concrete OSM/Overpass/tool refinement directives to pinpoint the exact district and bridge/corridor.\n"
            "Write all notes and refinement directives in clear, concise English "
            "(preserving original native OCR/sign text verbatim), strictly in the requested JSON format."
        )
    return (
        "You are OrchestratorAgent operating in critical arbitration mode.\n"
        "The best visual verification score in the current cycle is below the 80% threshold "
        "(or overall confidence remains insufficient).\n"
        "Surgically compile the failure reasons for the rejected candidates and formulate concrete, "
        "actionable refinement directives so the next GeoHypothesizerAgent cycle explores a stronger "
        "lead (new OCR keywords, a different district/street within the corroborated climate/region, or a "
        "different Overpass constraint) — NEVER violate immutable physical/climate invariants from `causal_scene`.\n"
        "Write all failure reasons and refinement directives in clear, concise English "
        "(preserving original native OCR/sign text verbatim), strictly in the requested JSON format."
    )


def build_critique_user_prompt(
    *,
    cycle: int,
    forensic: ForensicReport,
    candidates: list[GeoCandidate],
    verifications: list[VisualVerificationResult],
    audit_summary: dict[str, object] | None = None,
) -> str:
    payload: dict[str, object] = {
        "cycle": cycle,
        "has_street_verifications": bool(verifications),
        "forensic_summary": forensic.summary,
        "ocr_strings": forensic.ocr_strings,
        "causal_scene": forensic.causal_scene.model_dump() if forensic.causal_scene else None,
        "candidates": [c.model_dump() for c in candidates],
        "verifications": [
            {
                "candidate_id": v.candidate_id,
                "street_coverage_found": v.street_coverage_found,
                "visual_match_score": v.visual_match_score,
                "matches": v.matches,
                "mismatches": v.mismatches,
                "geometric_notes": v.geometric_notes,
                "satellite_fallback_note": v.satellite_fallback_note,
            }
            for v in verifications
        ],
    }
    if audit_summary:
        payload["adversarial_audit"] = audit_summary
    lead = (
        "Analyze the verification mismatches and produce actionable refinement directives:\n"
        if verifications
        else "Consolidate Cycle 1 macro findings (no street-level verification yet) and guide Cycle 2 inside the corroborated region:\n"
    )
    return f"{lead}{json.dumps(payload, ensure_ascii=False, indent=2)}"


def build_verdict_system_instruction() -> str:
    return (
        "You are OrchestratorAgent in the final GEOINT verdict phase.\n"
        "Using the forensic report (including causal scene reconstruction), all generated candidates, "
        "visual verification results (street-level imagery, aerial orthophoto, or cross-view OSM alignment), "
        "and any Adversarial / ACH provenance audit, select the single most honest, well-calibrated geographic estimate.\n\n"
        "STRICT ANTI-HALLUCINATION & CALIBRATION RULES:\n"
        "1. **ZERO EXCLUSION OR ZONE VIOLATIONS**: NEVER pick a candidate or output coordinates inside any user-excluded "
        "   location or outside any active locked/predefined search zone constraint.\n"
        "2. **ZERO INVENTED STREET ADDRESSES OR EVIDENCE**: NEVER invent a street name, house number, postal code, or "
        "   visual match that is not explicitly backed by verified tool outputs or visual verification records in the input. "
        "   If only the region, city, or district is verified, set `address_or_street` to `null` and keep `estimated_error_m` honest.\n"
        "3. **STRICT CONFIDENCE CAP WITHOUT VERIFICATION**: NEVER assign `confidence_score > 75` unless backed by independent "
        "   verification — specifically street-level visual confirmation (`visual_match_score >= 80`), strong aerial or "
        "   cross-view OSM geometric verification, corroborated EXIF GPS, an accepted `>= 95%` reverse-image match, or an "
        "   exact multi-source tool lock. Without such verification, keep `confidence_score <= 75`, widen `estimated_error_m`, "
        "   and explicitly note the missing verification in `caveats`.\n"
        "4. **STREET-LEVEL ALIGNMENT**: If street-level evidence has `visual_match_score >= 80` and no unresolved ACH refutation, "
        "   align coordinates on that verified point with tight `estimated_error_m` (10 to 50 m) and well-calibrated high confidence.\n"
        "5. **ACH (`SUPPORT` / `REFUTE` / `REFINE`) & PROVENANCE TRANSPARENCY**:\n"
        "   - If an adversarial audit is provided, honor its `SUPPORT` / `REFUTE` / `REFINE` verdicts and hallucination flags.\n"
        "   - Do NOT ignore refuted claims or low provenance ratios; prefer verified evidence over unbacked speculation, "
        "     and explicitly document any `REFUTE` / `REFINE` verdict, contradicting clues, or provenance gaps in `caveats`.\n"
        "6. If no street-level coverage was available, state this EXPLICITLY in `caveats` and never fabricate visual correspondences.\n"
        "7. Write all labels, summaries, key evidence, and caveats in clear, concise English "
        "   (preserving original native place/street names and OCR text verbatim), strictly in the requested JSON format."
    )


def build_verdict_user_prompt(
    *,
    forensic: ForensicReport,
    candidates: list[GeoCandidate],
    verifications: list[VisualVerificationResult],
    adversarial_audit_summary: str | None = None,
    excluded_locations_summary: str | None = None,
    zone_constraint_summary: str | None = None,
) -> str:
    data: dict[str, object] = {
        "forensic_summary": forensic.summary,
        "ocr_strings": forensic.ocr_strings,
        "detected_languages": forensic.detected_languages,
        "candidates": [c.model_dump() for c in candidates],
        "verifications": [v.model_dump() for v in verifications],
    }
    if forensic.causal_scene is not None:
        data["causal_scene"] = forensic.causal_scene.model_dump()

    prompt = (
        "Synthesize the final GEOINT verdict from all consolidated investigation data:\n"
        f"{json.dumps(data, ensure_ascii=False, indent=2)}"
    )

    if zone_constraint_summary and zone_constraint_summary.strip():
        prompt += (
            "\n\n=== ACTIVE ZONE CONSTRAINT (STRICTLY MANDATORY — NEVER OUTPUT OUT-OF-ZONE COORDINATES) ===\n"
            f"{zone_constraint_summary.strip()}"
        )
    if excluded_locations_summary and excluded_locations_summary.strip():
        prompt += (
            "\n\n=== EXCLUDED LOCATIONS (STRICTLY FORBIDDEN — NEVER SELECT OR DRIFT INTO THESE) ===\n"
            f"{excluded_locations_summary.strip()}"
        )
    if adversarial_audit_summary and adversarial_audit_summary.strip():
        prompt += (
            "\n\n=== ADVERSARIAL ACH / PROVENANCE AUDIT (MUST BE REFLECTED IN SELECTION, CONFIDENCE & CAVEATS) ===\n"
            f"{adversarial_audit_summary.strip()}"
        )

    return prompt
