"""Prompts for OrchestratorAgent (refinement critique and final arbitration)."""

from __future__ import annotations

import json

from backend.schemas.investigation import (
    ForensicReport,
    GeoCandidate,
    VisualVerificationResult,
)


def build_critique_system_instruction() -> str:
    return (
        "You are OrchestratorAgent operating in critical arbitration mode.\n"
        "The best visual verification score in the current cycle is below the 80% threshold "
        "(or overall confidence remains insufficient).\n"
        "Surgically compile the failure reasons for the rejected candidates and formulate concrete, "
        "actionable refinement directives so the next GeoHypothesizerAgent cycle explores a stronger "
        "lead (new OCR keywords, a different district/city, or a different Overpass constraint).\n"
        "Write all failure reasons and refinement directives in clear, concise English "
        "(preserving original native OCR/sign text verbatim), strictly in the requested JSON format."
    )


def build_critique_user_prompt(
    *,
    cycle: int,
    forensic: ForensicReport,
    candidates: list[GeoCandidate],
    verifications: list[VisualVerificationResult],
) -> str:
    payload = {
        "cycle": cycle,
        "forensic_summary": forensic.summary,
        "ocr_strings": forensic.ocr_strings,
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
    return (
        "Analyze the failure or insufficiency of this cycle and produce actionable refinement directives:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def build_verdict_system_instruction() -> str:
    return (
        "You are OrchestratorAgent in the final GEOINT verdict phase.\n"
        "Using the forensic report, all generated candidates, and visual verification results "
        "(Panoramax / Mapillary / Wikimedia or satellite fallback), select the best honest, "
        "well-calibrated geographic estimate.\n"
        "CALIBRATION RULES:\n"
        "- If street-level evidence has a `visual_match_score >= 80`, align the coordinates on that point "
        "with a tight `estimated_error_m` (10 to 50 m) and high confidence.\n"
        "- If no street-level coverage was available, state this EXPLICITLY in `caveats` and "
        "calibrate `estimated_error_m` and `confidence_score` honestly (never overstate).\n"
        "- Never fabricate missing visual evidence.\n"
        "- Write all labels, summaries, key evidence, and caveats in clear, concise English "
        "(preserving original native place/street names and OCR text verbatim), strictly in the requested JSON format."
    )


def build_verdict_user_prompt(
    *,
    forensic: ForensicReport,
    candidates: list[GeoCandidate],
    verifications: list[VisualVerificationResult],
) -> str:
    data = {
        "forensic_summary": forensic.summary,
        "ocr_strings": forensic.ocr_strings,
        "detected_languages": forensic.detected_languages,
        "candidates": [c.model_dump() for c in candidates],
        "verifications": [v.model_dump() for v in verifications],
    }
    return (
        "Synthesize the final GEOINT verdict from all consolidated investigation data:\n"
        f"{json.dumps(data, ensure_ascii=False, indent=2)}"
    )
