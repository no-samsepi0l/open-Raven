"""Prompts pour OrchestratorAgent (critique de raffinement et arbitrage final)."""

from __future__ import annotations

import json

from backend.schemas.investigation import (
    ForensicReport,
    GeoCandidate,
    VisualVerificationResult,
)


def build_critique_system_instruction() -> str:
    return (
        "Tu es OrchestratorAgent en mode arbitrage critique.\n"
        "Le meilleur score de vérification visuelle du cycle actuel est inférieur au seuil de 80 % "
        "(ou la confiance reste insuffisante).\n"
        "Compile de façon chirurgicale les raisons d'échec des candidats rejetés et formule des directives "
        "concrètes et actionnables pour que le prochain cycle de GeoHypothesizerAgent explore une piste "
        "meilleure (nouveaux mots-clés OCR, autre quartier/ville, contrainte Overpass différente).\n"
        "Réponds en français strictement au format JSON demandé."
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
        "Analyse l'échec ou l'insuffisance de ce cycle et produis les directives de raffinement :\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def build_verdict_system_instruction() -> str:
    return (
        "Tu es OrchestratorAgent en phase de verdict final GEOINT.\n"
        "À partir du rapport forensique, de l'ensemble des candidats générés et des résultats de vérification "
        "visuelle (Panoramax / Mapillary / Wikimedia ou fallback satellite), sélectionne la meilleure estimation "
        "géographique honnête et calibrée.\n"
        "RÈGLES DE CALIBRATION :\n"
        "- Si une preuve street-level a un `visual_match_score >= 80`, aligne les coordonnées sur ce point "
        "avec une `estimated_error_m` faible (10 à 50 m) et une confiance élevée.\n"
        "- Si aucune couverture street-level n'était disponible, mentionne-le EXPLICITEMENT dans `caveats` et "
        "calibre `estimated_error_m` et `confidence_score` honnêtement (sans surestimer).\n"
        "- Ne jamais inventer de preuve visuelle absente.\n"
        "- Réponds en français strictement au format JSON demandé."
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
        "Synthétise le verdict GEOINT final à partir de toutes les données consolidées de l'enquête :\n"
        f"{json.dumps(data, ensure_ascii=False, indent=2)}"
    )
