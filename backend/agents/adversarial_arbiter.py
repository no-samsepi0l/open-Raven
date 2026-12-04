"""Phase 4C: Adversarial ACH / GeoPAVE Falsifier & Deterministic Anti-Hallucination Provenance Verifier."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from typing import Any

from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, BaseAgent
from backend.providers.base import haversine_m
from backend.schemas.investigation import (
    AdversarialAuditReport,
    ArbiterVerdictKind,
    ExcludedLocation,
    GeoCandidate,
    HypothesisAudit,
    InvestigationState,
    ProvenanceCheck,
    VisualVerificationResult,
)
from backend.tools.spatial_intersection import score_points_against_physical_constraints

logger = logging.getLogger(__name__)

_VERDICT_SEVERITY: dict[ArbiterVerdictKind, int] = {
    "SUPPORT": 0,
    "REFINE": 1,
    "REFUTE": 2,
}

_TOOL_CLAIMED_SOURCES: frozenset[str] = frozenset(
    {
        "overpass",
        "nominatim",
        "road_geometry",
        "dem_horizon",
        "local_vpr_lightglue",
        "local_crossview",
    }
)


class _RawHypothesisAudit(BaseModel):
    candidate_id: str
    verdict: ArbiterVerdictKind = "REFINE"
    falsification_score: int = Field(default=50, ge=0, le=100)
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    missing_checks: list[str] = Field(default_factory=list)
    recommended_action: str = ""


class _RawAdversarialAuditOutput(BaseModel):
    overall_verdict: ArbiterVerdictKind = "REFINE"
    lead_candidate_id: str | None = None
    hypothesis_audits: list[_RawHypothesisAudit] = Field(default_factory=list)
    hallucination_flags: list[str] = Field(default_factory=list)
    refinement_directives: list[str] = Field(default_factory=list)


def _safe_lat_lng(raw_lat: Any, raw_lng: Any) -> tuple[float, float] | None:
    try:
        lat = float(raw_lat)
        lng = float(raw_lng)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lng)):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        return None
    return lat, lng


def is_point_in_excluded_locations(
    lat: float,
    lng: float,
    state: InvestigationState,
) -> ExcludedLocation | None:
    """Return the first user-excluded zone containing (lat, lng), respecting the FULL exclusion_radius_m."""
    for ex in state.excluded_locations:
        radius_m = max(30.0, float(ex.exclusion_radius_m))
        if haversine_m(lat, lng, ex.lat, ex.lng) <= radius_m:
            return ex
    return None


def is_point_outside_predefined_area(
    lat: float,
    lng: float,
    state: InvestigationState,
) -> bool:
    """Return True if (lat, lng) lies outside the active predefined_area (radius_m * 1.25 / bbox)."""
    pa = state.predefined_area
    if pa is None:
        return False
    dist_m = haversine_m(lat, lng, pa.lat, pa.lng)
    max_radius_m = float(pa.radius_m) * 1.25
    if pa.bbox and len(pa.bbox) == 4:
        try:
            min_lng, min_lat, max_lng, max_lat = (float(v) for v in pa.bbox)
        except (TypeError, ValueError):
            return dist_m > max_radius_m
        if min_lng < max_lng and min_lat < max_lat:
            in_exact_bbox = (min_lat <= lat <= max_lat) and (min_lng <= lng <= max_lng)
            pad_lat = max(0.02, (max_lat - min_lat) * 0.15)
            pad_lng = max(0.02, (max_lng - min_lng) * 0.15)
            in_padded_bbox = (
                (min_lat - pad_lat <= lat <= max_lat + pad_lat)
                and (min_lng - pad_lng <= lng <= max_lng + pad_lng)
            )
            if not in_padded_bbox:
                return True
            return dist_m > max_radius_m and not in_exact_bbox
    return dist_m > max_radius_m


def is_point_outside_focus_constraint(
    lat: float,
    lng: float,
    focus_constraint: dict[str, Any] | None,
) -> bool:
    """Return True if (lat, lng) lies outside an active focus_constraint (focus_radius_m * 1.25 / bbox)."""
    if not focus_constraint:
        return False
    coords = _safe_lat_lng(focus_constraint.get("focus_lat"), focus_constraint.get("focus_lng"))
    if coords is None:
        return False
    f_lat, f_lng = coords
    try:
        f_rad = float(focus_constraint.get("focus_radius_m") or 0.0)
    except (TypeError, ValueError):
        return False
    if f_rad <= 0.0:
        return False
    dist_m = haversine_m(lat, lng, f_lat, f_lng)
    max_r = f_rad * 1.25
    raw_bbox = focus_constraint.get("predefined_bbox")
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        try:
            min_lng, min_lat, max_lng, max_lat = (float(v) for v in raw_bbox)
            if min_lng < max_lng and min_lat < max_lat:
                in_exact = (min_lat <= lat <= max_lat) and (min_lng <= lng <= max_lng)
                pad_lat = max(0.02, (max_lat - min_lat) * 0.15)
                pad_lng = max(0.02, (max_lng - min_lng) * 0.15)
                in_padded = (
                    (min_lat - pad_lat <= lat <= max_lat + pad_lat)
                    and (min_lng - pad_lng <= lng <= max_lng + pad_lng)
                )
                if not in_padded:
                    return True
                return dist_m > max_r and not in_exact
        except (TypeError, ValueError):
            pass
    return dist_m > max_r


def collect_verified_evidence_points(
    state: InvestigationState,
    ctx: AgentContext | None = None,
) -> list[dict[str, Any]]:
    """
    Aggregate ALL ground-truth tool coordinates across the investigation:
      - state.exif (and additional_photos EXIF GPS) -> 'exif_gps'
      - state.reverse_image_samples (confirmed or is_exact_match_95) -> 'reverse_image_95'
      - state.overpass_queries (extracted_points) -> 'overpass'
      - ctx.spatial_anchor_points (QLever, Overture, Nominatim, Wikidata, DEM, CrossView, VTP) -> exact tool source
      - ctx.cycle3_local_hunt (street hits with inliers>=18 or composite_score>=60; crossview/aerial >=60)
      - state.forensic_report.neural_geo_clusters -> 'neural_prior'
    """
    points: list[dict[str, Any]] = []

    # 1. EXIF GPS (primary photo + any additional photos carrying EXIF GPS)
    if state.exif is not None:
        coords = _safe_lat_lng(state.exif.gps_lat, state.exif.gps_lng)
        if coords is not None:
            points.append(
                {
                    "lat": coords[0],
                    "lng": coords[1],
                    "source": "exif_gps",
                    "label": "Primary photo EXIF GPS",
                    "tolerance_m": 250.0,
                }
            )
    extra_items = list(state.additional_photos)
    if ctx is not None and not extra_items and ctx.additional_images:
        extra_items = [ex.item for ex in ctx.additional_images]
    for item in extra_items:
        if item.exif is not None:
            coords = _safe_lat_lng(item.exif.gps_lat, item.exif.gps_lng)
            if coords is not None:
                points.append(
                    {
                        "lat": coords[0],
                        "lng": coords[1],
                        "source": "exif_gps",
                        "label": f"Additional photo EXIF GPS ({item.filename})",
                        "tolerance_m": 250.0 if item.proximity == "exact_spot" else 550.0,
                    }
                )

    # 2. Reverse image samples (ONLY user-confirmed or >=95% exact match)
    for sample in state.reverse_image_samples:
        if sample.user_decision == "confirmed" or sample.is_exact_match_95:
            coords = _safe_lat_lng(sample.lat, sample.lng)
            if coords is not None:
                points.append(
                    {
                        "lat": coords[0],
                        "lng": coords[1],
                        "source": "reverse_image_95",
                        "label": sample.extracted_location or sample.title,
                        "user_confirmed": sample.user_decision == "confirmed",
                        "similarity_score": int(sample.similarity_score),
                    }
                )

    # 3. Overpass queries (extracted_points)
    for ovp in state.overpass_queries:
        for pt in ovp.extracted_points:
            coords = _safe_lat_lng(pt.get("lat"), pt.get("lng") if pt.get("lng") is not None else pt.get("lon"))
            if coords is not None:
                points.append(
                    {
                        "lat": coords[0],
                        "lng": coords[1],
                        "source": "overpass",
                        "label": str(pt.get("label") or pt.get("name") or ovp.purpose),
                        "purpose": ovp.purpose,
                        "cycle": ovp.cycle,
                    }
                )

    # 4. Context spatial anchor points (QLever, Overture, Nominatim, Wikidata, DEM, CrossView OSM, Mapillary VTP)
    if ctx is not None:
        for pt in ctx.spatial_anchor_points:
            coords = _safe_lat_lng(pt.get("lat"), pt.get("lng") if pt.get("lng") is not None else pt.get("lon"))
            if coords is not None:
                points.append(
                    {
                        "lat": coords[0],
                        "lng": coords[1],
                        "source": str(pt.get("source") or "tool"),
                        "label": str(pt.get("label") or pt.get("name") or "Spatial anchor"),
                    }
                )

        # 5. Cycle 3 local PyTorch Street Hunter & Cross-View hits
        hunt = ctx.cycle3_local_hunt
        if hunt is not None:
            for hit in getattr(hunt, "street_hits", None) or []:
                inliers = int(getattr(hit, "inliers", 0) or 0)
                comp = int(getattr(hit, "composite_score", 0) or 0)
                photo = getattr(hit, "photo", None)
                if photo is not None and (inliers >= 18 or comp >= 60):
                    coords = _safe_lat_lng(getattr(photo, "lat", None), getattr(photo, "lng", None))
                    if coords is not None:
                        points.append(
                            {
                                "lat": coords[0],
                                "lng": coords[1],
                                "source": "local_vpr_lightglue",
                                "label": f"Local VPR {getattr(photo, 'provider', 'street')} ({inliers} inliers)",
                                "inliers": inliers,
                                "composite_score": comp,
                            }
                        )
            for cv_hit in getattr(hunt, "crossview_osm_hits", None) or []:
                bev_sc = int(getattr(cv_hit, "bev_score", 0) or 0)
                if bev_sc >= 60:
                    coords = _safe_lat_lng(getattr(cv_hit, "lat", None), getattr(cv_hit, "lng", None))
                    if coords is not None:
                        points.append(
                            {
                                "lat": coords[0],
                                "lng": coords[1],
                                "source": "local_crossview",
                                "label": str(getattr(cv_hit, "label", "Cross-View OSM BEV")),
                                "bev_score": bev_sc,
                            }
                        )
            for ah in getattr(hunt, "aerial_hits", None) or []:
                comp = int(getattr(ah, "composite_score", 0) or 0)
                if comp >= 60:
                    coords = _safe_lat_lng(getattr(ah, "lat", None), getattr(ah, "lng", None))
                    if coords is not None:
                        points.append(
                            {
                                "lat": coords[0],
                                "lng": coords[1],
                                "source": "local_crossview",
                                "label": str(getattr(ah, "label", "Aerial Cross-View")),
                                "composite_score": comp,
                            }
                        )

    # 6. Neural geospatial prior clusters (PLONK / GeoCLIP / Chipoint-2)
    if state.forensic_report is not None:
        for nc in state.forensic_report.neural_geo_clusters:
            coords = _safe_lat_lng(nc.lat, nc.lng)
            if coords is not None:
                points.append(
                    {
                        "lat": coords[0],
                        "lng": coords[1],
                        "source": "neural_prior",
                        "label": nc.label,
                        "radius_km": float(nc.radius_km),
                        "probability_mass": float(nc.probability_mass),
                    }
                )

    return points


def _web_searches_mention_candidate(cand: GeoCandidate, state: InvestigationState) -> bool:
    """Return True if any recorded web search query or snippet explicitly mentions the candidate's street or city."""
    if not state.web_searches:
        return False
    tokens: list[str] = []
    for raw in (cand.street_hint, cand.city, cand.name):
        if raw:
            clean = raw.strip().lower()
            if len(clean) >= 4:
                tokens.append(clean)
                for part in clean.replace(",", " ").replace("-", " ").split():
                    if len(part) >= 5 and part not in tokens:
                        tokens.append(part)
    if not tokens:
        return False

    corpus_parts: list[str] = []
    for ws in state.web_searches:
        corpus_parts.append(ws.query.lower())
        for snip in ws.snippets:
            corpus_parts.append(str(snip.get("title") or "").lower())
            corpus_parts.append(str(snip.get("snippet") or "").lower())
    corpus = " ".join(corpus_parts)
    return any(tok in corpus for tok in tokens)


def _nearest_point(
    lat: float,
    lng: float,
    points: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, float]:
    best_pt: dict[str, Any] | None = None
    best_d = float("inf")
    for pt in points:
        d = haversine_m(lat, lng, float(pt["lat"]), float(pt["lng"]))
        if d < best_d:
            best_d = d
            best_pt = pt
    return best_pt, best_d


def enforce_candidate_provenance(
    candidates: list[GeoCandidate],
    state: InvestigationState,
    ctx: AgentContext | None = None,
) -> tuple[list[GeoCandidate], list[ProvenanceCheck], list[str]]:
    """
    Deterministically audit EVERY candidate's self-declared `source` and coordinates against real tool outputs,
    excluded zones (full radius), and predefined area boundaries (`radius_m * 1.25`).
    Downgrades fabricated or unverified provenance BEFORE stage-radius calibration or auto-injection.
    """
    evidence_points = collect_verified_evidence_points(state, ctx)
    exif_pts = [p for p in evidence_points if p["source"] == "exif_gps"]
    rev95_pts = [p for p in evidence_points if p["source"] == "reverse_image_95"]
    tool_pts = [p for p in evidence_points if p["source"] not in ("exif_gps", "reverse_image_95", "neural_prior")]
    vpr_pts = [p for p in tool_pts if p["source"] == "local_vpr_lightglue"]
    cv_pts = [p for p in tool_pts if p["source"] in ("local_crossview", "crossview_osm")]

    tools_ran = bool(
        state.overpass_queries
        or state.web_searches
        or (ctx is not None and (ctx.spatial_anchor_points or ctx.cycle3_local_hunt is not None or ctx.tool_bundle.has_tools))
    )

    audited: list[GeoCandidate] = []
    checks: list[ProvenanceCheck] = []
    hallucination_flags: list[str] = []

    for orig in candidates:
        c = orig.model_copy(deep=True)
        claimed_src = c.source

        # 1. Check EXIF GPS provenance (always enforced)
        if claimed_src == "exif_gps":
            matched_exif: tuple[dict[str, Any], float] | None = None
            for pt in exif_pts:
                d = haversine_m(c.lat, c.lng, float(pt["lat"]), float(pt["lng"]))
                tol = float(pt.get("tolerance_m", 250.0))
                if d <= tol and (matched_exif is None or d < matched_exif[1]):
                    matched_exif = (pt, d)
            if matched_exif is None:
                c.source = "visual_reasoning"
                c.prior_confidence = round(min(float(c.prior_confidence), 0.65), 3)
                flag = f"Hallucinated exif_gps provenance on {c.id} ({c.name}): no EXIF GPS within 250 m."
                hallucination_flags.append(flag)
                prov_tag = f"[provenance:hallucinated] {flag}"
                if prov_tag not in c.contradicting_clues:
                    c.contradicting_clues.append(prov_tag)
                checks.append(
                    ProvenanceCheck(
                        claim=f"{c.id} ({c.name}) claimed source='exif_gps'",
                        status="contradicted",
                        source_tool="exif",
                        detail="No EXIF GPS coordinate exists within 250 m; downgraded to 'visual_reasoning'.",
                    )
                )
            else:
                checks.append(
                    ProvenanceCheck(
                        claim=f"{c.id} ({c.name}) source='exif_gps'",
                        status="verified",
                        source_tool="exif",
                        detail=f"Matched EXIF GPS within {matched_exif[1]:.0f} m.",
                    )
                )

        # 2. Check reverse_image_95 provenance (always enforced)
        elif claimed_src == "reverse_image_95":
            near_rev, rev_d = _nearest_point(c.lat, c.lng, rev95_pts)
            if near_rev is None or rev_d > 500.0:
                c.source = "visual_reasoning"
                c.prior_confidence = round(min(float(c.prior_confidence), 0.65), 3)
                flag = (
                    f"Hallucinated reverse_image_95 provenance on {c.id} ({c.name}): "
                    "no confirmed or >=95% reverse-image sample within 500 m."
                )
                hallucination_flags.append(flag)
                prov_tag = f"[provenance:hallucinated] {flag}"
                if prov_tag not in c.contradicting_clues:
                    c.contradicting_clues.append(prov_tag)
                checks.append(
                    ProvenanceCheck(
                        claim=f"{c.id} ({c.name}) claimed source='reverse_image_95'",
                        status="contradicted",
                        source_tool="reverse_image",
                        detail="No confirmed or >=95% reverse-image coordinate exists within 500 m; downgraded to 'visual_reasoning'.",
                    )
                )
            else:
                checks.append(
                    ProvenanceCheck(
                        claim=f"{c.id} ({c.name}) source='reverse_image_95'",
                        status="verified",
                        source_tool="reverse_image",
                        detail=f"Matched verified reverse-image sample '{near_rev.get('label', '')}' ({rev_d:.0f} m away).",
                    )
                )

        # 3. Check spatial/OSM/VPR/CrossView tool-backed claims
        elif claimed_src in _TOOL_CLAIMED_SOURCES:
            tol_m = max(650.0, float(c.uncertainty_radius_m) * 1.5)
            if claimed_src == "local_vpr_lightglue":
                pool = vpr_pts
            elif claimed_src == "local_crossview":
                pool = cv_pts
            else:
                pool = tool_pts
            near_pt, near_d = _nearest_point(c.lat, c.lng, pool)
            if near_pt is not None and near_d <= tol_m:
                checks.append(
                    ProvenanceCheck(
                        claim=f"{c.id} ({c.name}) source='{claimed_src}'",
                        status="verified",
                        source_tool=str(near_pt.get("source") or claimed_src),
                        detail=f"Coordinates backed by {near_pt.get('source', claimed_src)} ({near_d:.0f} m <= {tol_m:.0f} m).",
                    )
                )
            elif tools_ran:
                if _web_searches_mention_candidate(c, state):
                    c.source = "web_search"
                else:
                    c.source = "visual_reasoning"
                c.prior_confidence = round(min(float(c.prior_confidence), 0.65), 3)
                flag = (
                    f"Unverified '{claimed_src}' provenance on {c.id} ({c.name}): "
                    f"no verified tool coordinates within {tol_m:.0f} m (downgraded to '{c.source}')."
                )
                hallucination_flags.append(flag)
                prov_tag = f"[provenance:unverified] {flag}"
                if prov_tag not in c.contradicting_clues:
                    c.contradicting_clues.append(prov_tag)
                checks.append(
                    ProvenanceCheck(
                        claim=f"{c.id} ({c.name}) claimed source='{claimed_src}'",
                        status="unverified",
                        source_tool=claimed_src,
                        detail=(
                            f"Zero verified tool coordinates within {tol_m:.0f} m; downgraded to '{c.source}' "
                            "and capped prior_confidence <= 0.65."
                        ),
                    )
                )

        # 4. Check web_search claims when web searches ran
        elif claimed_src == "web_search" and state.web_searches:
            if _web_searches_mention_candidate(c, state):
                checks.append(
                    ProvenanceCheck(
                        claim=f"{c.id} ({c.name}) source='web_search'",
                        status="verified",
                        source_tool="web_search",
                        detail="Candidate place/street name appears in recorded OSINT web search results.",
                    )
                )
            else:
                checks.append(
                    ProvenanceCheck(
                        claim=f"{c.id} ({c.name}) claimed source='web_search'",
                        status="unverified",
                        source_tool="web_search",
                        detail="Candidate name/street not explicitly present in recorded web search snippets.",
                    )
                )

        # 5. Exclusion zone audit (FULL exclusion_radius_m, NO 1500m cap!)
        hit_ex = is_point_in_excluded_locations(c.lat, c.lng, state)
        if hit_ex is not None:
            dist_ex = haversine_m(c.lat, c.lng, hit_ex.lat, hit_ex.lng)
            flag = (
                f"Exclusion violation on {c.id} ({c.name}): falls inside user-excluded zone "
                f"'{hit_ex.label}' ({dist_ex:.0f} m <= {hit_ex.exclusion_radius_m:.0f} m)."
            )
            hallucination_flags.append(flag)
            checks.append(
                ProvenanceCheck(
                    claim=f"{c.id} ({c.name}) excluded-location check",
                    status="contradicted",
                    source_tool="excluded_locations",
                    detail=flag,
                )
            )

        # 6. Predefined search area audit (radius_m * 1.25 / bbox)
        if is_point_outside_predefined_area(c.lat, c.lng, state):
            pa = state.predefined_area
            assert pa is not None
            dist_pa = haversine_m(c.lat, c.lng, pa.lat, pa.lng)
            flag = (
                f"Zone boundary violation on {c.id} ({c.name}): {dist_pa / 1000.0:.1f} km from predefined area "
                f"'{pa.label}' (limit {(pa.radius_m * 1.25) / 1000.0:.1f} km)."
            )
            hallucination_flags.append(flag)
            checks.append(
                ProvenanceCheck(
                    claim=f"{c.id} ({c.name}) predefined-area containment",
                    status="contradicted",
                    source_tool="predefined_area",
                    detail=flag,
                )
            )

        audited.append(c)

    return audited, checks, hallucination_flags


def _extract_flora_geojsons(ctx: AgentContext | None) -> list[tuple[str, dict[str, Any], bool]]:
    if ctx is None or not ctx.flora_polygons:
        return []
    constraints: list[tuple[str, dict[str, Any], bool]] = []
    for entry in ctx.flora_polygons:
        if not isinstance(entry, dict):
            continue
        gj = entry.get("geojson")
        if not isinstance(gj, dict):
            continue
        label = str(
            entry.get("scientific_name")
            or entry.get("species_name")
            or entry.get("species")
            or entry.get("label")
            or entry.get("query")
            or "Flora species"
        ).strip()
        is_orn = bool(
            entry.get("likely_ornamental")
            or entry.get("is_ornamental")
            or entry.get("is_common_urban_ornamental")
            or entry.get("likely_ornamental_or_introduced")
        )
        constraints.append((label, gj, is_orn))
    return constraints


def _flatten_weather_rows(ctx: AgentContext | None) -> list[dict[str, Any]]:
    if ctx is None or not ctx.weather_checks:
        return []
    rows: list[dict[str, Any]] = []
    for entry in ctx.weather_checks:
        if not isinstance(entry, dict):
            continue
        nested = entry.get("candidates") if isinstance(entry.get("candidates"), list) else entry.get("results")
        if isinstance(nested, list):
            for row in nested:
                if isinstance(row, dict):
                    rows.append(row)
        elif "verdict" in entry and "lat" in entry:
            rows.append(entry)
    return rows


def verify_tool_provenance(
    state: InvestigationState,
    candidates: list[GeoCandidate],
    verifications: list[VisualVerificationResult],
    ctx: AgentContext | None = None,
) -> AdversarialAuditReport:
    """
    Stage 1 deterministic provenance & ACH falsification audit (0 LLM calls).
    Verifies every candidate against real tool coordinates, visual verification scores,
    flora/weather physical constraints, excluded zones, predefined area boundaries, and confidence calibration.
    """
    cycle = state.current_cycle
    audited_cands, prov_checks, hall_flags = enforce_candidate_provenance(candidates, state, ctx)
    evidence_points = collect_verified_evidence_points(state, ctx)
    tool_pts = [p for p in evidence_points if p["source"] != "neural_prior"]
    neural_pts = [p for p in evidence_points if p["source"] == "neural_prior"]

    verif_by_cand: dict[str, VisualVerificationResult] = {v.candidate_id: v for v in verifications}

    # Physical flora constraint evaluation (real iNaturalist GeoModel polygons)
    flora_geojsons = _extract_flora_geojsons(ctx)
    flora_eval_by_id: dict[str, dict[str, Any]] = {}
    if flora_geojsons and audited_cands:
        scored_flora = score_points_against_physical_constraints(
            [{"id": c.id, "lat": c.lat, "lng": c.lng} for c in audited_cands],
            flora_geojsons=flora_geojsons,
        )
        flora_eval_by_id = {str(item["id"]): item for item in scored_flora}

    weather_rows = _flatten_weather_rows(ctx)

    checks_by_cand: dict[str, list[ProvenanceCheck]] = {}
    for chk in prov_checks:
        cid = chk.claim.split(" ", 1)[0]
        checks_by_cand.setdefault(cid, []).append(chk)

    hypothesis_audits: list[HypothesisAudit] = []
    directives: list[str] = []

    for cand in audited_cands:
        supporting: list[str] = []
        contradicting: list[str] = []
        missing: list[str] = []
        hard_refute = False
        needs_refine = False
        has_corroboration = False

        cand_checks = checks_by_cand.get(cand.id, [])
        for chk in cand_checks:
            if chk.status == "verified":
                supporting.append(chk.detail)
                has_corroboration = True
            elif chk.status == "contradicted":
                contradicting.append(chk.detail)
                hard_refute = True
            elif chk.status == "unverified":
                contradicting.append(chk.detail)
                needs_refine = True

        # Independent tool coordinate proximity check
        near_tool, tool_d = _nearest_point(cand.lat, cand.lng, tool_pts)
        tool_tol_m = max(1200.0, float(cand.uncertainty_radius_m) * 1.5)
        if near_tool is not None and tool_d <= tool_tol_m:
            has_corroboration = True
            note = f"Corroborated by {near_tool['source']} anchor '{near_tool.get('label', '')}' ({tool_d:.0f} m away)."
            if note not in supporting and not any(near_tool["source"] in s for s in supporting):
                supporting.append(note)

        # Neural prior proximity check
        for np_pt in neural_pts:
            np_r_m = max(120_000.0, float(np_pt.get("radius_km", 80.0)) * 1000.0 * 1.5)
            d_np = haversine_m(cand.lat, cand.lng, float(np_pt["lat"]), float(np_pt["lng"]))
            if d_np <= np_r_m:
                has_corroboration = True
                mass_pct = int(round(float(np_pt.get("probability_mass", 0.0)) * 100))
                supporting.append(f"Consistent with local neural prior '{np_pt['label']}' (mass {mass_pct}%).")
                break

        # Visual verification check (street-level / aerial / crossview OSM)
        verif = verif_by_cand.get(cand.id)
        if verif is not None:
            if verif.street_coverage_found:
                if verif.visual_match_score >= 80:
                    has_corroboration = True
                    supporting.append(f"Confirmed by street-level visual match ({verif.visual_match_score}/100).")
                    prov_checks.append(
                        ProvenanceCheck(
                            claim=f"{cand.id} ({cand.name}) street-level verification",
                            status="verified",
                            source_tool="street_verifier",
                            detail=f"Street-level imagery confirmed ({verif.visual_match_score}/100).",
                        )
                    )
                elif verif.visual_match_score < 45:
                    hard_refute = True
                    msg = f"Street-level visual mismatch ({verif.visual_match_score}/100): facade/street does not match target."
                    contradicting.append(msg)
                    prov_checks.append(
                        ProvenanceCheck(
                            claim=f"{cand.id} ({cand.name}) street-level verification",
                            status="contradicted",
                            source_tool="street_verifier",
                            detail=msg,
                        )
                    )
                else:
                    needs_refine = True
                    supporting.append(f"Partial street similarity ({verif.visual_match_score}/100); exact facade not yet locked.")
                    missing.append("Inspect adjacent streets or sequence-walk views to reach >= 80/100 visual confirmation.")
            else:
                if verif.crossview_osm_score is not None:
                    if verif.crossview_osm_score >= 65:
                        has_corroboration = True
                        supporting.append(f"Cross-View Ground-to-OSM BEV agreement ({verif.crossview_osm_score}/100).")
                    elif verif.crossview_osm_score < 35:
                        needs_refine = True
                        contradicting.append(f"Low Cross-View Ground-to-OSM BEV agreement ({verif.crossview_osm_score}/100).")
                if verif.best_photo is not None and verif.best_photo.provider == "esri_aerial":
                    if verif.visual_match_score >= 65:
                        has_corroboration = True
                        supporting.append(f"Aerial orthophoto geometric consistency ({verif.visual_match_score}/85).")
                    elif verif.visual_match_score < 35:
                        needs_refine = True
                        contradicting.append(f"Aerial orthophoto structural mismatch ({verif.visual_match_score}/85).")
                if not has_corroboration:
                    missing.append("No street-level visual confirmation obtained yet.")
        else:
            missing.append("Street-level / visual verification not yet performed at this scale.")

        # Flora polygon contradiction / support check
        fl_res = flora_eval_by_id.get(cand.id)
        if fl_res is not None:
            for sp in fl_res.get("physical_supported") or []:
                supporting.append(f"Inside real ecological range polygon of {sp}.")
                prov_checks.append(
                    ProvenanceCheck(
                        claim=f"{cand.id} flora range ({sp})",
                        status="verified",
                        source_tool="flora_biogeography",
                        detail=f"Candidate falls inside iNaturalist/GBIF range of {sp}.",
                    )
                )
            for sp in fl_res.get("physical_contradicted") or []:
                msg = f"Outside real native ecological range of {sp} (iNaturalist GeoModel polygon)."
                contradicting.append(msg)
                needs_refine = True
                prov_checks.append(
                    ProvenanceCheck(
                        claim=f"{cand.id} flora range ({sp})",
                        status="contradicted",
                        source_tool="flora_biogeography",
                        detail=msg,
                    )
                )

        # Historical weather contradiction / support check
        for wrow in weather_rows:
            w_coords = _safe_lat_lng(wrow.get("lat"), wrow.get("lng"))
            if w_coords is None:
                continue
            w_dist = haversine_m(cand.lat, cand.lng, w_coords[0], w_coords[1])
            w_tol = max(60_000.0, float(cand.uncertainty_radius_m) * 1.5)
            w_lbl = str(wrow.get("label") or "").lower()
            label_match = bool(
                w_lbl
                and (
                    (cand.city and cand.city.lower() in w_lbl)
                    or cand.name.lower() in w_lbl
                )
            )
            if w_dist <= w_tol or label_match:
                w_verd = str(wrow.get("verdict") or "").upper()
                w_exp = str(wrow.get("explanation") or "")
                if w_verd == "CONTRADICTED":
                    msg = f"Historical weather archive CONTRADICTED candidate: {w_exp}"
                    contradicting.append(msg)
                    hard_refute = True
                    prov_checks.append(
                        ProvenanceCheck(
                            claim=f"{cand.id} historical weather consistency",
                            status="contradicted",
                            source_tool="weather_archive",
                            detail=msg,
                        )
                    )
                elif w_verd == "CONSISTENT":
                    has_corroboration = True
                    supporting.append(f"Historical weather archive consistent: {w_exp}")
                    prov_checks.append(
                        ProvenanceCheck(
                            claim=f"{cand.id} historical weather consistency",
                            status="verified",
                            source_tool="weather_archive",
                            detail=w_exp or "Historical weather consistent.",
                        )
                    )
                break

        # Stage 1 deterministic MUTCD-vs-Vienna anti-decoy check:
        # If fixed road signs follow European Vienna Convention (red-bordered white triangle / C20a blue square pedestrian),
        # deterministically flag any USA / Canada / Australia (MUTCD yellow-diamond) candidate as CONTRADICTED!
        _cand_country_low = f"{cand.country} {cand.region or ''} {cand.name}".lower()
        _is_mutcd_na = any(
            tok in _cand_country_low
            for tok in ("united states", "usa", "california", "canada", "texas", "florida", "new york", "nevada")
        )
        if _is_mutcd_na and state.forensic_report is not None:
            _vienna_evidence = False
            for cl in state.forensic_report.clues:
                if cl.category == "road_sign":
                    cblob = f"{cl.label} {cl.description}".lower()
                    if (
                        (("triangular" in cblob or "triangle" in cblob) and ("red" in cblob or "warning" in cblob or "hump" in cblob or "bump" in cblob or "a2b" in cblob))
                        or "c20a" in cblob
                        or ("blue" in cblob and "pedestrian" in cblob and ("square" in cblob or "triangle" in cblob))
                    ):
                        _vienna_evidence = True
                        break
            if not _vienna_evidence and state.forensic_report.causal_scene is not None:
                cs_blob = " ".join(
                    state.forensic_report.causal_scene.clue_contradictions_to_resolve
                    + state.forensic_report.causal_scene.causal_geo_constraints
                ).lower()
                if "vienna convention" in cs_blob or "red-bordered white" in cs_blob or "exclude usa" in cs_blob:
                    _vienna_evidence = True
            if _vienna_evidence:
                msg = (
                    "IMMUTABLE INFRASTRUCTURE CONTRADICTION: Photo contains European Vienna Convention road signage "
                    "(red-bordered white warning triangle / blue square pedestrian sign), which is IMPOSSIBLE in MUTCD "
                    "USA/Canada jurisdictions (yellow diamonds). Any US license plate in frame is a mobile foreign/tourist vehicle!"
                )
                contradicting.append(msg)
                hard_refute = True
                prov_checks.append(
                    ProvenanceCheck(
                        claim=f"{cand.id} road-sign standard (MUTCD vs Vienna)",
                        status="contradicted",
                        source_tool="forensic_infrastructure",
                        detail=msg,
                    )
                )

        # Ungrounded high confidence check (>= 0.85 with zero corroborating tool/verification/neural proof)
        if cand.prior_confidence >= 0.85 and not has_corroboration:
            needs_refine = True
            flag = (
                f"Ungrounded high confidence ({int(round(cand.prior_confidence * 100))}%) on {cand.id} ({cand.name}) "
                "with zero corroborating tool, visual verification, or neural prior proof."
            )
            hall_flags.append(flag)
            contradicting.append(flag)
            prov_checks.append(
                ProvenanceCheck(
                    claim=f"{cand.id} confidence calibration",
                    status="unverified",
                    source_tool="arbiter",
                    detail="prior_confidence >= 0.85 without independent tool, visual, or neural corroboration.",
                )
            )

        # Carry forward candidate's own self-reported contradicting clues (and preserve prior provenance tags)
        for cc in cand.contradicting_clues[:6]:
            if not cc:
                continue
            if cc.startswith("[provenance:hallucinated] "):
                raw_flag = cc[len("[provenance:hallucinated] ") :].strip()
                if raw_flag not in hall_flags:
                    hall_flags.append(raw_flag)
                    prov_checks.append(
                        ProvenanceCheck(
                            claim=f"{cand.id} ({cand.name}) prior provenance check",
                            status="contradicted",
                            source_tool="provenance_guard",
                            detail=raw_flag,
                        )
                    )
                if raw_flag not in contradicting:
                    contradicting.append(raw_flag)
                hard_refute = True
            elif cc.startswith("[provenance:unverified] "):
                raw_flag = cc[len("[provenance:unverified] ") :].strip()
                if raw_flag not in hall_flags:
                    hall_flags.append(raw_flag)
                    prov_checks.append(
                        ProvenanceCheck(
                            claim=f"{cand.id} ({cand.name}) prior provenance check",
                            status="unverified",
                            source_tool="provenance_guard",
                            detail=raw_flag,
                        )
                    )
                if raw_flag not in contradicting:
                    contradicting.append(raw_flag)
                needs_refine = True
            elif f"Self-noted tension: {cc}" not in contradicting:
                contradicting.append(f"Self-noted tension: {cc}")

        # Determine per-candidate ACH verdict & falsification score
        if hard_refute:
            verdict: ArbiterVerdictKind = "REFUTE"
            fals_score = 92 if any(ch.status == "contradicted" for ch in cand_checks) else 82
            rec_action = "Discard this hypothesis and explore an alternative district/street satisfying all constraints."
        elif needs_refine or not has_corroboration:
            verdict = "REFINE"
            fals_score = 58 if needs_refine else 42
            rec_action = (
                "Cross-check coordinates using geocode_place / Overpass / street-level imagery "
                "before locking this location."
            )
        else:
            verdict = "SUPPORT"
            fals_score = 12 if (verif and verif.street_coverage_found and verif.visual_match_score >= 80) else 22
            rec_action = "Proceed to fine street-level confirmation or finalize if already visually locked."

        hypothesis_audits.append(
            HypothesisAudit(
                candidate_id=cand.id,
                candidate_name=cand.name,
                verdict=verdict,
                falsification_score=fals_score,
                supporting_evidence=supporting[:6],
                contradicting_evidence=contradicting[:6],
                missing_checks=missing[:4],
                recommended_action=rec_action,
            )
        )

    # Compute provenance_verified_ratio (0.0 .. 1.0)
    if prov_checks:
        verified_cnt = sum(1 for ch in prov_checks if ch.status == "verified")
        provenance_ratio = round(verified_cnt / float(len(prov_checks)), 3)
    else:
        provenance_ratio = 1.0

    # Determine lead candidate and overall ACH verdict
    lead_candidate_id: str | None = None
    overall_verdict: ArbiterVerdictKind = "REFINE"
    if hypothesis_audits:
        audit_by_id = {ha.candidate_id: ha for ha in hypothesis_audits}
        cand_by_id = {c.id: c for c in audited_cands}

        def _lead_key(ha: HypothesisAudit) -> tuple[int, int, float, int]:
            c = cand_by_id[ha.candidate_id]
            v = verif_by_cand.get(ha.candidate_id)
            v_score = v.visual_match_score if (v and v.visual_match_score >= 55) else 0
            return (
                -_VERDICT_SEVERITY[ha.verdict],
                v_score,
                float(c.prior_confidence),
                -ha.falsification_score,
            )

        best_ha = max(hypothesis_audits, key=_lead_key)
        lead_candidate_id = best_ha.candidate_id

        if best_ha.verdict == "SUPPORT":
            overall_verdict = "SUPPORT"
        elif all(ha.verdict == "REFUTE" for ha in hypothesis_audits) or best_ha.verdict == "REFUTE":
            overall_verdict = "REFUTE"
        else:
            overall_verdict = "REFINE"

        if overall_verdict != "SUPPORT":
            if hall_flags:
                directives.append(
                    "Anchor all next-cycle coordinates strictly on verified tool outputs (geocode_place, Overpass, QLever, Overture) and drop fabricated source tags."
                )
            for ha in hypothesis_audits:
                if ha.verdict == "REFUTE":
                    reason_snip = ha.contradicting_evidence[0] if ha.contradicting_evidence else "contradicted evidence"
                    directives.append(f"Reject {ha.candidate_name}: {reason_snip[:140]}")
                elif ha.missing_checks and len(directives) < 5:
                    directives.append(f"For {ha.candidate_name}: {ha.missing_checks[0]}")
        _ = audit_by_id

    # Deduplicate flags & directives preserving order
    dedup_flags = list(dict.fromkeys(hall_flags))
    dedup_directives = list(dict.fromkeys(directives))[:6]

    return AdversarialAuditReport(
        cycle=cycle,
        overall_verdict=overall_verdict,
        lead_candidate_id=lead_candidate_id,
        provenance_verified_ratio=provenance_ratio,
        hallucination_flags=dedup_flags,
        provenance_checks=prov_checks,
        hypothesis_audits=hypothesis_audits,
        refinement_directives=dedup_directives,
        model_used="deterministic",
    )


def _build_arbiter_system_instruction() -> str:
    return (
        "You are AdversarialArbiterAgent, an uncompromising Analysis of Competing Hypotheses (ACH) and GeoPAVE "
        "falsification auditor for GEOINT investigations.\n"
        "Your ONLY job is to STRESS-TEST and FALSIFY the current geographic candidates — NEVER confirm a candidate "
        "out of politeness or narrative coherence!\n"
        "STRICT RULES:\n"
        "1. **VISUALLY INSPECT THE ATTACHED PHOTOGRAPH DIRECTLY** — DO NOT trust Pass 1 summaries blindly! Test every "
        "candidate against immutable physical invariants visible with your own eyes: driving side, road-sign standard "
        "(**US/Canada/Australia MUTCD = yellow diamonds** vs **Europe Vienna Convention = white triangles with thick red border, "
        "red-bordered white circles, French blue square `C20a` pedestrian crossing signs**), road markings (French white diagonal "
        "`zébra` hatching), railway catenary wires, streetlights, OTHER/background cars' license plates (wide EU vs tall US), "
        "architecture, flora ecology, historical weather, topography, negative evidence (`absent_expected_features`), and "
        "unresolved `clue_contradictions_to_resolve`.\n"
        "1b. **ANTI-DECOY LAW (MOBILE VEHICLE vs IMMUTABLE INFRASTRUCTURE):** If a candidate is in the USA / Canada / California "
        "primarily because of ONE luxury car's license plate or PLONK/GeoCLIP pixel bias, yet the photo visibly contains a "
        "red-bordered white triangular warning sign, red-bordered circular sign, blue square European pedestrian sign (`C20a`), "
        "or wide European plates on background cars, you MUST assign **`REFUTE`** (`falsification_score >= 92`) and direct "
        "GeoHypothesizerAgent to pivot immediately to Europe (e.g., French Riviera / Côte d'Azur if French signs + palms + SNCF rail)!\n"
        "2. Check tool provenance rigorously: flag any candidate claiming precision or tool backing without matching "
        "tool coordinates or visual confirmation.\n"
        "3. Assign each candidate `SUPPORT` (strong corroborated fit with zero hard contradictions), `REFINE` "
        "(plausible but lacks independent verification or has unresolved tensions), or `REFUTE` (contradicted by "
        "physical evidence, visual mismatch, weather/flora, or zone/exclusion rules).\n"
        "4. `falsification_score` is 0..100 where 0 = zero falsification risk (rock-solid) and 100 = conclusively refuted.\n"
        "5. Provide concrete, actionable `refinement_directives` telling GeoHypothesizerAgent exact checks/tools to run next.\n"
        "6. Write all strings in clear, concise English strictly matching the requested JSON schema."
    )


def _build_arbiter_user_prompt(
    state: InvestigationState,
    candidates: list[GeoCandidate],
    verifications: list[VisualVerificationResult],
    deterministic_report: AdversarialAuditReport,
) -> str:
    fr = state.forensic_report
    payload: dict[str, Any] = {
        "cycle": state.current_cycle,
        "forensic_summary": fr.summary if fr else "",
        "driving_side": fr.driving_side if fr else "unknown",
        "detected_languages": fr.detected_languages if fr else [],
        "ocr_strings": fr.ocr_strings[:15] if fr else [],
        "causal_scene": fr.causal_scene.model_dump() if (fr and fr.causal_scene) else None,
        "neural_geo_clusters": [nc.model_dump() for nc in (fr.neural_geo_clusters[:3] if fr else [])],
        "candidates": [c.model_dump() for c in candidates],
        "verifications": [
            {
                "candidate_id": v.candidate_id,
                "street_coverage_found": v.street_coverage_found,
                "visual_match_score": v.visual_match_score,
                "crossview_osm_score": v.crossview_osm_score,
                "matches": v.matches[:5],
                "mismatches": v.mismatches[:5],
                "geometric_notes": v.geometric_notes[:240],
            }
            for v in verifications
        ],
        "deterministic_stage1_audit": {
            "overall_verdict": deterministic_report.overall_verdict,
            "provenance_verified_ratio": deterministic_report.provenance_verified_ratio,
            "hallucination_flags": deterministic_report.hallucination_flags,
            "hypothesis_audits": [ha.model_dump() for ha in deterministic_report.hypothesis_audits],
        },
        "excluded_locations": [ex.model_dump() for ex in state.excluded_locations],
    }
    return (
        "Audit the following investigation cycle using strict Analysis of Competing Hypotheses (ACH).\n"
        "Never overturn a deterministic Stage 1 REFUTE or provenance violation — sharpen contradictions and emit "
        "specific next-step falsification checks:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)[:14000]}"
    )


def _merge_llm_audit_with_deterministic(
    det_report: AdversarialAuditReport,
    llm_out: _RawAdversarialAuditOutput,
    llm_model: str,
) -> AdversarialAuditReport:
    """
    HARD MERGE INVARIANT:
    The LLM can NEVER upgrade a deterministic REFUTE or provenance violation to SUPPORT.
    It may only sharpen verdicts (SUPPORT -> REFINE/REFUTE, REFINE -> REFUTE), add contradicting
    evidence / hallucination flags, and emit concrete refinement directives.
    """
    llm_by_id = {ha.candidate_id.strip(): ha for ha in llm_out.hypothesis_audits if ha.candidate_id.strip()}

    # Track candidates that have deterministic provenance issues
    prov_violated_ids: set[str] = set()
    for chk in det_report.provenance_checks:
        if chk.status in ("contradicted", "unverified"):
            prov_violated_ids.add(chk.claim.split(" ", 1)[0])

    merged_audits: list[HypothesisAudit] = []
    for det_ha in det_report.hypothesis_audits:
        llm_ha = llm_by_id.get(det_ha.candidate_id)
        if llm_ha is None:
            merged_audits.append(det_ha)
            continue

        # Enforce hard monotonic severity: never allow LLM to soften deterministic REFUTE or provenance-flagged REFINE
        det_sev = _VERDICT_SEVERITY[det_ha.verdict]
        llm_sev = _VERDICT_SEVERITY[llm_ha.verdict]
        if det_ha.verdict == "REFUTE" or det_ha.candidate_id in prov_violated_ids:
            final_verdict: ArbiterVerdictKind = det_ha.verdict if det_sev >= llm_sev else llm_ha.verdict
        else:
            final_verdict = det_ha.verdict if det_sev >= llm_sev else llm_ha.verdict

        final_fals = max(det_ha.falsification_score, int(llm_ha.falsification_score))
        merged_supp = list(
            dict.fromkeys([*det_ha.supporting_evidence, *(s.strip() for s in llm_ha.supporting_evidence if s.strip())])
        )[:8]
        merged_cont = list(
            dict.fromkeys([*det_ha.contradicting_evidence, *(c.strip() for c in llm_ha.contradicting_evidence if c.strip())])
        )[:8]
        merged_miss = list(
            dict.fromkeys([*det_ha.missing_checks, *(m.strip() for m in llm_ha.missing_checks if m.strip())])
        )[:6]
        action = llm_ha.recommended_action.strip() or det_ha.recommended_action

        merged_audits.append(
            HypothesisAudit(
                candidate_id=det_ha.candidate_id,
                candidate_name=det_ha.candidate_name,
                verdict=final_verdict,
                falsification_score=max(0, min(100, final_fals)),
                supporting_evidence=merged_supp,
                contradicting_evidence=merged_cont,
                missing_checks=merged_miss,
                recommended_action=action,
            )
        )

    # Hard monotonic overall verdict: LLM can only sharpen, NEVER soften a deterministic REFUTE/REFINE
    det_ov_sev = _VERDICT_SEVERITY[det_report.overall_verdict]
    llm_ov_sev = _VERDICT_SEVERITY[llm_out.overall_verdict]
    merged_overall: ArbiterVerdictKind = (
        det_report.overall_verdict if det_ov_sev >= llm_ov_sev else llm_out.overall_verdict
    )
    if merged_audits and all(ha.verdict == "REFUTE" for ha in merged_audits):
        merged_overall = "REFUTE"

    # Choose lead candidate only if it is valid and NOT refuted when a non-refuted candidate exists
    valid_ids = {ha.candidate_id for ha in merged_audits}
    merged_by_id = {ha.candidate_id: ha for ha in merged_audits}
    lead_id = det_report.lead_candidate_id
    cand_llm_lead = (llm_out.lead_candidate_id or "").strip()
    if cand_llm_lead and cand_llm_lead in valid_ids:
        if merged_by_id[cand_llm_lead].verdict != "REFUTE" or all(ha.verdict == "REFUTE" for ha in merged_audits):
            lead_id = cand_llm_lead

    merged_flags = list(
        dict.fromkeys([*det_report.hallucination_flags, *(f.strip() for f in llm_out.hallucination_flags if f.strip())])
    )[:10]
    merged_dirs = list(
        dict.fromkeys([*det_report.refinement_directives, *(d.strip() for d in llm_out.refinement_directives if d.strip())])
    )[:8]

    return AdversarialAuditReport(
        cycle=det_report.cycle,
        overall_verdict=merged_overall,
        lead_candidate_id=lead_id,
        provenance_verified_ratio=det_report.provenance_verified_ratio,
        hallucination_flags=merged_flags,
        provenance_checks=det_report.provenance_checks,
        hypothesis_audits=merged_audits,
        refinement_directives=merged_dirs,
        model_used=f"deterministic+{llm_model}",
    )


class AdversarialArbiterAgent(BaseAgent):
    """Phase 4C GeoPAVE / ACH strict falsifier + deterministic anti-hallucination provenance verifier."""

    name = "AdversarialArbiterAgent"

    async def run(
        self,
        ctx: AgentContext,
        candidates: list[GeoCandidate],
        verifications: list[VisualVerificationResult],
        *,
        enable_llm_audit: bool = False,
    ) -> AdversarialAuditReport:
        ctx.check_cancelled()
        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": f"Adversarial ACH & Provenance Audit (Cycle {ctx.state.current_cycle})",
                "model": ctx.state.active_reasoning_model,
                "thinking_level": "low",
                "message": (
                    f"Auditing {len(candidates)} candidate(s) for tool provenance, physical contradictions, "
                    "and ACH falsification."
                ),
            },
            agent=self.name,
        )

        # Stage 1: Deterministic provenance & physical-constraint verification ALWAYS runs (0 LLM calls)
        report = verify_tool_provenance(ctx.state, candidates, verifications, ctx=ctx)

        # Stage 2: Optional LLM ACH falsifier (skipped on mocked gateways unless explicitly requested)
        is_mocked_gw = (
            ctx.gateway._injected_clients is not None  # noqa: SLF001
            or ctx.gateway._injected_paid_client is not None  # noqa: SLF001
            or ctx.gateway._openrouter_http_client is not None  # noqa: SLF001
        )
        should_run_llm = (
            (not is_mocked_gw or enable_llm_audit)
            and bool(candidates)
            and not ctx.is_time_budget_low(reserve_s=16.0)
        )

        if should_run_llm:
            rem = ctx.remaining_seconds()
            audit_role = "fast" if (rem is not None and rem < 45.0) else "reasoning"
            try:
                arbiter_contents: Any = _build_arbiter_user_prompt(ctx.state, candidates, verifications, report)
                if ctx.gemini_image_bytes:
                    arbiter_contents = [
                        types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg"),
                        arbiter_contents,
                    ]
                llm_out, llm_model = await ctx.gateway.generate_structured(
                    contents=arbiter_contents,
                    response_schema=_RawAdversarialAuditOutput,
                    config=ctx.state.config,
                    role=audit_role,
                    system_instruction=_build_arbiter_system_instruction(),
                    thinking_level="medium" if audit_role == "reasoning" else "low",
                    max_output_tokens=8192,
                    api_keys=ctx.api_keys,
                    paid_api_key=ctx.paid_api_key,
                    openrouter_api_keys=ctx.openrouter_api_keys,
                    timeout_override_s=ctx.call_timeout_seconds(floor_s=10.0, ceiling_s=28.0, reserve_s=8.0),
                    deadline_monotonic=ctx.sub_deadline(28.0, reserve_s=8.0),
                    handoff_context=ctx.build_handoff_context(),
                    on_model_switch=None,
                )
                ctx.check_cancelled()
                report = _merge_llm_audit_with_deterministic(report, llm_out, llm_model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("AdversarialArbiterAgent Stage 2 LLM audit skipped (%s) -> keeping Stage 1 audit.", exc)

        ctx.state.adversarial_audits.append(report)
        ctx.emit("adversarial_audit", report.model_dump(mode="json"), agent=self.name)
        return report
