"""Agent 3: StreetImageryVerifierAgent — Multi-angle Street Scout & contact-sheet triage."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import re
from dataclasses import dataclass
from typing import Any

import httpx
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, BaseAgent
from backend.prompts.verifier_prompt import (
    build_verifier_system_instruction,
    build_verifier_user_prompt,
)
from backend.providers.base import haversine_m
from backend.schemas.investigation import GeoCandidate, StreetPhoto, VisualVerificationResult
from backend.tools.aerial_verifier import verify_candidate_with_aerial_orthophoto
from backend.tools.crossview_osm import CameraCalibrationResult, CrossViewOsmMatch, match_ground_to_osm_bev
from backend.tools.image_utils import build_contact_sheet, extract_multi_angle_views
from backend.tools.local_vision_vpr import (
    LocalVisionCandidateInput,
    is_local_vision_available,
    rank_street_candidates_local,
)

logger = logging.getLogger(__name__)

MAX_STREET_VERIFY_UNCERTAINTY_M = 3500.0
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_INVARIANT_CLUE_CATEGORIES: frozenset[str] = frozenset(
    {
        "architecture",
        "building_fixture",
        "road_marking",
        "road_sign",
        "business_sign",
        "utility_pole",
        "bollard",
        "street_furniture",
        "drainage_curb",
        "landmark",
        "topography",
        "transit",
    }
)


class _RawContactSheetTriage(BaseModel):
    has_plausible_match: bool = False
    best_tile_numbers: list[int] = Field(default_factory=list)
    best_triage_score: int = Field(default=0, ge=0, le=100)
    brief_reason: str = ""


class _RawVisualComparison(BaseModel):
    best_photo_id: str | None = None
    visual_match_score: int = Field(default=0, ge=0, le=100)
    matches: list[str] = Field(default_factory=list)
    mismatches: list[str] = Field(default_factory=list)
    geometric_notes: str = ""


@dataclass
class _PreparedView:
    photo: StreetPhoto
    angle_tag: str
    jpeg_bytes: bytes
    local_inliers: int = 0
    local_score: int = 0
    is_panoramic_crop: bool = False

    @property
    def view_key(self) -> str:
        return f"{self.photo.id}::{self.angle_tag}"


def _is_wide_panorama(raw_bytes: bytes) -> bool:
    """Detect equirectangular / wide panoramic street photos by aspect ratio (w >= h * 1.7)."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            return h > 0 and float(w) >= float(h) * 1.7
    except Exception:
        return False


def _slice_street_views(
    raw_photo_bytes: bytes,
    *,
    photo: StreetPhoto,
    preferred_azimuth: float | None,
) -> tuple[list[tuple[str, bytes]], bool]:
    """
    Slice 360° panoramas AND wide panoramic street photos (w >= h * 1.7, even when
    `photo.is_panorama_360` is False) into 6 overlapping rectilinear views (22° overlap).
    """
    is_wide = _is_wide_panorama(raw_photo_bytes)
    if photo.is_panorama_360 or is_wide:
        views = extract_multi_angle_views(
            raw_photo_bytes,
            pano_heading_deg=photo.compass_angle_deg,
            preferred_azimuth_deg=preferred_azimuth,
            include_diagonals=True,
        )
        return views, (len(views) > 1 or is_wide)
    return [("direct", raw_photo_bytes)], False


def _extract_year(raw_date: str | None) -> int | None:
    if not raw_date:
        return None
    m = _YEAR_RE.search(str(raw_date))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _build_forensic_invariants(ctx: AgentContext) -> str | None:
    """Summarize permanent structural invariants, OCR strings, and causal scene context for Step B verification."""
    fr = ctx.state.forensic_report
    if fr is None:
        return None

    lines: list[str] = []
    geom_bits: list[str] = []
    if fr.environment_type and fr.environment_type != "unknown":
        geom_bits.append(f"env={fr.environment_type}")
    if fr.urban_scale and fr.urban_scale != "unknown":
        geom_bits.append(f"scale={fr.urban_scale}")
    if fr.driving_side and fr.driving_side != "unknown":
        geom_bits.append(f"driving={fr.driving_side}")
    if fr.road_azimuth_deg is not None:
        geom_bits.append(f"road_azimuth={fr.road_azimuth_deg:.0f}°")
    if fr.road_curve_ahead and fr.road_curve_ahead != "unknown":
        geom_bits.append(f"curve_ahead={fr.road_curve_ahead}")
    if fr.horizon_profile_shape:
        ang = f" ({fr.horizon_max_angle_deg:.1f}°)" if fr.horizon_max_angle_deg is not None else ""
        geom_bits.append(f"horizon={fr.horizon_profile_shape}{ang}")
    if geom_bits:
        lines.append("Scene geometry: " + " | ".join(geom_bits))

    if fr.ocr_strings:
        lines.append("Verified OCR strings: " + ", ".join(repr(s) for s in fr.ocr_strings[:10]))

    ordered_clues = sorted(
        fr.clues,
        key=lambda c: (1 if c.category in _INVARIANT_CLUE_CATEGORIES else 0, float(c.confidence)),
        reverse=True,
    )
    clue_lines: list[str] = []
    for clue in ordered_clues[:8]:
        ocr_bit = f" | OCR={clue.ocr_text!r}" if clue.ocr_text else ""
        clue_lines.append(f"- [{clue.category}] {clue.label}: {clue.description[:140]}{ocr_bit}")
    if clue_lines:
        lines.append("Top structural clues:\n" + "\n".join(clue_lines))

    if fr.causal_scene is not None:
        cs = fr.causal_scene
        cs_lines: list[str] = []
        if cs.camera_platform and cs.camera_platform != "unknown":
            cs_lines.append(f"camera_platform={cs.camera_platform}")
        if cs.photographer_position:
            cs_lines.append(f"vantage={cs.photographer_position.strip()[:140]}")
        if cs.how_and_why_construction:
            cs_lines.append(
                "construction=" + "; ".join(x.strip()[:110] for x in cs.how_and_why_construction[:3] if x.strip())
            )
        if cs.absent_expected_features:
            cs_lines.append(
                "absent_features=" + "; ".join(x.strip()[:90] for x in cs.absent_expected_features[:3] if x.strip())
            )
        if cs.causal_geo_constraints:
            cs_lines.append(
                "constraints=" + "; ".join(x.strip()[:100] for x in cs.causal_geo_constraints[:3] if x.strip())
            )
        if cs_lines:
            lines.append("Causal scene context: " + " | ".join(cs_lines))

    return "\n".join(lines) if lines else None


def _build_capture_date_gap_note(ctx: AgentContext, photos: list[StreetPhoto]) -> str | None:
    """Compare target EXIF datetime_original against candidate street photo capture dates."""
    target_dt = ctx.state.exif.datetime_original if ctx.state.exif is not None else None
    target_year = _extract_year(target_dt)
    photo_dates: list[tuple[str, str, int | None]] = []
    for p in photos:
        if p.captured_at and str(p.captured_at).strip():
            d_str = str(p.captured_at).strip()
            photo_dates.append((p.id, d_str, _extract_year(d_str)))

    if not target_dt and not photo_dates:
        return None

    if target_dt and photo_dates:
        parts: list[str] = []
        max_gap: int | None = None
        for pid, d_str, pyear in photo_dates[:4]:
            if target_year is not None and pyear is not None:
                gap = abs(target_year - pyear)
                max_gap = gap if max_gap is None else max(max_gap, gap)
                parts.append(f"{pid}: {d_str[:16]} (~{gap} yr gap)")
            else:
                parts.append(f"{pid}: {d_str[:16]}")
        guidance = (
            "Significant multi-year capture gap: expect possible shopfront rebranding, foliage, paint, or vehicle drift; "
            "verify strictly via permanent structural geometry."
            if (max_gap is not None and max_gap >= 2)
            else "Capture dates are close; both structural geometry and semi-permanent fixtures should align closely."
        )
        return f"Target EXIF date={target_dt} vs street photos [{'; '.join(parts)}]. {guidance}"

    if photo_dates:
        dates_str = ", ".join(f"{pid}={d[:16]}" for pid, d, _ in photo_dates[:4])
        return (
            f"Target photo has no EXIF capture timestamp; candidate street photo dates: {dates_str}. "
            "Account for possible multi-year or seasonal drift in signage, vehicles, and foliage."
        )

    return f"Target photo EXIF date={target_dt}; candidate street photo capture dates are unknown."


def _resolve_winning_view(
    best_photo_id: str | None,
    views: list[_PreparedView],
) -> _PreparedView:
    """Resolve Step B winning view strictly by unique `view_key` (`photo.id::angle_tag`), falling back to `photo.id`."""
    raw_id = (best_photo_id or "").strip()
    if raw_id:
        exact = next((v for v in views if v.view_key == raw_id), None)
        if exact is not None:
            return exact
        base_id = raw_id.split("::", 1)[0]
        by_photo = next((v for v in views if v.photo.id == raw_id or v.photo.id == base_id), None)
        if by_photo is not None:
            return by_photo
    return views[0]


class StreetImageryVerifierAgent(BaseAgent):
    """Geometrically compare the target image against Panoramax/Mapillary/Wikimedia photos (multi-angle + contact sheet)."""

    name = "StreetImageryVerifierAgent"

    async def run(self, ctx: AgentContext, candidates: list[GeoCandidate]) -> list[VisualVerificationResult]:
        ctx.check_cancelled()
        top_candidates = candidates[: min(3, ctx.state.config.max_candidates)]
        cycle = ctx.state.current_cycle

        preferred_azimuth = (
            ctx.state.forensic_report.estimated_camera_heading_deg
            if ctx.state.forensic_report is not None
            else None
        )
        if preferred_azimuth is None and ctx.state.exif is not None:
            preferred_azimuth = ctx.state.exif.gps_img_direction_deg

        active_provider_names = [p.name for p in ctx.imagery_aggregator.active_providers]
        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": f"Multi-angle Street Scout ({len(top_candidates)} candidates)",
                "model": ctx.state.active_reasoning_model,
                "thinking_level": ctx.state.config.thinking_level,
                "message": (
                    f"Parallel query ({', '.join(active_provider_names)}) within 50 m → 150 m + multi-angle triage."
                    if active_provider_names
                    else "No street-level provider active for this session (explicit satellite fallback)."
                ),
            },
            agent=self.name,
        )

        results: list[VisualVerificationResult] = []
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(18.0, connect=8.0),
            follow_redirects=True,
            headers={"User-Agent": ctx.http_user_agent},
        ) as http_client:
            for cand in top_candidates:
                ctx.check_cancelled()
                result = await self._verify_single_candidate(
                    ctx=ctx,
                    candidate=cand,
                    preferred_azimuth=preferred_azimuth,
                    http_client=http_client,
                    cycle=cycle,
                )
                ctx.state.verifications.append(result)
                results.append(result)
                ctx.emit("candidate_verified", result.model_dump(mode="json"), agent=self.name)
                # Early stop as soon as a candidate is visually confirmed (>= 80/100) to conserve Gemini quota
                if result.street_coverage_found and result.visual_match_score >= 80:
                    break

        return results

    async def _verify_single_candidate(
        self,
        *,
        ctx: AgentContext,
        candidate: GeoCandidate,
        preferred_azimuth: float | None,
        http_client: httpx.AsyncClient,
        cycle: int,
    ) -> VisualVerificationResult:
        # Anti-centroid safeguard: no point downloading photos 50 m from a city centroid (> 1.2 km)
        if candidate.uncertainty_radius_m > MAX_STREET_VERIFY_UNCERTAINTY_M:
            return VisualVerificationResult(
                candidate_id=candidate.id,
                cycle=cycle,
                street_coverage_found=False,
                search_radius_used_m=0,
                providers_queried=[],
                photos_inspected=[],
                best_photo=None,
                visual_match_score=0,
                satellite_fallback_note=(
                    f"Uncertainty radius too wide (±{candidate.uncertainty_radius_m:.0f} m — area centroid). "
                    "Street-level verification skipped to avoid false positives; district/street refinement required."
                ),
                model_used=ctx.state.active_reasoning_model,
            )

        if candidate.uncertainty_radius_m <= 400.0:
            primary_r = 65
            fallback_r = 220
        else:
            # Widen district-scale street search radius instead of starving it at 150 m
            widened_r = int(round(min(500.0, max(200.0, float(candidate.uncertainty_radius_m) * 0.25))))
            primary_r = widened_r
            fallback_r = min(650, max(widened_r + 150, int(round(widened_r * 1.4))))

        # Reuse Cycle 3 PyTorch VPR+LightGlue hits ONLY when tightly co-located (<= 35 m) AND geometrically strong (>= 20 inliers)
        local_geo_note = ""
        pre_views: list[_PreparedView] = []
        pre_photos: list[StreetPhoto] = []
        hunt_c3 = ctx.cycle3_local_hunt
        if hunt_c3 is not None and hunt_c3.mode == "street_vpr_lightglue" and hunt_c3.street_hits:
            nearby_hits = [
                h
                for h in hunt_c3.street_hits
                if haversine_m(candidate.lat, candidate.lng, h.photo.lat, h.photo.lng) <= 35.0
                and int(h.inliers) >= 20
            ]
            if nearby_hits:
                for hit in nearby_hits[:3]:
                    pre_photos.append(hit.photo)
                    pre_views.append(
                        _PreparedView(
                            photo=hit.photo,
                            angle_tag=hit.angle_tag,
                            jpeg_bytes=hit.view_bytes,
                            local_inliers=int(hit.inliers),
                            local_score=int(hit.composite_score),
                            is_panoramic_crop=bool(hit.photo.is_panorama_360 or hit.angle_tag != "direct"),
                        )
                    )
                top_h = nearby_hits[0]
                local_geo_note = (
                    f"[Local PyTorch · {top_h.vpr_backend} + {top_h.matcher_backend}] "
                    f"Local score {top_h.composite_score}/100 · {top_h.inliers} MAGSAC inliers "
                    f"(raw={top_h.raw_matches}, VPR={top_h.vpr_cosine:.3f})."
                )

        if pre_views:
            prepared_views = pre_views
            inspected_photos = pre_photos
            search_radius_used_m = int(hunt_c3.search_radius_m)
            providers_queried = list(hunt_c3.providers_queried) + ["local_pytorch_vpr"]
        else:
            outcome = await ctx.imagery_aggregator.search_best_photos(
                candidate.lat,
                candidate.lng,
                preferred_azimuth_deg=preferred_azimuth,
                primary_radius_m=primary_r,
                fallback_radius_m=fallback_r,
                max_results=6,
            )
            search_radius_used_m = outcome.radius_used_m
            providers_queried = list(outcome.providers_queried)

            if not outcome.photos:
                is_mocked_gw = (
                    getattr(ctx.gateway, "_injected_clients", None) is not None
                    or getattr(ctx.gateway, "_injected_paid_client", None) is not None
                    or getattr(ctx.gateway, "_openrouter_http_client", None) is not None
                )
                can_run_aerial = (
                    bool(outcome.providers_queried)
                    and candidate.uncertainty_radius_m <= 650.0
                    and not ctx.is_time_budget_low(reserve_s=10.0)
                )
                can_run_crossview = (
                    candidate.uncertainty_radius_m <= 650.0
                    and not is_mocked_gw
                    and not ctx.is_time_budget_low(reserve_s=10.0)
                )

                async def _safe_aerial() -> tuple[StreetPhoto | None, int, list[str], list[str], str, str] | None:
                    if not can_run_aerial:
                        return None
                    try:
                        return await verify_candidate_with_aerial_orthophoto(
                            ctx=ctx,
                            candidate=candidate,
                            http_client=http_client,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as aerial_exc:
                        logger.warning("Aerial orthophoto verification failed (%s): %s", candidate.id, aerial_exc)
                        return None

                async def _safe_crossview() -> tuple[CameraCalibrationResult, list[CrossViewOsmMatch]] | None:
                    if not can_run_crossview:
                        return None
                    try:
                        fr = ctx.state.forensic_report
                        road_az = fr.road_azimuth_deg if fr is not None else None
                        if road_az is None:
                            road_az = preferred_azimuth
                        road_curve = fr.road_curve_ahead if fr is not None else "unknown"
                        cv_radius = min(350.0, max(150.0, float(candidate.uncertainty_radius_m)))
                        return await asyncio.wait_for(
                            match_ground_to_osm_bev(
                                ctx.gemini_image_bytes,
                                center_lat=candidate.lat,
                                center_lng=candidate.lng,
                                search_radius_m=cv_radius,
                                exif=ctx.state.exif,
                                road_azimuth_deg=road_az,
                                road_curve_ahead=road_curve,
                                max_results=3,
                                user_agent=ctx.http_user_agent,
                            ),
                            timeout=12.0,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as cv_exc:
                        logger.warning("Cross-View Ground-to-OSM BEV fallback failed (%s): %s", candidate.id, cv_exc)
                        return None

                aerial_res, cv_res = await asyncio.gather(_safe_aerial(), _safe_crossview())
                ctx.check_cancelled()

                fallback_providers = list(outcome.providers_queried)
                crossview_osm_score: int | None = None
                crossview_osm_notes: str | None = None
                camera_calibration: dict[str, Any] | None = None
                cv_calibrated_score = 0
                cv_matches_list: list[str] = []
                cv_mismatches_list: list[str] = []

                if cv_res is not None:
                    calib, cv_hits = cv_res
                    camera_calibration = calib.to_dict()
                    if "crossview_osm" not in fallback_providers:
                        fallback_providers.append("crossview_osm")
                    if cv_hits:
                        top_cv = cv_hits[0]
                        crossview_osm_score = int(max(0, min(100, top_cv.bev_score)))
                        cv_calibrated_score = min(78, crossview_osm_score)
                        crossview_osm_notes = (
                            f"Ground-to-OSM BEV ({top_cv.backend}, calib={calib.method}): "
                            f"best pose '{top_cv.label}' at ({top_cv.lat:.6f}, {top_cv.lng:.6f}), "
                            f"heading={top_cv.heading_deg:.0f}°, dist={top_cv.distance_from_center_m:.0f}m, "
                            f"bev_score={top_cv.bev_score}/100, road_align={top_cv.road_alignment:.2f}, "
                            f"bldg_align={top_cv.building_alignment:.2f}, junction_match={top_cv.intersection_match}."
                        )
                        if top_cv.bev_score >= 55:
                            cv_matches_list.append(
                                f"Ground-to-OSM BEV alignment ({top_cv.bev_score}/100) on {top_cv.label}: "
                                f"road={top_cv.road_alignment:.2f}, buildings={top_cv.building_alignment:.2f}, "
                                f"junction_match={top_cv.intersection_match}"
                            )
                        else:
                            cv_mismatches_list.append(
                                f"Low Ground-to-OSM BEV agreement ({top_cv.bev_score}/100): "
                                f"road={top_cv.road_alignment:.2f}, buildings={top_cv.building_alignment:.2f}"
                            )
                    else:
                        crossview_osm_notes = (
                            f"Camera calibrated ({calib.method}, HFOV={calib.fov_h_deg:.1f}°), "
                            "but no OSM road/building BEV pose scored inside search radius."
                        )

                if aerial_res is not None and aerial_res[0] is not None:
                    (
                        aerial_photo,
                        aerial_score,
                        aerial_matches,
                        aerial_mismatches,
                        aerial_notes,
                        aerial_model,
                    ) = aerial_res
                    if "esri_aerial" not in fallback_providers:
                        fallback_providers.append("esri_aerial")
                    combined_score = aerial_score
                    combined_matches = list(aerial_matches)
                    combined_mismatches = list(aerial_mismatches)
                    combined_notes = aerial_notes
                    if crossview_osm_notes:
                        combined_notes = f"{combined_notes} {crossview_osm_notes}".strip()
                    if crossview_osm_score is not None:
                        # Cross-View OSM BEV measures generic road/building layout geometry only — it must
                        # NEVER override a weak Gemini HD aerial visual score (e.g. 34/85 -> 78/100)!
                        if aerial_score < 45:
                            if crossview_osm_score >= 70:
                                combined_score = min(52, aerial_score + 12)
                                combined_matches.extend(cv_matches_list)
                                combined_mismatches.extend(cv_mismatches_list)
                        elif cv_calibrated_score > aerial_score:
                            combined_score = min(72, aerial_score + 8, cv_calibrated_score)
                            combined_matches.extend(cv_matches_list)
                            combined_mismatches.extend(cv_mismatches_list)
                        elif crossview_osm_score >= 65:
                            combined_matches.extend(cv_matches_list)
                    return VisualVerificationResult(
                        candidate_id=candidate.id,
                        cycle=cycle,
                        street_coverage_found=False,
                        search_radius_used_m=outcome.radius_used_m,
                        providers_queried=fallback_providers,
                        photos_inspected=[aerial_photo],
                        best_photo=aerial_photo,
                        visual_match_score=combined_score,
                        matches=combined_matches,
                        mismatches=combined_mismatches,
                        geometric_notes=combined_notes,
                        satellite_fallback_note=(
                            f"No free ground-level photo within {outcome.radius_used_m} m — HD aerial "
                            f"orthophoto verification performed by Gemini ({aerial_score}/85)"
                            + (
                                f" + Cross-View OSM BEV ({crossview_osm_score}/100)."
                                if crossview_osm_score is not None
                                else "."
                            )
                        ),
                        crossview_osm_score=crossview_osm_score,
                        crossview_osm_notes=crossview_osm_notes,
                        camera_calibration=camera_calibration,
                        model_used=aerial_model,
                    )

                if crossview_osm_score is not None:
                    bev_only_cap = min(58, cv_calibrated_score)
                    return VisualVerificationResult(
                        candidate_id=candidate.id,
                        cycle=cycle,
                        street_coverage_found=False,
                        search_radius_used_m=outcome.radius_used_m,
                        providers_queried=fallback_providers,
                        photos_inspected=[],
                        best_photo=None,
                        visual_match_score=bev_only_cap,
                        matches=cv_matches_list,
                        mismatches=cv_mismatches_list,
                        geometric_notes=crossview_osm_notes or "",
                        satellite_fallback_note=(
                            f"No free ground-level photo within {outcome.radius_used_m} m — Cross-View "
                            f"Ground-to-OSM BEV verification performed ({crossview_osm_score}/100, non-street cap <= 58)."
                        ),
                        crossview_osm_score=crossview_osm_score,
                        crossview_osm_notes=crossview_osm_notes,
                        camera_calibration=camera_calibration,
                        model_used=ctx.state.active_reasoning_model,
                    )

                note = (
                    "No street-level imagery provider enabled. Satellite view recommended for manual verification."
                    if not outcome.providers_queried
                    else f"No street-level photo found within {outcome.radius_used_m} m across "
                    f"{', '.join(outcome.providers_queried)}. Explicit fallback to area satellite view."
                )
                return VisualVerificationResult(
                    candidate_id=candidate.id,
                    cycle=cycle,
                    street_coverage_found=False,
                    search_radius_used_m=outcome.radius_used_m,
                    providers_queried=fallback_providers,
                    photos_inspected=[],
                    best_photo=None,
                    visual_match_score=0,
                    matches=[],
                    mismatches=[],
                    geometric_notes=crossview_osm_notes or "",
                    satellite_fallback_note=note,
                    crossview_osm_score=crossview_osm_score,
                    crossview_osm_notes=crossview_osm_notes,
                    camera_calibration=camera_calibration,
                    model_used=ctx.state.active_reasoning_model,
                )

            # Actual download + 6-view overlapping rectilinear cropping for 360° AND wide panoramas (w >= 1.7*h)
            prepared_views = []
            inspected_photos = []
            for photo in outcome.photos:
                ctx.check_cancelled()
                try:
                    resp = await http_client.get(photo.image_url)
                    resp.raise_for_status()
                    raw_photo_bytes = resp.content
                    if not raw_photo_bytes or len(raw_photo_bytes) < 512:
                        continue

                    media_type = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
                    if not media_type.startswith("image/"):
                        continue

                    angle_views, is_pano_sliced = _slice_street_views(
                        raw_photo_bytes,
                        photo=photo,
                        preferred_azimuth=preferred_azimuth,
                    )

                    # Register the first representative view in the secure proxy under its internal ID
                    if ctx.session_store is not None:
                        photo.proxy_url = ctx.session_store.register_photo(
                            ctx.state.investigation_id,
                            photo.id,
                            angle_views[0][1],
                            media_type="image/jpeg" if is_pano_sliced else media_type,
                        )
                    inspected_photos.append(photo)
                    for tag, view_bytes in angle_views:
                        if len(prepared_views) < 24:
                            prepared_views.append(
                                _PreparedView(
                                    photo=photo,
                                    angle_tag=tag,
                                    jpeg_bytes=view_bytes,
                                    is_panoramic_crop=is_pano_sliced,
                                )
                            )
                except Exception as exc:
                    logger.warning("Failed to download photo %s (%s): %s", photo.id, photo.provider, exc)

            if not prepared_views:
                return VisualVerificationResult(
                    candidate_id=candidate.id,
                    cycle=cycle,
                    street_coverage_found=False,
                    search_radius_used_m=search_radius_used_m,
                    providers_queried=providers_queried,
                    photos_inspected=[],
                    best_photo=None,
                    visual_match_score=0,
                    satellite_fallback_note=(
                        "Street-level metadata exists but remote images were unreachable. "
                        "Falling back to satellite view."
                    ),
                    model_used=ctx.state.active_reasoning_model,
                )

            # Local PyTorch MegaLoc + XFeat/ALIKED LightGlue pre-ranking (0 API calls) on up to 24 multi-angle views
            if is_local_vision_available() and len(prepared_views) >= 2 and not ctx.is_time_budget_low(reserve_s=10.0):
                try:
                    lv_inputs = [
                        LocalVisionCandidateInput(
                            item_id=str(idx),
                            jpeg_bytes=v.jpeg_bytes,
                            angle_tag=v.angle_tag,
                        )
                        for idx, v in enumerate(prepared_views)
                    ]
                    lv_exact_extras = [
                        ex.gemini_bytes
                        for ex in ctx.additional_images
                        if ex.item.proximity == "exact_spot"
                    ]
                    lv_matches = await rank_street_candidates_local(
                        ctx.gemini_image_bytes,
                        lv_inputs,
                        extra_query_images=lv_exact_extras,
                        top_k_lightglue=min(12, len(lv_inputs)),
                        top_k_return=min(6, len(lv_inputs)),
                        deadline_monotonic=ctx.sub_deadline(9.0, reserve_s=8.0),
                    )
                    if lv_matches:
                        reordered: list[_PreparedView] = []
                        for m in lv_matches:
                            pv = prepared_views[int(m.item_id)]
                            pv.local_inliers = int(m.inliers)
                            pv.local_score = int(m.composite_score)
                            reordered.append(pv)
                        prepared_views = reordered[:6]
                        best_lv = lv_matches[0]
                        local_geo_note = (
                            f"[Local PyTorch · {best_lv.vpr_backend} + {best_lv.matcher_backend}] "
                            f"Local score {best_lv.composite_score}/100 · {best_lv.inliers} MAGSAC inliers "
                            f"(VPR={best_lv.vpr_cosine:.3f})."
                        )
                        if "local_pytorch_vpr" not in providers_queried:
                            providers_queried.append("local_pytorch_vpr")
                except Exception as lv_exc:
                    logger.debug("Local PyTorch pre-ranking skipped: %s", lv_exc)

            # Without local pre-ranking, keep up to 6 balanced views (1 per photo first, then secondary angles)
            if len(prepared_views) > 6:
                by_photo: dict[str, list[_PreparedView]] = {}
                for pv in prepared_views:
                    by_photo.setdefault(pv.photo.id, []).append(pv)
                balanced: list[_PreparedView] = []
                rnd = 0
                while len(balanced) < 6:
                    moved = False
                    for pv_list in by_photo.values():
                        if rnd < len(pv_list):
                            balanced.append(pv_list[rnd])
                            moved = True
                            if len(balanced) >= 6:
                                break
                    if not moved:
                        break
                    rnd += 1
                prepared_views = balanced

        # Step A (Contact-Sheet Triage) only when we have >= 5 multi-angle views (otherwise 1 direct call suffices)
        # P1-10: NEVER discard any view with local PyTorch LightGlue inliers >= 18 during flash-lite triage!
        protected_views = sorted(
            [v for v in prepared_views if v.local_inliers >= 18],
            key=lambda v: (v.local_inliers, v.local_score),
            reverse=True,
        )
        selected_views = prepared_views
        if len(prepared_views) >= 5:
            tiles = [(f"{v.photo.provider}:{v.angle_tag}", v.jpeg_bytes) for v in prepared_views]
            sheet_bytes = build_contact_sheet(tiles)
            triage_prompt = (
                "IMAGE #0 = target photo to geolocate. IMAGE #1 = contact sheet of "
                f"{len(tiles)} numbered street-level views (#1 to #{len(tiles)}) around {candidate.name}.\n"
                "Quickly indicate whether AT LEAST ONE tile plausibly shows the same facade/street (architecture, "
                "balconies, storefronts, roadway width). Return the 1-indexed numbers of the 1 to 2 best tiles."
            )
            # Track 3: coarse contact-sheet pre-triage uses `role="fast"` to reserve strong-model quota
            # exclusively for Step B (high-precision final geometric comparison).
            triage, triage_model = await ctx.gateway.generate_structured(
                contents=[
                    types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg"),
                    types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg"),
                    triage_prompt,
                ],
                response_schema=_RawContactSheetTriage,
                config=ctx.state.config,
                role="fast",
                system_instruction=(
                    "You are a strict GEOINT visual screener. Ruthlessly reject mismatched streets. "
                    "Write `brief_reason` in clear, concise English."
                ),
                thinking_level="low",
                api_keys=ctx.api_keys,
                paid_api_key=ctx.paid_api_key,
                openrouter_api_keys=ctx.openrouter_api_keys,
                timeout_override_s=ctx.call_timeout_seconds(floor_s=10.0, ceiling_s=28.0, reserve_s=10.0),
                deadline_monotonic=ctx.sub_deadline(28.0, reserve_s=10.0, libre_max_s=35.0),
                on_model_switch=None,
            )
            ctx.check_cancelled()

            if not triage.has_plausible_match and triage.best_triage_score < 25 and not protected_views:
                return VisualVerificationResult(
                    candidate_id=candidate.id,
                    cycle=cycle,
                    street_coverage_found=True,
                    search_radius_used_m=search_radius_used_m,
                    providers_queried=providers_queried,
                    photos_inspected=inspected_photos,
                    best_photo=inspected_photos[0],
                    visual_match_score=triage.best_triage_score,
                    matches=[],
                    mismatches=[triage.brief_reason or "None of the multi-angle views match the target facade."],
                    geometric_notes=(
                        f"{local_geo_note} Fast rejection via contact-sheet triage ({len(tiles)} views inspected in 1 call)."
                    ).strip(),
                    model_used=triage_model,
                )

            picked = [
                prepared_views[n - 1]
                for n in triage.best_tile_numbers
                if isinstance(n, int) and 1 <= n <= len(prepared_views)
            ][:2]
            merged_views: list[_PreparedView] = []
            seen_keys: set[str] = set()
            for pv in protected_views:
                if pv.view_key not in seen_keys:
                    seen_keys.add(pv.view_key)
                    merged_views.append(pv)
            for pv in picked:
                if pv.view_key not in seen_keys:
                    seen_keys.add(pv.view_key)
                    merged_views.append(pv)
            if merged_views:
                selected_views = merged_views

        # Step B: High-precision geometric comparison with strict 1:1 `view_key` metadata alignment
        views_to_send = selected_views[: max(3, len(protected_views))]
        exact_spot_extras = [ex for ex in ctx.additional_images if ex.item.proximity == "exact_spot"]
        contents: list[object] = [
            types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg"),
            *(types.Part.from_bytes(data=ex.gemini_bytes, mime_type="image/jpeg") for ex in exact_spot_extras[:2]),
        ]
        # Build 1:1 metadata records keyed by unique `view_key = f"{photo.id}::{angle_tag}"`
        view_metadata_photos: list[StreetPhoto] = []
        for view in views_to_send:
            contents.append(types.Part.from_bytes(data=view.jpeg_bytes, mime_type="image/jpeg"))
            view_metadata_photos.append(view.photo.model_copy(update={"id": view.view_key}))

        forensic_invariants = _build_forensic_invariants(ctx)
        capture_date_gap_note = _build_capture_date_gap_note(ctx, [v.photo for v in views_to_send])
        prompt_txt = build_verifier_user_prompt(
            candidate,
            view_metadata_photos,
            forensic_invariants=forensic_invariants,
            capture_date_gap_note=capture_date_gap_note,
        )
        if exact_spot_extras:
            prompt_txt += (
                f"\nNote: {len(exact_spot_extras[:2])} additional view(s) taken AT THE EXACT SAME SPOT "
                "(<= 30 m) are attached right after target image #0 before the candidate street photos.\n"
            )
        prompt_txt += (
            "\nImportant: return the exact view identifier (`id` shown in brackets, e.g. `photo_id::angle_tag`) "
            "in `best_photo_id` so the exact winning camera angle is preserved.\n"
        )
        if local_geo_note:
            prompt_txt += f"\nPrecomputed local PyTorch telemetry: {local_geo_note}\n"
        contents.append(prompt_txt)

        comparison, model_used = await ctx.gateway.generate_structured(
            contents=contents,
            response_schema=_RawVisualComparison,
            config=ctx.state.config,
            role="reasoning",
            system_instruction=build_verifier_system_instruction(),
            thinking_level=ctx.effective_thinking(ctx.state.config.thinking_level),
            api_keys=ctx.api_keys,
            paid_api_key=ctx.paid_api_key,
            openrouter_api_keys=ctx.openrouter_api_keys,
            timeout_override_s=ctx.call_timeout_seconds(
                floor_s=15.0,
                ceiling_s=60.0 if ctx.deadline_monotonic is None else 36.0,
                reserve_s=5.0,
            ),
            deadline_monotonic=ctx.sub_deadline(40.0, reserve_s=5.0),
            handoff_context=ctx.build_handoff_context(),
            on_model_switch=ctx.make_model_switch_callback(self.name),
        )
        ctx.check_cancelled()

        winning_view = _resolve_winning_view(comparison.best_photo_id, views_to_send)
        best_photo = winning_view.photo
        # Update proxy with the exact winning rectilinear angle if sliced from a 360° or wide panorama
        if ctx.session_store is not None and (best_photo.is_panorama_360 or winning_view.is_panoramic_crop):
            best_photo.proxy_url = ctx.session_store.register_photo(
                ctx.state.investigation_id,
                best_photo.id,
                winning_view.jpeg_bytes,
                media_type="image/jpeg",
            )

        merged_notes = " ".join(p for p in (local_geo_note, comparison.geometric_notes.strip()) if p).strip()
        final_score = comparison.visual_match_score
        final_matches = [m.strip() for m in comparison.matches if m.strip()]
        final_mismatches = [m.strip() for m in comparison.mismatches if m.strip()]

        # Anti-hallucination clamp: if Step B degraded to a lightweight/fast model (e.g. flash-lite under 503)
        # AND local PyTorch VPR+LightGlue ran with near-zero geometric support (<10 inliers & local_score<35),
        # NEVER allow a generic-boulevard false positive (>=80) to masquerade as a locked street confirmation!
        is_fast_fallback_model = bool(model_used and "lite" in model_used.lower())
        if (
            is_fast_fallback_model
            and final_score >= 75
            and local_geo_note
            and winning_view.local_inliers < 10
            and winning_view.local_score < 35
        ):
            raw_claimed = final_score
            final_score = min(final_score, 62)
            final_mismatches.append(
                f"Downgraded from {raw_claimed}/100 to {final_score}/100: fast-tier fallback visual claim "
                f"lacked local PyTorch geometric support ({winning_view.local_inliers} MAGSAC inliers, "
                f"local VPR score={winning_view.local_score}/100)."
            )

        # Automatic balanced sequence walk (±35 m & ±90 m along the street) for promising leads (45..79):
        # check whether the exact building sits 1-3 facades further down the same street in either direction!
        if (
            45 <= final_score < 80
            and best_photo is not None
            and ctx.imagery_aggregator.active_providers
            and not ctx.is_time_budget_low(reserve_s=18.0)
        ):
            walk_result = await self._sequence_walk_refinement(
                ctx=ctx,
                candidate=candidate,
                anchor_photo=best_photo,
                already_seen_ids={p.id for p in inspected_photos},
                preferred_azimuth=preferred_azimuth,
                http_client=http_client,
                baseline_score=final_score,
            )
            if walk_result is not None:
                w_photo, w_score, w_matches, w_mismatches, w_notes, w_model, w_extra_photos = walk_result
                if w_score > final_score:
                    best_photo = w_photo
                    final_score = w_score
                    final_matches = w_matches
                    final_mismatches = w_mismatches
                    merged_notes = f"{merged_notes} [Sequence walk ±35m/±90m → {w_score}/100] {w_notes}".strip()
                    model_used = w_model
                    inspected_photos.extend(w_extra_photos)

        return VisualVerificationResult(
            candidate_id=candidate.id,
            cycle=cycle,
            street_coverage_found=True,
            search_radius_used_m=search_radius_used_m,
            providers_queried=providers_queried,
            photos_inspected=inspected_photos,
            best_photo=best_photo,
            visual_match_score=final_score,
            matches=final_matches,
            mismatches=final_mismatches,
            geometric_notes=merged_notes,
            satellite_fallback_note=None,
            model_used=model_used,
        )

    async def _sequence_walk_refinement(
        self,
        *,
        ctx: AgentContext,
        candidate: GeoCandidate,
        anchor_photo: StreetPhoto,
        already_seen_ids: set[str],
        preferred_azimuth: float | None,
        http_client: httpx.AsyncClient,
        baseline_score: int,
    ) -> tuple[StreetPhoto, int, list[str], list[str], str, str, list[StreetPhoto]] | None:
        """
        Explore BOTH directions (+35m, -35m, +90m, -90m) along the street axis around a partial lead
        (45..79) in balanced order (at most 2 photos per direction) so +90m can never starve -90m.
        """
        axis_deg = (
            anchor_photo.compass_angle_deg
            if anchor_photo.compass_angle_deg is not None
            else (preferred_azimuth if preferred_azimuth is not None else 0.0)
        )
        cos_lat = max(0.15, math.cos(math.radians(anchor_photo.lat)))
        seen = set(already_seen_ids)
        pos_photos: list[StreetPhoto] = []
        neg_photos: list[StreetPhoto] = []
        max_per_direction = 2

        for signed_step_m in (+35.0, -35.0, +90.0, -90.0):
            bucket = pos_photos if signed_step_m > 0.0 else neg_photos
            if len(bucket) >= max_per_direction:
                continue
            rad = math.radians(axis_deg)
            dlat = (signed_step_m * math.cos(rad)) / 111320.0
            dlng = (signed_step_m * math.sin(rad)) / (111320.0 * cos_lat)
            probe_lat = anchor_photo.lat + dlat
            probe_lng = anchor_photo.lng + dlng
            try:
                out = await ctx.imagery_aggregator.search_best_photos(
                    probe_lat,
                    probe_lng,
                    preferred_azimuth_deg=preferred_azimuth,
                    primary_radius_m=45 if abs(signed_step_m) <= 50.0 else 75,
                    fallback_radius_m=90 if abs(signed_step_m) <= 50.0 else 130,
                    max_results=3,
                )
            except Exception as walk_exc:
                logger.debug("Sequence walk probe (%+.0fm) failed: %s", signed_step_m, walk_exc)
                continue
            for p in out.photos:
                if p.id not in seen:
                    seen.add(p.id)
                    bucket.append(p)
                    if len(bucket) >= max_per_direction:
                        break

        # Interleave + and - directions so both sides of the street are compared fairly
        new_photos: list[StreetPhoto] = []
        for idx in range(max_per_direction):
            if idx < len(pos_photos):
                new_photos.append(pos_photos[idx])
            if idx < len(neg_photos):
                new_photos.append(neg_photos[idx])

        if not new_photos:
            return None

        walk_views: list[_PreparedView] = []
        downloaded_photos: list[StreetPhoto] = []
        for photo in new_photos[:4]:
            try:
                resp = await http_client.get(photo.image_url)
                if resp.status_code != 200 or len(resp.content) < 512:
                    continue
                ctype = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
                if not ctype.startswith("image/"):
                    continue
                raw = resp.content
                views, is_pano_sliced = _slice_street_views(
                    raw,
                    photo=photo,
                    preferred_azimuth=preferred_azimuth,
                )
                views = views[:2]
                if ctx.session_store is not None and views:
                    photo.proxy_url = ctx.session_store.register_photo(
                        ctx.state.investigation_id,
                        photo.id,
                        views[0][1],
                        media_type="image/jpeg",
                    )
                downloaded_photos.append(photo)
                for tag, vbytes in views:
                    walk_views.append(
                        _PreparedView(
                            photo=photo,
                            angle_tag=tag,
                            jpeg_bytes=vbytes,
                            is_panoramic_crop=is_pano_sliced,
                        )
                    )
            except Exception as dl_exc:
                logger.debug("Sequence walk photo download failed (%s): %s", photo.id, dl_exc)
                continue

        if not walk_views:
            return None

        # Balance views across downloaded photos (1 primary view per photo first, up to 4 views total)
        by_walk_photo: dict[str, list[_PreparedView]] = {}
        for wv in walk_views:
            by_walk_photo.setdefault(wv.photo.id, []).append(wv)
        views_to_send: list[_PreparedView] = []
        rnd = 0
        while len(views_to_send) < 4:
            moved = False
            for pv_list in by_walk_photo.values():
                if rnd < len(pv_list):
                    views_to_send.append(pv_list[rnd])
                    moved = True
                    if len(views_to_send) >= 4:
                        break
            if not moved:
                break
            rnd += 1

        contents: list[object] = [types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg")]
        walk_meta_photos: list[StreetPhoto] = []
        for v in views_to_send:
            contents.append(types.Part.from_bytes(data=v.jpeg_bytes, mime_type="image/jpeg"))
            walk_meta_photos.append(v.photo.model_copy(update={"id": v.view_key}))

        forensic_invariants = _build_forensic_invariants(ctx)
        capture_date_gap_note = _build_capture_date_gap_note(ctx, [v.photo for v in views_to_send])
        contents.append(
            build_verifier_user_prompt(
                candidate,
                walk_meta_photos,
                forensic_invariants=forensic_invariants,
                capture_date_gap_note=capture_date_gap_note,
            )
            + f"\nNote: balanced ±35 m / ±90 m sequence walk along the street (previous score: {baseline_score}/100). "
            "Check whether any of these adjacent views matches the target facade even more closely, and return the "
            "exact `[id=...]` view key in `best_photo_id`."
        )
        try:
            comp, m_used = await ctx.gateway.generate_structured(
                contents=contents,
                response_schema=_RawVisualComparison,
                config=ctx.state.config,
                role="reasoning",
                system_instruction=build_verifier_system_instruction(),
                thinking_level=ctx.effective_thinking(ctx.state.config.thinking_level, minimum="low"),
                api_keys=ctx.api_keys,
                paid_api_key=ctx.paid_api_key,
                openrouter_api_keys=ctx.openrouter_api_keys,
                timeout_override_s=ctx.call_timeout_seconds(floor_s=12.0, ceiling_s=30.0, reserve_s=5.0),
                deadline_monotonic=ctx.sub_deadline(30.0, reserve_s=5.0),
                on_model_switch=None,
            )
        except Exception as walk_cmp_exc:
            logger.warning("Sequence walk visual comparison failed (%s): %s", candidate.id, walk_cmp_exc)
            return None

        winning_walk = _resolve_winning_view(comp.best_photo_id, views_to_send)
        best_p = winning_walk.photo
        if ctx.session_store is not None and (best_p.is_panorama_360 or winning_walk.is_panoramic_crop):
            best_p.proxy_url = ctx.session_store.register_photo(
                ctx.state.investigation_id,
                best_p.id,
                winning_walk.jpeg_bytes,
                media_type="image/jpeg",
            )
        return (
            best_p,
            comp.visual_match_score,
            [m.strip() for m in comp.matches if m.strip()],
            [m.strip() for m in comp.mismatches if m.strip()],
            comp.geometric_notes.strip(),
            m_used,
            downloaded_photos,
        )
