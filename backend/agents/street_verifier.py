"""Agent 3: StreetImageryVerifierAgent — Multi-angle Street Scout & contact-sheet triage."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import httpx
from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, BaseAgent
from backend.prompts.verifier_prompt import (
    build_verifier_system_instruction,
    build_verifier_user_prompt,
)
from backend.providers.base import haversine_m
from backend.schemas.investigation import GeoCandidate, StreetPhoto, VisualVerificationResult
from backend.tools.aerial_verifier import verify_candidate_with_aerial_orthophoto
from backend.tools.image_utils import build_contact_sheet, extract_multi_angle_views
from backend.tools.local_vision_vpr import (
    LocalVisionCandidateInput,
    is_local_vision_available,
    rank_street_candidates_local,
)

logger = logging.getLogger(__name__)

MAX_STREET_VERIFY_UNCERTAINTY_M = 3500.0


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

        primary_r = 65 if candidate.uncertainty_radius_m <= 400 else 150
        fallback_r = 220 if candidate.uncertainty_radius_m <= 400 else 350

        # Directly reuse views already downloaded and verified by PyTorch (VPR + LightGlue) in Cycle 3!
        local_geo_note = ""
        pre_views: list[_PreparedView] = []
        pre_photos: list[StreetPhoto] = []
        hunt_c3 = ctx.cycle3_local_hunt
        if hunt_c3 is not None and hunt_c3.mode == "street_vpr_lightglue" and hunt_c3.street_hits:
            nearby_hits = [
                h
                for h in hunt_c3.street_hits
                if haversine_m(candidate.lat, candidate.lng, h.photo.lat, h.photo.lng) <= 95.0
            ]
            if nearby_hits:
                for hit in nearby_hits[:3]:
                    pre_photos.append(hit.photo)
                    pre_views.append(_PreparedView(photo=hit.photo, angle_tag=hit.angle_tag, jpeg_bytes=hit.view_bytes))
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
                # Track 1: If no free street-level photo exists and the candidate is precise enough (<= 650 m),
                # assemble a centered Esri Zoom 18/19 satellite orthophoto and verify top-down geometry with Gemini!
                if (
                    outcome.providers_queried
                    and candidate.uncertainty_radius_m <= 650.0
                    and not ctx.is_time_budget_low(reserve_s=10.0)
                ):
                    try:
                        (
                            aerial_photo,
                            aerial_score,
                            aerial_matches,
                            aerial_mismatches,
                            aerial_notes,
                            aerial_model,
                        ) = await verify_candidate_with_aerial_orthophoto(
                            ctx=ctx,
                            candidate=candidate,
                            http_client=http_client,
                        )
                        if aerial_photo is not None:
                            return VisualVerificationResult(
                                candidate_id=candidate.id,
                                cycle=cycle,
                                street_coverage_found=False,
                                search_radius_used_m=outcome.radius_used_m,
                                providers_queried=[*outcome.providers_queried, "esri_aerial"],
                                photos_inspected=[aerial_photo],
                                best_photo=aerial_photo,
                                visual_match_score=aerial_score,
                                matches=aerial_matches,
                                mismatches=aerial_mismatches,
                                geometric_notes=aerial_notes,
                                satellite_fallback_note=(
                                    f"No free ground-level photo within {outcome.radius_used_m} m — HD aerial "
                                    f"orthophoto verification performed by Gemini ({aerial_score}/85)."
                                ),
                                model_used=aerial_model,
                            )
                    except Exception as aerial_exc:
                        logger.warning("Aerial orthophoto verification failed (%s): %s", candidate.id, aerial_exc)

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
                    providers_queried=outcome.providers_queried,
                    photos_inspected=[],
                    best_photo=None,
                    visual_match_score=0,
                    matches=[],
                    mismatches=[],
                    geometric_notes="",
                    satellite_fallback_note=note,
                    model_used=ctx.state.active_reasoning_model,
                )

            # Actual download + left/right multi-angle cropping for 360° panoramas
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

                    angle_views = (
                        extract_multi_angle_views(
                            raw_photo_bytes,
                            pano_heading_deg=photo.compass_angle_deg,
                            preferred_azimuth_deg=preferred_azimuth,
                        )
                        if photo.is_panorama_360
                        else [("direct", raw_photo_bytes)]
                    )

                    # Register the first representative view in the secure proxy under its internal ID
                    if ctx.session_store is not None:
                        photo.proxy_url = ctx.session_store.register_photo(
                            ctx.state.investigation_id,
                            photo.id,
                            angle_views[0][1],
                            media_type="image/jpeg" if photo.is_panorama_360 else media_type,
                        )
                    inspected_photos.append(photo)
                    for tag, view_bytes in angle_views:
                        if len(prepared_views) < 16:
                            prepared_views.append(_PreparedView(photo=photo, angle_tag=tag, jpeg_bytes=view_bytes))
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

            # Local PyTorch MegaLoc + XFeat/ALIKED LightGlue pre-ranking (0 API calls) on up to 16 multi-angle views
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
                        top_k_lightglue=min(10, len(lv_inputs)),
                        top_k_return=min(6, len(lv_inputs)),
                        deadline_monotonic=ctx.sub_deadline(9.0, reserve_s=8.0),
                    )
                    if lv_matches:
                        reordered = [prepared_views[int(m.item_id)] for m in lv_matches]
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

            if not triage.has_plausible_match and triage.best_triage_score < 25:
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
            if picked:
                selected_views = picked

        # Step B: High-precision geometric comparison on the 1-2 best shortlisted views
        dedup_photos: list[StreetPhoto] = []
        exact_spot_extras = [ex for ex in ctx.additional_images if ex.item.proximity == "exact_spot"]
        contents: list[object] = [
            types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg"),
            *(types.Part.from_bytes(data=ex.gemini_bytes, mime_type="image/jpeg") for ex in exact_spot_extras[:2]),
        ]
        for view in selected_views[:3]:
            contents.append(types.Part.from_bytes(data=view.jpeg_bytes, mime_type="image/jpeg"))
            if view.photo.id not in {p.id for p in dedup_photos}:
                dedup_photos.append(view.photo)
        prompt_txt = build_verifier_user_prompt(candidate, dedup_photos)
        if exact_spot_extras:
            prompt_txt += (
                f"\nNote: {len(exact_spot_extras[:2])} additional view(s) taken AT THE EXACT SAME SPOT "
                "(<= 30 m) are attached right after target image #0 before the candidate street photos.\n"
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

        best_photo = next(
            (p for p in dedup_photos if p.id == comparison.best_photo_id),
            dedup_photos[0],
        )
        # Update proxy with the exact winning angle if the photo was a 360° panorama
        if ctx.session_store is not None:
            winning_view = next((v for v in selected_views if v.photo.id == best_photo.id), None)
            if winning_view is not None and best_photo.is_panorama_360:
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

        # Automatic sequence walk (±90 m along the street) for promising leads (45..79):
        # check whether the exact building sits 2-3 facades further down the same street!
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
                    merged_notes = f"{merged_notes} [Sequence walk ±90m → {w_score}/100] {w_notes}".strip()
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
        """Explore ±90 m along the street axis around a partial lead (45..79) to lock onto the exact facade."""
        axis_deg = (
            anchor_photo.compass_angle_deg
            if anchor_photo.compass_angle_deg is not None
            else (preferred_azimuth if preferred_azimuth is not None else 0.0)
        )
        step_m = 90.0
        cos_lat = max(0.15, math.cos(math.radians(anchor_photo.lat)))
        new_photos: list[StreetPhoto] = []
        seen = set(already_seen_ids)

        for sign in (+1.0, -1.0):
            rad = math.radians(axis_deg)
            dlat = (sign * step_m * math.cos(rad)) / 111320.0
            dlng = (sign * step_m * math.sin(rad)) / (111320.0 * cos_lat)
            probe_lat = anchor_photo.lat + dlat
            probe_lng = anchor_photo.lng + dlng
            try:
                out = await ctx.imagery_aggregator.search_best_photos(
                    probe_lat,
                    probe_lng,
                    preferred_azimuth_deg=preferred_azimuth,
                    primary_radius_m=75,
                    fallback_radius_m=130,
                    max_results=3,
                )
            except Exception:
                continue
            for p in out.photos:
                if p.id not in seen:
                    seen.add(p.id)
                    new_photos.append(p)
                if len(new_photos) >= 3:
                    break
            if len(new_photos) >= 3:
                break

        if not new_photos:
            return None

        walk_views: list[_PreparedView] = []
        downloaded_photos: list[StreetPhoto] = []
        for photo in new_photos[:3]:
            try:
                resp = await http_client.get(photo.image_url)
                if resp.status_code != 200 or len(resp.content) < 512:
                    continue
                ctype = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
                if not ctype.startswith("image/"):
                    continue
                raw = resp.content
                if photo.is_panorama_360:
                    views = extract_multi_angle_views(
                        raw,
                        pano_heading_deg=photo.compass_angle_deg,
                        preferred_azimuth_deg=preferred_azimuth,
                    )[:2]
                else:
                    views = [("direct", raw)]
                if ctx.session_store is not None and views:
                    photo.proxy_url = ctx.session_store.register_photo(
                        ctx.state.investigation_id,
                        photo.id,
                        views[0][1],
                        media_type="image/jpeg",
                    )
                downloaded_photos.append(photo)
                for tag, vbytes in views:
                    walk_views.append(_PreparedView(photo=photo, angle_tag=tag, jpeg_bytes=vbytes))
            except Exception:
                continue

        if not walk_views:
            return None

        dedup_walk: list[StreetPhoto] = []
        contents: list[object] = [types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg")]
        for v in walk_views[:3]:
            contents.append(types.Part.from_bytes(data=v.jpeg_bytes, mime_type="image/jpeg"))
            if v.photo.id not in {p.id for p in dedup_walk}:
                dedup_walk.append(v.photo)
        contents.append(
            build_verifier_user_prompt(candidate, dedup_walk)
            + f"\nNote: ±90 m sequence walk along the street (previous score: {baseline_score}/100). "
            "Check whether any of these adjacent views matches the target facade even more closely."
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
        except Exception:
            return None

        best_p = next((p for p in dedup_walk if p.id == comp.best_photo_id), dedup_walk[0])
        if ctx.session_store is not None:
            wv = next((v for v in walk_views if v.photo.id == best_p.id), None)
            if wv is not None and best_p.is_panorama_360:
                best_p.proxy_url = ctx.session_store.register_photo(
                    ctx.state.investigation_id,
                    best_p.id,
                    wv.jpeg_bytes,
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
