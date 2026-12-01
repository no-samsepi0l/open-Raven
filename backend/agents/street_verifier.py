"""Agent 3 : StreetImageryVerifierAgent — Street Scout multi-angles & triage par planche-contact."""

from __future__ import annotations

import logging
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
    """Compare géométriquement l'image cible aux photos Panoramax/Mapillary/Wikimedia (multi-angles + planche-contact)."""

    name = "StreetImageryVerifierAgent"

    async def run(self, ctx: AgentContext, candidates: list[GeoCandidate]) -> list[VisualVerificationResult]:
        ctx.check_cancelled()
        top_candidates = candidates[: min(2, ctx.state.config.max_candidates)]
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
                "step": f"Street Scout multi-angles ({len(top_candidates)} candidats)",
                "model": ctx.state.active_reasoning_model,
                "thinking_level": ctx.state.config.thinking_level,
                "message": (
                    f"Interrogation parallèle ({', '.join(active_provider_names)}) dans 50 m → 150 m + triage multi-angles."
                    if active_provider_names
                    else "Aucun provider street-level actif sur cette session (bascule satellite explicite)."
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
                # Arrêt anticipé dès qu'un candidat est visuellement confirmé (>= 80/100) pour économiser le quota Gemini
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
        # Garde-fou anti-centroïde : inutile de télécharger des photos à 50 m d'un centroïde de ville (> 1,2 km)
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
                    f"Rayon d'incertitude trop large (±{candidate.uncertainty_radius_m:.0f} m — centroïde de zone). "
                    "Vérification street-level ignorée pour éviter les faux positifs ; affinage quartier/rue requis."
                ),
                model_used=ctx.state.active_reasoning_model,
            )

        primary_r = 50 if candidate.uncertainty_radius_m <= 400 else 120
        fallback_r = 150 if candidate.uncertainty_radius_m <= 400 else 300

        # Réutilisation directe des vues déjà téléchargées et vérifiées par PyTorch (VPR + LightGlue) au Cycle 3 !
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
                    f"[PyTorch local · {top_h.vpr_backend} + {top_h.matcher_backend}] "
                    f"Score local {top_h.composite_score}/100 · {top_h.inliers} inliers MAGSAC "
                    f"(bruts={top_h.raw_matches}, VPR={top_h.vpr_cosine:.3f})."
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
                max_results=4,
            )
            search_radius_used_m = outcome.radius_used_m
            providers_queried = list(outcome.providers_queried)

            if not outcome.photos:
                # Piste 1 : Si aucune photo street-level libre n'existe et que le candidat est assez précis (<= 650 m),
                # assemble une orthophoto satellite Esri Zoom 18/19 centrée et vérifie la géométrie vue du ciel avec Gemini !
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
                                    f"Aucune photo au sol libre dans {outcome.radius_used_m} m — vérification aérienne "
                                    f"orthophoto HD exécutée par Gemini ({aerial_score}/85)."
                                ),
                                model_used=aerial_model,
                            )
                    except Exception as aerial_exc:
                        logger.warning("Échec vérification aérienne orthophoto (%s) : %s", candidate.id, aerial_exc)

                note = (
                    "Aucun provider d'imagerie street-level activé. Vue satellite recommandée pour vérification manuelle."
                    if not outcome.providers_queried
                    else f"Aucune photo street-level trouvée dans un rayon de {outcome.radius_used_m} m sur "
                    f"{', '.join(outcome.providers_queried)}. Bascule explicite sur la vue satellite de la zone."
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

            # Téléchargement réel + découpage multi-angles gauche/droite pour panoramas 360°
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

                    # Enregistre la première vue représentative dans le proxy sécurisé par ID interne
                    if ctx.session_store is not None:
                        photo.proxy_url = ctx.session_store.register_photo(
                            ctx.state.investigation_id,
                            photo.id,
                            angle_views[0][1],
                            media_type="image/jpeg" if photo.is_panorama_360 else media_type,
                        )
                    inspected_photos.append(photo)
                    for tag, view_bytes in angle_views:
                        if len(prepared_views) < 6:
                            prepared_views.append(_PreparedView(photo=photo, angle_tag=tag, jpeg_bytes=view_bytes))
                except Exception as exc:
                    logger.warning("Échec téléchargement photo %s (%s) : %s", photo.id, photo.provider, exc)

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
                        "Des métadonnées street-level existent mais les images distantes étaient inaccessibles. "
                        "Bascule sur vue satellite."
                    ),
                    model_used=ctx.state.active_reasoning_model,
                )

            # Pré-classement local PyTorch VPR + LightGlue (0 appel API) lorsque >= 2 vues sont disponibles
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
                        top_k_lightglue=min(6, len(lv_inputs)),
                        top_k_return=len(lv_inputs),
                        deadline_monotonic=ctx.sub_deadline(8.0, reserve_s=8.0),
                    )
                    if lv_matches:
                        reordered = [prepared_views[int(m.item_id)] for m in lv_matches]
                        prepared_views = reordered
                        best_lv = lv_matches[0]
                        local_geo_note = (
                            f"[PyTorch local · {best_lv.vpr_backend} + {best_lv.matcher_backend}] "
                            f"Score local {best_lv.composite_score}/100 · {best_lv.inliers} inliers MAGSAC "
                            f"(VPR={best_lv.vpr_cosine:.3f})."
                        )
                        if "local_pytorch_vpr" not in providers_queried:
                            providers_queried.append("local_pytorch_vpr")
                except Exception as lv_exc:
                    logger.debug("Pré-classement PyTorch local ignoré : %s", lv_exc)

        # Étape A (Triage Planche-Contact) uniquement lorsqu'on a >= 5 vues multi-angles (sinon 1 seul appel direct suffit)
        selected_views = prepared_views
        if len(prepared_views) >= 5:
            tiles = [(f"{v.photo.provider}:{v.angle_tag}", v.jpeg_bytes) for v in prepared_views]
            sheet_bytes = build_contact_sheet(tiles)
            triage_prompt = (
                "IMAGE #0 = photo cible à géolocaliser. IMAGE #1 = planche-contact de "
                f"{len(tiles)} vues street-level numérotées (#1 à #{len(tiles)}) autour de {candidate.name}.\n"
                "Indique rapidement si AU MOINS UNE tuile montre plausiblement la même façade/rue (architecture, "
                "balcons, commerces, largeur de chaussée). Retourne les numéros (1-indexés) des 1 à 2 meilleures tuiles."
            )
            # Piste 3 : le pré-tri grossier sur planche-contact utilise `role="fast"` pour garder le quota fort
            # exclusivement pour l'Étape B (comparaison géométrique finale haute précision).
            triage, triage_model = await ctx.gateway.generate_structured(
                contents=[
                    types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg"),
                    types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg"),
                    triage_prompt,
                ],
                response_schema=_RawContactSheetTriage,
                config=ctx.state.config,
                role="fast",
                system_instruction="Tu es un trieur visuel GEOINT strict. Élimine sans complaisance les rues différentes.",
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
                    mismatches=[triage.brief_reason or "Aucune des vues multi-angles ne correspond à la façade cible."],
                    geometric_notes=(
                        f"{local_geo_note} Rejet rapide par triage planche-contact ({len(tiles)} vues inspectées en 1 appel)."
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

        # Étape B : Comparaison géométrique haute précision sur les 1-2 meilleures vues retenues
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
                f"\nNote : {len(exact_spot_extras[:2])} vue(s) supplémentaire(s) prise(s) AU MÊME ENDROIT PILE "
                "(<= 30 m) sont jointes juste après l'image cible #0 avant les photos de rue candidates.\n"
            )
        if local_geo_note:
            prompt_txt += f"\nTélémétrie locale PyTorch pré-calculée : {local_geo_note}\n"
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
        # Met à jour le proxy avec l'angle exact qui a gagné la comparaison si c'était un panorama 360°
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
        return VisualVerificationResult(
            candidate_id=candidate.id,
            cycle=cycle,
            street_coverage_found=True,
            search_radius_used_m=search_radius_used_m,
            providers_queried=providers_queried,
            photos_inspected=inspected_photos,
            best_photo=best_photo,
            visual_match_score=comparison.visual_match_score,
            matches=[m.strip() for m in comparison.matches if m.strip()],
            mismatches=[m.strip() for m in comparison.mismatches if m.strip()],
            geometric_notes=merged_notes,
            satellite_fallback_note=None,
            model_used=model_used,
        )
