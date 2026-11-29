"""Routes REST & SSE Open-Raven (/api/models, /api/investigate, SSE replay, proxy /photos/{photo_id}, cancel, export)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse

from backend.agents.base import AgentContext, ToolBundle
from backend.agents.orchestrator import OrchestratorAgent
from backend.core.config import Settings, get_settings
from backend.core.gemini_client import GeminiGateway
from backend.core.model_registry import build_models_response
from backend.core.session_store import SessionStore
from backend.providers.aggregator import StreetImageryAggregator
from backend.providers.factory import build_default_imagery_aggregator
from backend.schemas.investigation import (
    ExcludedLocation,
    FinalVerdict,
    InvestigationStartResponse,
    InvestigationState,
)
from backend.schemas.models import (
    DrilldownRequest,
    FinalizeRequest,
    ModelConfigOverride,
    ModelsResponse,
    ProvidersStatusResponse,
    ProviderStatusItem,
    ReverseSampleDecisionRequest,
)
from backend.tools.external_links import build_verification_links
from backend.tools.image_utils import prepare_investigation_image
from backend.tools.osm_geospatial import geocode_osm
from backend.tools.tool_registry import build_default_tool_bundle

_START_TIME = time.monotonic()


def _format_markdown_report(state: InvestigationState) -> str:
    """Exporte l'enquête complète sous forme de rapport GEOINT Markdown structuré."""
    lines = [
        f"# Rapport GEOINT Open-Raven — `{state.investigation_id}`",
        "",
        f"- **Fichier analysé :** `{state.filename}`",
        f"- **Statut :** `{state.status}`",
        f"- **Modèle principal :** `{state.active_reasoning_model}` (thinking: `{state.config.thinking_level}`)",
        f"- **Cycles exécutés :** `{state.current_cycle}/{state.config.max_cycles}`",
        "",
    ]
    if state.verdict:
        v = state.verdict
        lines.extend(
            [
                "## Verdict Final",
                f"- **Localisation :** {v.location_label}",
                f"- **Coordonnées :** `{v.lat:.6f}, {v.lng:.6f}` (± {v.estimated_error_m:.0f} m)",
                f"- **Score de confiance :** `{v.confidence_score}/100` | **Score visuel :** `{v.visual_match_score}/100`",
                f"- **Couverture street-level :** {'Oui' if v.street_coverage_available else 'Non (fallback satellite)'}",
                "",
                v.summary,
                "",
                "### Liens de vérification manuelle",
                f"- [Google Maps]({v.verification_links.google_maps})",
                f"- [Google Street View]({v.verification_links.google_street_view})",
                f"- [OpenStreetMap]({v.verification_links.openstreetmap})",
                f"- [Panoramax]({v.verification_links.panoramax})",
                f"- [Mapillary]({v.verification_links.mapillary})",
                "",
            ]
        )
    if state.forensic_report:
        fr = state.forensic_report
        lines.extend(
            [
                "## Indices Forensiques",
                fr.summary,
                "",
                "| ID | Catégorie | Indice | Confiance | BBox [ymin,xmin,ymax,xmax] | Implication |",
                "| :--- | :--- | :--- | :---: | :--- | :--- |",
            ]
        )
        for c in fr.clues:
            box_str = str(c.bbox.as_list()) if c.bbox else "—"
            lines.append(
                f"| `{c.id}` | `{c.category}` | {c.label} | {int(c.confidence * 100)}% | `{box_str}` | {c.geo_implication} |"
            )
        lines.append("")

    if state.candidates:
        lines.extend(
            [
                "## Candidats Géographiques",
                "| Rang | Cycle | Lieu | Coordonnées | Incertitude | Confiance | Source |",
                "| :---: | :---: | :--- | :--- | :---: | :---: | :--- |",
            ]
        )
        for cand in state.candidates:
            street_extra = f" — {cand.street_hint}" if cand.street_hint else ""
            lines.append(
                f"| #{cand.rank} | {cand.cycle} | {cand.name}{street_extra} ({cand.country}) | "
                f"`{cand.lat:.6f}, {cand.lng:.6f}` | ±{cand.uncertainty_radius_m:.0f} m | "
                f"{int(cand.prior_confidence * 100)}% | `{cand.source}` |"
            )
        lines.append("")

    if state.verifications:
        lines.extend(["## Vérification Visuelle Street-Level", ""])
        for verif in state.verifications:
            if verif.street_coverage_found:
                photo_link = (
                    f" — [Voir photo ({verif.best_photo.provider})]({verif.best_photo.viewer_url})"
                    if verif.best_photo and verif.best_photo.viewer_url
                    else ""
                )
                lines.append(
                    f"- **`{verif.candidate_id}` (Cycle {verif.cycle})** : score **`{verif.visual_match_score}/100`** "
                    f"(rayon {verif.search_radius_used_m} m){photo_link}"
                )
                if verif.matches:
                    lines.append(f"  - Concordances : {'; '.join(verif.matches)}")
                if verif.mismatches:
                    lines.append(f"  - Discordances : {'; '.join(verif.mismatches)}")
            else:
                lines.append(
                    f"- **`{verif.candidate_id}` (Cycle {verif.cycle})** : {verif.satellite_fallback_note}"
                )
        lines.append("")

    if state.web_searches:
        lines.extend(["## Recherches OSINT Web", ""])
        for ws in state.web_searches:
            lines.append(f"- `[{ws.source}]` `{ws.query}` → {ws.result_count} résultats ({ws.duration_ms} ms)")
        lines.append("")

    if state.overpass_queries:
        lines.extend(["## Requêtes OSM Overpass QL", ""])
        for ovp in state.overpass_queries:
            status_lbl = f"{ovp.elements_found} éléments ({ovp.endpoint_used})" if ovp.validated else f"Rejetée : {ovp.error}"
            lines.append(f"- **{ovp.purpose}** : {status_lbl}")
            lines.append("```overpass")
            lines.append(ovp.query_ql)
            lines.append("```")
        lines.append("")

    return "\n".join(lines)


def create_api_router(
    *,
    settings: Settings | None = None,
    gateway: GeminiGateway | None = None,
    session_store: SessionStore | None = None,
    imagery_aggregator: StreetImageryAggregator | None = None,
    tool_bundle: ToolBundle | None = None,
) -> APIRouter:
    """Construit le routeur FastAPI avec injection de dépendances propre (testable sans globals)."""
    cfg = settings or get_settings()
    gw = gateway or GeminiGateway(settings=cfg)
    store = session_store or SessionStore(ttl_seconds=cfg.session_ttl_seconds)
    aggregator = imagery_aggregator if imagery_aggregator is not None else build_default_imagery_aggregator(cfg)
    tools = tool_bundle if tool_bundle is not None else build_default_tool_bundle(cfg)
    orchestrator = OrchestratorAgent()

    router = APIRouter(prefix="/api", tags=["open-raven"])

    @router.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "uptime_s": round(time.monotonic() - _START_TIME, 1),
            "gemini_configured": cfg.has_gemini_key,
        }

    @router.get("/models", response_model=ModelsResponse)
    async def list_models() -> ModelsResponse:
        return build_models_response(cfg)

    @router.get("/providers/status", response_model=ProvidersStatusResponse)
    async def providers_status() -> ProvidersStatusResponse:
        active_img = {p.name for p in aggregator.active_providers}
        has_web_tool = "web_search" in tools.handlers
        has_osm_tool = "run_overpass_ql" in tools.handlers

        key_count = len(cfg.all_gemini_api_keys)
        items = [
            ProviderStatusItem(
                id="gemini",
                name="Gemini API",
                status="ready" if cfg.has_gemini_key else "error",
                requires_key=True,
                configured=cfg.has_gemini_key,
                detail=(
                    f"Actif ({key_count} clé{'s' if key_count > 1 else ''} · {cfg.gemini_reasoning_model} / fallback {cfg.gemini_fallback_model})"
                    if cfg.has_gemini_key
                    else "GEMINI_API_KEY non configurée dans .env"
                ),
            ),
            ProviderStatusItem(
                id="duckduckgo",
                name="DuckDuckGo + Wikipedia",
                status="ready" if has_web_tool else "disabled",
                requires_key=False,
                configured=has_web_tool,
                detail="Actif (0 € sans clé)" if has_web_tool else "En attente d'activation (Phase 2)",
            ),
            ProviderStatusItem(
                id="osm_overpass",
                name="OSM Overpass + Nominatim",
                status="ready" if has_osm_tool else "disabled",
                requires_key=False,
                configured=has_osm_tool,
                detail="Actif (validateur strict [timeout:15] + out center 25;)"
                if has_osm_tool
                else "Validateur actif — connecteur réseau Phase 2",
            ),
            ProviderStatusItem(
                id="panoramax",
                name="Panoramax STAC",
                status="ready" if "panoramax" in active_img else "disabled",
                requires_key=False,
                configured="panoramax" in active_img,
                detail="Actif (api.panoramax.xyz, 0 clé)" if "panoramax" in active_img else "Connecteur prévu Phase 2",
            ),
            ProviderStatusItem(
                id="mapillary",
                name="Mapillary Graph v4",
                status=(
                    "ready"
                    if "mapillary" in active_img
                    else ("disabled" if not cfg.has_mapillary_token else "degraded")
                ),
                requires_key=True,
                configured=cfg.has_mapillary_token,
                detail=(
                    "Actif"
                    if "mapillary" in active_img
                    else (
                        "MAPILLARY_ACCESS_TOKEN optionnel non défini"
                        if not cfg.has_mapillary_token
                        else "Token configuré — connecteur prévu Phase 2"
                    )
                ),
            ),
            ProviderStatusItem(
                id="wikimedia",
                name="Wikimedia Geosearch",
                status="ready" if "wikimedia" in active_img else "disabled",
                requires_key=False,
                configured="wikimedia" in active_img,
                detail="Actif (0 clé)" if "wikimedia" in active_img else "Connecteur prévu Phase 2",
            ),
        ]
        return ProvidersStatusResponse(providers=items)

    @router.post(
        "/investigate",
        response_model=InvestigationStartResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def start_investigation(
        image: UploadFile = File(...),
        model_config_raw: str | None = Form(default=None, alias="model_config"),
    ) -> InvestigationStartResponse:
        override: ModelConfigOverride | None = None
        if model_config_raw and model_config_raw.strip():
            try:
                override = ModelConfigOverride.model_validate(json.loads(model_config_raw))
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"model_config JSON invalide : {exc}",
                ) from exc

        extra_keys = [k.strip() for k in (override.api_keys or []) if k and k.strip()] if override else []
        if not cfg.has_gemini_key and not extra_keys and gw._injected_clients is None:  # noqa: SLF001
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Aucune clé API Gemini configurée (.env ou Paramètres IA).",
            )

        raw_bytes = await image.read()
        max_bytes = cfg.max_upload_mb * 1024 * 1024
        if len(raw_bytes) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image trop volumineuse (max {cfg.max_upload_mb} Mo).",
            )

        try:
            prepared = await asyncio.to_thread(prepare_investigation_image, raw_bytes)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Image invalide ou illisible : {exc}",
            ) from exc

        resolved_cfg = cfg.resolve_model_config(override)
        # Mode interactif cycle-par-cycle : chaque lancement exécute 1 cycle maîtrisé puis rend la main à l'utilisateur
        if override is None or override.max_cycles is None:
            resolved_cfg.max_cycles = 1

        session = store.create_session(
            filename=image.filename or "upload.jpg",
            config=resolved_cfg,
            original_bytes=prepared.original_bytes,
            original_ext=prepared.original_ext,
            original_media_type=prepared.original_media_type,
            gemini_jpeg_bytes=prepared.gemini_jpeg_bytes,
        )
        session.api_keys = extra_keys

        agent_ctx = AgentContext(
            state=session.state,
            event_bus=session.event_bus,
            gateway=gw,
            gemini_image_bytes=prepared.gemini_jpeg_bytes,
            full_res_image_bytes=prepared.original_bytes,
            imagery_aggregator=aggregator,
            session_store=store,
            tool_bundle=tools,
            cancel_event=session.cancel_event,
            http_user_agent=cfg.http_user_agent,
            api_keys=extra_keys,
            executed_web_queries=session.executed_web_queries,
        )

        async def _runner() -> None:
            await orchestrator.run(agent_ctx, prepared.exif)

        session.task = asyncio.create_task(
            _runner(),
            name=f"investigation-{session.state.investigation_id}",
        )

        inv_id = session.state.investigation_id
        return InvestigationStartResponse(
            investigation_id=inv_id,
            status=session.state.status,
            stream_url=f"/api/investigations/{inv_id}/stream",
            image_url=f"/api/investigations/{inv_id}/image",
            cancel_url=f"/api/investigations/{inv_id}/cancel",
            resolved_config=resolved_cfg,
        )

    @router.get("/investigations/{investigation_id}/stream")
    async def stream_investigation(
        investigation_id: str,
        request: Request,
        last_event_id: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Enquête introuvable ou expirée.")

        header_last_id = request.headers.get("last-event-id")
        effective_last_id = last_event_id
        if header_last_id and header_last_id.isdigit():
            effective_last_id = max(effective_last_id, int(header_last_id))

        async def _event_generator():
            async for event in session.event_bus.subscribe(last_event_id=effective_last_id):
                if await request.is_disconnected():
                    break
                yield event.to_sse_wire()

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @router.get("/investigations/{investigation_id}", response_model=InvestigationState)
    async def get_investigation(investigation_id: str) -> InvestigationState:
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Enquête introuvable ou expirée.")
        return session.state

    @router.post("/investigations/{investigation_id}/cancel")
    async def cancel_investigation(investigation_id: str) -> dict[str, str]:
        cancelled = await store.cancel(investigation_id)
        if not cancelled:
            raise HTTPException(status_code=404, detail="Enquête introuvable ou expirée.")
        return {"investigation_id": investigation_id, "status": "cancelled"}

    @router.post(
        "/investigations/{investigation_id}/drilldown",
        response_model=InvestigationStartResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def drilldown_investigation(
        investigation_id: str,
        payload: DrilldownRequest,
    ) -> InvestigationStartResponse:
        """Approfondissement interactif post-résultat : Ville -> Quartier -> Rue exacte avec niveau & temps imparti."""
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Enquête introuvable ou expirée.")
        if session.state.forensic_report is None or session.state.exif is None:
            raise HTTPException(
                status_code=409,
                detail="L'extraction forensique initiale doit être terminée avant d'approfondir une zone.",
            )
        if session.task is not None and not session.task.done():
            raise HTTPException(status_code=409, detail="Une passe d'analyse est déjà en cours sur cette enquête.")

        ov = payload.model_config_override or ModelConfigOverride()
        extra_keys = [k.strip() for k in (ov.api_keys or []) if k and k.strip()] or session.api_keys
        session.api_keys = extra_keys
        session.state.is_final_locked = False

        # Mode "Refaire ce cycle en excluant les faux résultats"
        if payload.mode == "retry_exclude" or payload.exclude_current_candidates:
            max_c = max((c.cycle for c in session.state.candidates), default=session.state.current_cycle)
            to_exclude = [c for c in session.state.candidates if c.cycle == max_c]
            for c in to_exclude:
                session.state.excluded_locations.append(
                    ExcludedLocation(
                        label=f"{c.name} ({c.street_hint or c.city or c.country})",
                        lat=c.lat,
                        lng=c.lng,
                        exclusion_radius_m=max(120.0, min(25000.0, c.uncertainty_radius_m * 0.65)),
                    )
                )

        # Met à jour la config effective avec les choix post-résultat (niveau de réflexion + temps imparti)
        updated_cfg = session.state.config.model_copy(
            update={
                "reasoning_model": (ov.reasoning_model or session.state.config.reasoning_model).strip(),
                "fast_model": (ov.fast_model or session.state.config.fast_model).strip(),
                "fallback_model": (ov.fallback_model or session.state.config.fallback_model).strip(),
                "thinking_level": payload.thinking_level,
                "time_budget_seconds": payload.time_budget_seconds,
                "enable_search_grounding": (
                    ov.enable_search_grounding
                    if ov.enable_search_grounding is not None
                    else session.state.config.enable_search_grounding
                ),
            }
        )
        session.state.config = updated_cfg
        session.cancel_event.clear()
        session.event_bus.reopen()

        focus_constraint: dict[str, object] | None = None
        if payload.mode == "continue_zone" and payload.focus_lat is not None and payload.focus_lng is not None:
            focus_constraint = {
                "target_stage": payload.target_stage,
                "focus_label": payload.focus_label or "Zone sélectionnée",
                "focus_lat": payload.focus_lat,
                "focus_lng": payload.focus_lng,
                "focus_radius_m": payload.focus_radius_m,
            }
        elif payload.mode == "retry_exclude":
            focus_constraint = {"target_stage": payload.target_stage}

        gemini_bytes = session.gemini_image_path.read_bytes()
        full_bytes = session.original_image_path.read_bytes() if session.original_image_path.is_file() else None
        agent_ctx = AgentContext(
            state=session.state,
            event_bus=session.event_bus,
            gateway=gw,
            gemini_image_bytes=gemini_bytes,
            full_res_image_bytes=full_bytes,
            imagery_aggregator=aggregator,
            session_store=store,
            tool_bundle=tools,
            cancel_event=session.cancel_event,
            http_user_agent=cfg.http_user_agent,
            api_keys=extra_keys,
            focus_constraint=focus_constraint,
            executed_web_queries=session.executed_web_queries,
        )

        async def _drilldown_runner() -> None:
            await orchestrator.run_drilldown(agent_ctx)

        session.task = asyncio.create_task(
            _drilldown_runner(),
            name=f"drilldown-{investigation_id}-{payload.target_stage}",
        )

        return InvestigationStartResponse(
            investigation_id=investigation_id,
            status="running",
            stream_url=f"/api/investigations/{investigation_id}/stream",
            image_url=f"/api/investigations/{investigation_id}/image",
            cancel_url=f"/api/investigations/{investigation_id}/cancel",
            resolved_config=updated_cfg,
        )

    @router.post("/investigations/{investigation_id}/finalize", response_model=InvestigationState)
    async def finalize_investigation(
        investigation_id: str,
        payload: FinalizeRequest,
    ) -> InvestigationState:
        """Verrouille le candidat choisi comme Résultat Final (fait disparaître le cercle d'incertitude temporaire)."""
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Enquête introuvable ou expirée.")

        session.state.is_final_locked = True
        if payload.candidate_id and session.state.verdict is not None:
            chosen = next((c for c in session.state.candidates if c.id == payload.candidate_id), None)
            if chosen is not None:
                verif = next((v for v in session.state.verifications if v.candidate_id == chosen.id), None)
                session.state.verdict.lat = chosen.lat
                session.state.verdict.lng = chosen.lng
                session.state.verdict.estimated_error_m = chosen.uncertainty_radius_m
                session.state.verdict.location_label = chosen.name
                session.state.verdict.country = chosen.country
                session.state.verdict.city = chosen.city
                session.state.verdict.address_or_street = chosen.street_hint
                session.state.verdict.best_candidate_id = chosen.id
                if verif:
                    session.state.verdict.visual_match_score = verif.visual_match_score
                    session.state.verdict.best_evidence_photo = verif.best_photo
                    session.state.verdict.street_coverage_available = verif.street_coverage_found
                session.state.verdict.verification_links = build_verification_links(chosen.lat, chosen.lng)

        return session.state

    @router.post("/investigations/{investigation_id}/rollback-cycle", response_model=InvestigationState)
    async def rollback_investigation_cycle(investigation_id: str) -> InvestigationState:
        """Revient proprement d'un cycle en arrière (ex. Cycle 3 -> Cycle 2 ou Cycle 2 -> Cycle 1)."""
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Enquête introuvable ou expirée.")
        if session.task is not None and not session.task.done():
            raise HTTPException(
                status_code=409,
                detail="Impossible de revenir en arrière pendant qu'un cycle est en cours d'exécution.",
            )
        if session.state.current_cycle <= 1:
            raise HTTPException(
                status_code=400,
                detail="Vous êtes déjà au Cycle 1 (aucun cycle précédent disponible).",
            )

        target_cycle = max(1, session.state.current_cycle - 1)
        state = session.state
        state.candidates = [c for c in state.candidates if c.cycle <= target_cycle]
        state.verifications = [v for v in state.verifications if v.cycle <= target_cycle]
        state.web_searches = [w for w in state.web_searches if w.cycle <= target_cycle]
        state.overpass_queries = [q for q in state.overpass_queries if q.cycle <= target_cycle]
        state.critiques = [cr for cr in state.critiques if cr.cycle <= target_cycle]
        state.reverse_image_samples = [s for s in state.reverse_image_samples if s.cycle <= target_cycle]
        if state.intersection_overlay is not None and state.intersection_overlay.cycle > target_cycle:
            state.intersection_overlay = None
        state.current_cycle = target_cycle
        state.is_final_locked = False
        state.status = "completed"
        state.error_message = None

        # Restaure un verdict cohérent aligné sur le meilleur candidat du cycle restauré
        target_cands = sorted(
            [c for c in state.candidates if c.cycle == target_cycle],
            key=lambda c: c.rank,
        )
        if not target_cands and state.candidates:
            max_existing = max(c.cycle for c in state.candidates)
            state.current_cycle = max_existing
            target_cands = sorted(
                [c for c in state.candidates if c.cycle == max_existing],
                key=lambda c: c.rank,
            )

        if target_cands:
            top = target_cands[0]
            verif = next((v for v in state.verifications if v.candidate_id == top.id), None)
            heading = (
                state.forensic_report.estimated_camera_heading_deg
                if state.forensic_report is not None
                else None
            )
            state.verdict = FinalVerdict(
                lat=top.lat,
                lng=top.lng,
                estimated_error_m=max(5.0, top.uncertainty_radius_m),
                confidence_score=max(
                    10,
                    min(
                        99,
                        verif.visual_match_score
                        if (verif and verif.visual_match_score > 0)
                        else int(round(top.prior_confidence * 100)),
                    ),
                ),
                visual_match_score=verif.visual_match_score if verif else 0,
                location_label=top.name,
                country=top.country,
                region=top.region,
                city=top.city,
                address_or_street=top.street_hint,
                best_candidate_id=top.id,
                best_evidence_photo=verif.best_photo if verif else None,
                street_coverage_available=bool(verif and verif.street_coverage_found),
                summary=top.rationale,
                key_evidence=list(top.supporting_clues[:5]),
                caveats=[f"Retour au Cycle #{state.current_cycle} demandé par l'analyste."],
                verification_links=build_verification_links(top.lat, top.lng, heading_deg=heading),
            )
        else:
            state.verdict = None

        return state

    @router.post("/investigations/{investigation_id}/reverse-samples/{sample_id}")
    async def update_reverse_sample_decision(
        investigation_id: str,
        sample_id: str,
        payload: ReverseSampleDecisionRequest,
    ):
        """Permet à l'utilisateur de confirmer ('identique / prendre en compte') ou rejeter un échantillon inversé."""
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Enquête introuvable ou expirée.")

        sample = next((s for s in session.state.reverse_image_samples if s.id == sample_id), None)
        if sample is None:
            raise HTTPException(status_code=404, detail="Échantillon de recherche inversée introuvable.")

        sample.user_decision = payload.decision
        if payload.decision == "confirmed" and (sample.lat is None or sample.lng is None) and sample.extracted_location:
            try:
                places, _, _ = await geocode_osm(
                    sample.extracted_location,
                    limit=1,
                    user_agent=cfg.http_user_agent,
                )
                if places:
                    sample.lat = float(places[0]["lat"])
                    sample.lng = float(places[0]["lng"])
            except Exception:
                pass
        elif payload.decision == "rejected" and sample.lat is not None and sample.lng is not None:
            session.state.excluded_locations.append(
                ExcludedLocation(
                    label=f"Échantillon inversé rejeté : {sample.extracted_location or sample.title}",
                    lat=sample.lat,
                    lng=sample.lng,
                    exclusion_radius_m=250.0,
                )
            )

        if not session.event_bus.is_closed:
            session.event_bus.emit(
                "reverse_samples_ready",
                {"samples": [s.model_dump(mode="json") for s in session.state.reverse_image_samples]},
                agent="UserAnalyst",
                cycle=session.state.current_cycle,
            )
        return sample

    @router.get("/investigations/{investigation_id}/image")
    async def get_investigation_image(investigation_id: str) -> FileResponse:
        session = store.get(investigation_id)
        if session is None or not session.original_image_path.is_file():
            raise HTTPException(status_code=404, detail="Image d'enquête introuvable ou expirée.")
        return FileResponse(
            path=session.original_image_path,
            media_type=session.original_media_type,
            headers={"Cache-Control": "private, max-age=1800"},
        )

    @router.get("/investigations/{investigation_id}/photos/{photo_id}")
    async def get_street_photo_proxy(investigation_id: str, photo_id: str) -> FileResponse:
        """Proxy sécurisé par identifiant interne uniquement (aucun ?url= arbitraire autorisé)."""
        resolved = store.resolve_photo(investigation_id, photo_id)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Photo street-level introuvable ou expirée.")
        path, media_type = resolved
        return FileResponse(
            path=path,
            media_type=media_type,
            headers={"Cache-Control": "private, max-age=1800"},
        )

    @router.get("/investigations/{investigation_id}/export")
    async def export_investigation(
        investigation_id: str,
        format: Literal["markdown", "json"] = Query(default="markdown"),
    ):
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Enquête introuvable ou expirée.")

        if format == "json":
            return JSONResponse(
                content=session.state.model_dump(mode="json"),
                headers={
                    "Content-Disposition": f'attachment; filename="open-raven-{investigation_id}.json"'
                },
            )

        md = _format_markdown_report(session.state)
        return PlainTextResponse(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="open-raven-{investigation_id}.md"'
            },
        )

    return router
