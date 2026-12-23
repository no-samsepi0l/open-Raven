"""Open-Raven REST & SSE routes (/api/models, /api/investigate, SSE replay, /photos/{photo_id} proxy, cancel, export)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Literal

import httpx
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse

from backend.agents.base import AgentContext, ExtraQueryImage, ToolBundle
from backend.agents.orchestrator import OrchestratorAgent
from backend.core.config import Settings, get_settings, parse_api_key_list
from backend.core.gemini_client import GeminiGateway, test_api_keys_pool
from backend.core.model_registry import build_models_response, is_paid_only_gemini_model
from backend.core.openrouter_client import (
    DEFAULT_OPENROUTER_FREE_FALLBACKS,
    fetch_openrouter_vision_models,
    get_cached_openrouter_vision_models,
    is_openrouter_model,
)
from backend.core.session_store import SessionStore
from backend.providers.aggregator import StreetImageryAggregator
from backend.providers.factory import build_default_imagery_aggregator
from backend.providers.streetlevel_plugin import StreetlevelPluginProvider
from backend.schemas.investigation import (
    AdditionalPhotoItem,
    ExcludedLocation,
    FinalVerdict,
    GeoZone,
    InvestigationStartResponse,
    InvestigationState,
    PhotoProximityRelation,
    PredefinedSearchArea,
)
from backend.schemas.models import (
    DrilldownRequest,
    ExtraPhotoProximityRequest,
    FinalizeRequest,
    GeoAreaOption,
    GeoAreaPointResponse,
    GeoAreaSearchResponse,
    GoogleLensSearchResponse,
    KeyTestRequest,
    KeyTestResponse,
    ModelConfigOverride,
    ModelsResponse,
    ProvidersStatusResponse,
    ProviderStatusItem,
    ReverseSampleDecisionRequest,
)
from backend.tools.admin_boundaries import resolve_area_at_point, search_admin_areas
from backend.tools.crossview_osm import get_crossview_osm_status
from backend.tools.external_links import build_verification_links
from backend.tools.geometa_rag import get_geometa_kb_size
from backend.tools.image_utils import prepare_investigation_image
from backend.tools.local_ocr import get_local_ocr_status
from backend.tools.local_vision_vpr import get_local_vision_status
from backend.tools.neural_geo_prior import get_neural_geo_prior_status
from backend.tools.osm_geospatial import geocode_osm
from backend.tools.reverse_image import run_google_lens_search
from backend.tools.tool_registry import build_default_tool_bundle

_START_TIME = time.monotonic()


def _format_markdown_report(state: InvestigationState) -> str:
    """Export the complete investigation as a structured Markdown GEOINT report."""
    lines = [
        f"# Open-Raven GEOINT Report — `{state.investigation_id}`",
        "",
        f"- **Analyzed file:** `{state.filename}`",
        f"- **Status:** `{state.status}`",
        f"- **Primary model:** `{state.active_reasoning_model}` (thinking: `{state.config.thinking_level}`)",
        f"- **Cycles executed:** `{state.current_cycle}/{state.config.max_cycles}`",
        *(
            [
                f"- **Predefined area (Specific Search):** `{state.predefined_area.label}` "
                f"(`{state.predefined_area.area_type}`, radius ±{state.predefined_area.radius_m / 1000.0:.1f} km)"
            ]
            if state.predefined_area
            else []
        ),
        "",
    ]
    if state.verdict:
        v = state.verdict
        lines.extend(
            [
                "## Final Verdict",
                f"- **Location:** {v.location_label}",
                f"- **Coordinates:** `{v.lat:.6f}, {v.lng:.6f}` (± {v.estimated_error_m:.0f} m)",
                f"- **Confidence score:** `{v.confidence_score}/100` | **Visual score:** `{v.visual_match_score}/100`",
                f"- **Street-level coverage:** {'Yes' if v.street_coverage_available else 'No (satellite fallback)'}",
                *(
                    [
                        f"- **ACH Verdict:** `{v.ach_verdict or 'N/A'}`"
                        + (
                            f" | **Provenance Score:** `{v.provenance_score}%`"
                            if v.provenance_score is not None
                            else ""
                        )
                    ]
                    if (v.ach_verdict or v.provenance_score is not None)
                    else []
                ),
                "",
                v.summary,
                "",
                "### Manual Verification Links",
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
        if fr.neural_geo_clusters:
            lines.extend(
                [
                    "## Local Neural Geospatial Prior (Cycle 1)",
                    f"- **Models:** `{' + '.join(fr.neural_geo_backends) or 'PLONK / GeoCLIP'}`",
                    "",
                ]
            )
            for nc in fr.neural_geo_clusters[:3]:
                lines.append(
                    f"- **#{nc.rank} {nc.label}**: `{nc.lat:.4f}, {nc.lng:.4f}` (±{nc.radius_km:.0f} km · mass {int(round(nc.probability_mass * 100))}%)"
                )
            lines.append("")
        if fr.causal_scene is not None:
            cs = fr.causal_scene
            lines.extend(["## Causal Scene Reconstruction", ""])
            lines.append(f"- **Camera platform:** `{cs.camera_platform}`")
            if cs.photographer_position:
                lines.append(f"- **Vantage / Photographer position:** {cs.photographer_position}")
            if cs.scene_activity_narrative:
                lines.append(f"- **Scene narrative:** {cs.scene_activity_narrative}")
            if cs.time_of_day_cue:
                lines.append(f"- **Time of day:** {cs.time_of_day_cue}")
            if cs.season_weather_cue:
                lines.append(f"- **Season & weather:** {cs.season_weather_cue}")
            if cs.socioeconomic_era_cue:
                lines.append(f"- **Socioeconomic / urban era:** {cs.socioeconomic_era_cue}")
            if cs.how_and_why_construction:
                lines.append("- **How & why construction:**")
                for item in cs.how_and_why_construction:
                    if item.strip():
                        lines.append(f"  - {item.strip()}")
            if cs.absent_expected_features:
                lines.append("- **Absent expected features (negative evidence):**")
                for item in cs.absent_expected_features:
                    if item.strip():
                        lines.append(f"  - {item.strip()}")
            if cs.clue_contradictions_to_resolve:
                lines.append("- **Contradictions to resolve:**")
                for item in cs.clue_contradictions_to_resolve:
                    if item.strip():
                        lines.append(f"  - {item.strip()}")
            if cs.causal_geo_constraints:
                lines.append("- **Causal geographic constraints:**")
                for item in cs.causal_geo_constraints:
                    if item.strip():
                        lines.append(f"  - {item.strip()}")
            lines.append("")
        lines.extend(
            [
                "## Forensic Clues",
                fr.summary,
                "",
                "| ID | Category | Clue | Confidence | BBox [ymin,xmin,ymax,xmax] | Implication |",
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
                "## Geographic Candidates",
                "| Rank | Cycle | Place | Coordinates | Uncertainty | Confidence | Source |",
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
        lines.extend(["## Street-Level Visual Verification", ""])
        for verif in state.verifications:
            if verif.street_coverage_found:
                photo_link = (
                    f" — [View photo ({verif.best_photo.provider})]({verif.best_photo.viewer_url})"
                    if verif.best_photo and verif.best_photo.viewer_url
                    else ""
                )
                lines.append(
                    f"- **`{verif.candidate_id}` (Cycle {verif.cycle})**: score **`{verif.visual_match_score}/100`** "
                    f"(radius {verif.search_radius_used_m} m){photo_link}"
                )
                if verif.matches:
                    lines.append(f"  - Matches: {'; '.join(verif.matches)}")
                if verif.mismatches:
                    lines.append(f"  - Mismatches: {'; '.join(verif.mismatches)}")
            else:
                lines.append(
                    f"- **`{verif.candidate_id}` (Cycle {verif.cycle})**: {verif.satellite_fallback_note}"
                )
        lines.append("")

    if state.adversarial_audits:
        lines.extend(["## Adversarial ACH & Provenance Audit", ""])
        for audit in state.adversarial_audits:
            prov_pct = int(round(audit.provenance_verified_ratio * 100))
            lines.append(
                f"### Cycle {audit.cycle} — Overall Verdict: `{audit.overall_verdict}` "
                f"(Provenance verified: `{prov_pct}%` · Model: `{audit.model_used}`)"
            )
            if audit.hallucination_flags:
                lines.append("- **Hallucination / Provenance Flags:**")
                for flag in audit.hallucination_flags:
                    if flag.strip():
                        lines.append(f"  - {flag.strip()}")
            if audit.hypothesis_audits:
                lines.append("- **Per-Candidate ACH Verdicts:**")
                for ha in audit.hypothesis_audits:
                    lines.append(
                        f"  - **`{ha.candidate_id}` ({ha.candidate_name})**: `{ha.verdict}` "
                        f"(falsification risk: `{ha.falsification_score}/100`)"
                    )
                    if ha.supporting_evidence:
                        lines.append(f"    - Supporting: {'; '.join(ha.supporting_evidence)}")
                    if ha.contradicting_evidence:
                        lines.append(f"    - Contradicting: {'; '.join(ha.contradicting_evidence)}")
                    if ha.missing_checks:
                        lines.append(f"    - Missing checks: {'; '.join(ha.missing_checks)}")
            if audit.refinement_directives:
                lines.append("- **Refinement Directives:**")
                for d in audit.refinement_directives:
                    if d.strip():
                        lines.append(f"  - {d.strip()}")
            lines.append("")

    if state.web_searches:
        lines.extend(["## OSINT Web Searches", ""])
        for ws in state.web_searches:
            lines.append(f"- `[{ws.source}]` `{ws.query}` → {ws.result_count} results ({ws.duration_ms} ms)")
        lines.append("")

    if state.overpass_queries:
        lines.extend(["## OSM Overpass QL Queries", ""])
        for ovp in state.overpass_queries:
            status_lbl = f"{ovp.elements_found} elements ({ovp.endpoint_used})" if ovp.validated else f"Rejected: {ovp.error}"
            lines.append(f"- **{ovp.purpose}**: {status_lbl}")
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
    """Build the FastAPI router with clean dependency injection (testable without globals)."""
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
            "gemini_paid_configured": cfg.has_paid_gemini_key,
            "openrouter_configured": cfg.has_openrouter_key,
        }

    @router.get("/models", response_model=ModelsResponse)
    async def list_models() -> ModelsResponse:
        return build_models_response(cfg, extra_openrouter_models=get_cached_openrouter_vision_models())

    @router.get("/openrouter/models", response_model=ModelsResponse)
    async def list_openrouter_models(
        refresh: bool = Query(default=False),
    ) -> ModelsResponse:
        """Live-discover active multimodal Vision models (:free & frontier) on OpenRouter."""
        live_models = await fetch_openrouter_vision_models(
            force_refresh=refresh,
            http_client=gw._openrouter_http_client,  # noqa: SLF001
        )
        return build_models_response(cfg, extra_openrouter_models=live_models)

    @router.get("/providers/status", response_model=ProvidersStatusResponse)
    async def providers_status() -> ProvidersStatusResponse:
        active_img = {p.name for p in aggregator.active_providers}
        handlers = tools.handlers
        has_web_tool = "web_search" in handlers

        # Honestly inspect ONLY the geospatial tool handlers actually registered in ToolBundle
        osm_caps: list[str] = []
        if "run_overpass_ql" in handlers:
            osm_caps.append("Overpass QL")
        if "qlever_osm_spatial_search" in handlers or "qlever_osm_search" in handlers:
            osm_caps.append("QLever OSM Planet")
        if "overture_places_search" in handlers:
            osm_caps.append("Overture Places")
        if "flora_biogeography_search" in handlers or "flora_biogeography_check" in handlers:
            osm_caps.append("iNaturalist/GBIF Flora")
        if "historical_weather_verify" in handlers:
            osm_caps.append("Open-Meteo Weather")
        if "geometa_lookup" in handlers:
            try:
                kb_cards = get_geometa_kb_size()
            except Exception:
                kb_cards = 0
            osm_caps.append(f"GeoMeta RAG ({kb_cards} cards)" if kb_cards > 0 else "GeoMeta RAG")
        if "crossview_osm_match" in handlers:
            osm_caps.append("Cross-View OSM BEV")
        has_osm_tool = bool(osm_caps)

        # Honestly inspect streetlevel opt-in plugin configuration & package availability
        sl_active = "streetlevel_plugin" in active_img
        sl_enabled = bool(getattr(cfg, "enable_streetlevel_plugin", False))
        sl_pkg_installed = StreetlevelPluginProvider.is_package_installed()
        if sl_active:
            sl_detail = "Active (opt-in streetlevel plugin: Mapy.cz, Naver, Kakao, Apple Look Around)"
        elif sl_enabled and not sl_pkg_installed:
            sl_detail = "ENABLE_STREETLEVEL_PLUGIN=true is set, but package is missing (install: pip install -e '.[streetlevel]')"
        elif not sl_enabled and sl_pkg_installed:
            sl_detail = "Package installed, opt-in disabled — set ENABLE_STREETLEVEL_PLUGIN=true in .env to enable"
        else:
            sl_detail = "Optional opt-in plugin disabled — set ENABLE_STREETLEVEL_PLUGIN=true and install: pip install -e '.[streetlevel]'"

        # Honestly inspect local PyTorch VPR / LightGlue / Neural Prior / OCR / Cross-View BEV backends
        lv = get_local_vision_status()
        np_st = get_neural_geo_prior_status()
        ocr_st = get_local_ocr_status()
        cv_st = get_crossview_osm_status()

        vpr_ok = bool(lv.get("available"))
        prior_ok = bool(np_st.get("available"))
        ocr_ok = bool(ocr_st.get("available"))
        local_any_ready = vpr_ok or prior_ok or ocr_ok

        local_parts: list[str] = []
        if vpr_ok:
            vpr_backend = str(lv.get("vpr_backend") or "unknown")
            matcher_backend = str(lv.get("matcher_backend") or "unavailable")
            local_parts.append(f"VPR: {vpr_backend}")
            if matcher_backend and matcher_backend != "unavailable":
                if lv.get("lightglue_capable") and "light" not in matcher_backend.lower():
                    local_parts.append(f"Matcher: LightGlue ({matcher_backend})")
                else:
                    local_parts.append(f"Matcher: {matcher_backend}")
        if prior_ok:
            prior_models = [
                label
                for label, ok in (
                    ("PLONK", np_st.get("plonk_installed")),
                    ("GeoCLIP", np_st.get("geoclip_installed")),
                    ("Chipoint-2", np_st.get("chipoint2_configured")),
                )
                if ok
            ]
            if prior_models:
                local_parts.append(f"Prior: {'/'.join(prior_models)}")
        if ocr_ok:
            local_parts.append("RapidOCR")
        if cv_st.get("cpu_bev_available"):
            bev_extras = [
                lbl
                for lbl, ok in (
                    ("GeoCalib", cv_st.get("geocalib_installed")),
                    ("OSMLoc", cv_st.get("osmloc_installed")),
                )
                if ok
            ]
            local_parts.append(
                f"Cross-View OSM BEV ({'/'.join(bev_extras)})" if bev_extras else "Cross-View OSM BEV (CPU)"
            )

        cpu_threads = int(lv.get("cpu_threads") or 0)
        if local_any_ready:
            prefix = f"Active local CPU ({cpu_threads} threads · " if (vpr_ok and cpu_threads > 0) else "Active local CPU ("
            local_detail = prefix + " + ".join(local_parts) + ")"
        else:
            bev_note = " — CPU BEV available" if cv_st.get("cpu_bev_available") else ""
            local_detail = f"Optional, not installed (pip install -e '.[vision]'){bev_note}"

        key_count = len(cfg.all_gemini_api_keys)
        or_key_count = len(cfg.all_openrouter_api_keys)
        items = [
            ProviderStatusItem(
                id="gemini",
                name="Gemini API",
                status=(
                    "ready"
                    if (cfg.has_gemini_key or cfg.has_paid_gemini_key)
                    else ("disabled" if cfg.has_openrouter_key else "error")
                ),
                requires_key=True,
                configured=cfg.has_gemini_key or cfg.has_paid_gemini_key,
                detail=(
                    (
                        f"Active ({key_count} key{'s' if key_count > 1 else ''} · {cfg.gemini_reasoning_model}"
                        f"{f' + Paid Tier 1 Key ({cfg.gemini_paid_reasoning_model})' if cfg.has_paid_gemini_key else ''}"
                        f" / fallback {cfg.gemini_fallback_model})"
                    )
                    if cfg.has_gemini_key
                    else (
                        f"Active (Paid Tier 1 Key · {cfg.gemini_paid_reasoning_model})"
                        if cfg.has_paid_gemini_key
                        else (
                            "Not configured (OpenRouter active as primary provider)"
                            if cfg.has_openrouter_key
                            else "GEMINI_API_KEY not configured in .env"
                        )
                    )
                ),
            ),
            ProviderStatusItem(
                id="openrouter",
                name="OpenRouter Vision",
                status="ready" if cfg.has_openrouter_key else "disabled",
                requires_key=True,
                configured=cfg.has_openrouter_key,
                detail=(
                    f"Active ({or_key_count} key{'s' if or_key_count > 1 else ''} · Vision :free & frontier models, zero Google 503 errors)"
                    if cfg.has_openrouter_key
                    else "Optional: add an OpenRouter key (.env or AI Settings) for free & frontier Vision models"
                ),
            ),
            ProviderStatusItem(
                id="duckduckgo",
                name="DuckDuckGo + Wikipedia",
                status="ready" if has_web_tool else "disabled",
                requires_key=False,
                configured=has_web_tool,
                detail="Active ($0, no key)" if has_web_tool else "Disabled (web search tool not registered)",
            ),
            ProviderStatusItem(
                id="osm_overpass",
                name="OSM Overpass + QLever + Overture",
                status="ready" if has_osm_tool else "disabled",
                requires_key=False,
                configured=has_osm_tool,
                detail=f"Active ({' + '.join(osm_caps)})"
                if has_osm_tool
                else "Disabled (no geospatial OSM/OSINT tools registered)",
            ),
            ProviderStatusItem(
                id="panoramax",
                name="Panoramax STAC",
                status="ready" if "panoramax" in active_img else "disabled",
                requires_key=False,
                configured="panoramax" in active_img,
                detail="Active (api.panoramax.xyz, no key)" if "panoramax" in active_img else "Disabled (provider not registered)",
            ),
            ProviderStatusItem(
                id="kartaview",
                name="KartaView Street Imagery",
                status="ready" if "kartaview" in active_img else "disabled",
                requires_key=False,
                configured="kartaview" in active_img,
                detail="Active (keyless street imagery)" if "kartaview" in active_img else "Disabled (provider not registered)",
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
                    "Active"
                    if "mapillary" in active_img
                    else (
                        "Optional MAPILLARY_ACCESS_TOKEN not set"
                        if not cfg.has_mapillary_token
                        else "Token configured — provider not registered"
                    )
                ),
            ),
            ProviderStatusItem(
                id="wikimedia",
                name="Wikimedia Geosearch",
                status="ready" if "wikimedia" in active_img else "disabled",
                requires_key=False,
                configured="wikimedia" in active_img,
                detail="Active (no key)" if "wikimedia" in active_img else "Disabled (provider not registered)",
            ),
            ProviderStatusItem(
                id="geograph",
                name="Geograph UK & Ireland",
                status="ready" if "geograph" in active_img else "disabled",
                requires_key=False,
                configured="geograph" in active_img,
                detail="Active (keyless UK & Ireland archive)" if "geograph" in active_img else "Disabled (provider not registered)",
            ),
            ProviderStatusItem(
                id="google_lens",
                name="Google Lens (On-Demand)",
                status="ready" if (cfg.has_serpapi_key or cfg.has_google_vision_key) else "disabled",
                requires_key=True,
                configured=cfg.has_serpapi_key or cfg.has_google_vision_key,
                detail=(
                    "Ready on-demand (SerpApi Google Lens"
                    + (" + Google Cloud Vision)" if cfg.has_google_vision_key else ")")
                    if cfg.has_serpapi_key
                    else (
                        "Ready on-demand (Google Cloud Vision Web Detection)"
                        if cfg.has_google_vision_key
                        else "On-demand only: add free SerpApi/Vision key in AI Settings, or use $0 Copy & Open lens.google.com"
                    )
                ),
            ),
            ProviderStatusItem(
                id="streetlevel_plugin",
                name="Streetlevel Multi-Region Plugin",
                status="ready" if sl_active else "disabled",
                requires_key=False,
                configured=sl_active,
                detail=sl_detail,
            ),
            ProviderStatusItem(
                id="local_pytorch_vpr",
                name="PyTorch VPR + LightGlue",
                status="ready" if local_any_ready else "disabled",
                requires_key=False,
                configured=local_any_ready,
                detail=local_detail,
            ),
        ]
        return ProvidersStatusResponse(providers=items)

    @router.get("/geo/search-global")
    async def geo_search_global(
        q: str = Query(min_length=2, max_length=160),
        limit: int = Query(default=6, ge=1, le=10),
    ) -> dict[str, object]:
        """Global geocoding search across the entire globe (countries, cities, streets, landmarks, mountains)."""
        cleaned = q.strip()
        results: list[dict[str, object]] = []
        seen_keys: set[str] = set()
        headers = {"User-Agent": cfg.http_user_agent, "Accept-Language": "en"}

        async with httpx.AsyncClient(timeout=6.0, headers=headers) as client:
            # 1. Photon (Komoot/OSM) — very fast global autocomplete for cities, streets, mountains, landmarks
            try:
                resp = await client.get(
                    "https://photon.komoot.io/api/",
                    params={"q": cleaned, "limit": str(limit), "lang": "en"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for feat in data.get("features") or []:
                        coords = (feat.get("geometry") or {}).get("coordinates") or []
                        if len(coords) < 2:
                            continue
                        lng_f, lat_f = float(coords[0]), float(coords[1])
                        props = feat.get("properties") or {}
                        name = str(props.get("name") or props.get("street") or props.get("city") or "").strip()
                        if not name:
                            continue
                        sub_parts = [
                            str(props.get(k) or "").strip()
                            for k in ("street", "city", "county", "state", "country")
                            if props.get(k) and str(props.get(k)).strip().lower() != name.lower()
                        ]
                        sublabel = ", ".join(dict.fromkeys(sub_parts))
                        ext = props.get("extent")
                        bbox: list[float] | None = None
                        if isinstance(ext, list) and len(ext) == 4:
                            try:
                                # Photon extent is [minLng, maxLat, maxLng, minLat]
                                w_b, n_b, e_b, s_b = (float(x) for x in ext)
                                bbox = [min(w_b, e_b), min(s_b, n_b), max(w_b, e_b), max(s_b, n_b)]
                            except (TypeError, ValueError):
                                bbox = None
                        key = f"{name.lower()}|{round(lat_f, 3)}|{round(lng_f, 3)}"
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        results.append(
                            {
                                "id": f"photon_{len(results)}_{round(lat_f, 4)}_{round(lng_f, 4)}",
                                "name": name,
                                "label": f"{name}, {sublabel}" if sublabel else name,
                                "sublabel": sublabel,
                                "kind": str(props.get("osm_value") or props.get("type") or "place"),
                                "lat": round(lat_f, 6),
                                "lng": round(lng_f, 6),
                                "bbox": bbox,
                            }
                        )
            except Exception:
                pass

            # 2. Nominatim fallback when Photon returned < 2 results (exact street addresses & obscure places)
            if len(results) < 2:
                try:
                    resp = await client.get(
                        "https://nominatim.openstreetmap.org/search",
                        params={"q": cleaned, "format": "jsonv2", "limit": str(limit), "addressdetails": "1"},
                    )
                    if resp.status_code == 200:
                        for item in resp.json() or []:
                            lat_f = float(item["lat"])
                            lng_f = float(item["lon"])
                            disp = str(item.get("display_name") or "").strip()
                            short = str(item.get("name") or disp.split(",")[0]).strip()
                            sub = ", ".join(p.strip() for p in disp.split(",")[1:4] if p.strip())
                            bb_raw = item.get("boundingbox")
                            bbox = None
                            if isinstance(bb_raw, list) and len(bb_raw) == 4:
                                try:
                                    s_b, n_b, w_b, e_b = (float(x) for x in bb_raw)
                                    bbox = [w_b, s_b, e_b, n_b]
                                except (TypeError, ValueError):
                                    bbox = None
                            key = f"{short.lower()}|{round(lat_f, 3)}|{round(lng_f, 3)}"
                            if key in seen_keys:
                                continue
                            seen_keys.add(key)
                            results.append(
                                {
                                    "id": f"nom_{item.get('place_id', len(results))}",
                                    "name": short,
                                    "label": disp or short,
                                    "sublabel": sub,
                                    "kind": str(item.get("type") or item.get("class") or "place"),
                                    "lat": round(lat_f, 6),
                                    "lng": round(lng_f, 6),
                                    "bbox": bbox,
                                }
                            )
                except Exception:
                    pass

        return {"query": cleaned, "results": results[:limit]}

    @router.get("/geo/search-areas", response_model=GeoAreaSearchResponse)
    async def geo_search_areas(
        q: str = Query(min_length=2, max_length=120),
        scope: Literal["all", "region", "city"] = Query(default="all"),
        limit: int = Query(default=6, ge=1, le=10),
    ) -> GeoAreaSearchResponse:
        """Search for a region or city along with its administrative GeoJSON polygon for Specific Search."""
        raw_areas = await search_admin_areas(
            q,
            scope=scope,
            limit=limit,
            user_agent=cfg.http_user_agent,
        )
        return GeoAreaSearchResponse(
            query=q,
            scope=scope,
            areas=[GeoAreaOption.model_validate(a) for a in raw_areas],
        )

    @router.get("/geo/area-at", response_model=GeoAreaPointResponse)
    async def geo_area_at(
        lat: float = Query(ge=-85.0, le=85.0),
        lng: float = Query(ge=-180.0, le=180.0),
        scope: Literal["region", "city"] = Query(default="region"),
        zoom: float = Query(default=5.0, ge=0.0, le=22.0),
    ) -> GeoAreaPointResponse:
        """Resolve the region or city under the map cursor (hover highlight)."""
        raw_area = await resolve_area_at_point(
            lat,
            lng,
            scope=scope,
            map_zoom=zoom,
            user_agent=cfg.http_user_agent,
        )
        return GeoAreaPointResponse(
            area=GeoAreaOption.model_validate(raw_area) if raw_area is not None else None
        )

    @router.post(
        "/investigate",
        response_model=InvestigationStartResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def start_investigation(
        image: UploadFile = File(...),
        model_config_raw: str | None = Form(default=None, alias="model_config"),
        extra_images: list[UploadFile] | None = File(default=None),
        extra_proximities_raw: str | None = Form(default=None, alias="extra_proximities"),
        predefined_area_raw: str | None = Form(default=None, alias="predefined_area"),
    ) -> InvestigationStartResponse:
        override: ModelConfigOverride | None = None
        if model_config_raw and model_config_raw.strip():
            try:
                override = ModelConfigOverride.model_validate(json.loads(model_config_raw))
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Invalid model_config JSON: {exc}",
                ) from exc

        predefined_area: PredefinedSearchArea | None = None
        if predefined_area_raw and predefined_area_raw.strip():
            try:
                predefined_area = PredefinedSearchArea.model_validate(json.loads(predefined_area_raw))
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Invalid predefined_area JSON: {exc}",
                ) from exc

        extra_keys = (
            parse_api_key_list(override.api_keys, placeholder="your_gemini_api_key_here")
            if override
            else []
        )
        extra_paid_key = (override.paid_api_key or "").strip() if override else ""
        extra_or_keys = (
            parse_api_key_list(override.openrouter_api_keys, placeholder="your_openrouter_api_key_here")
            if override
            else []
        )
        has_gemini_any = cfg.has_gemini_key or bool(extra_keys) or gw._injected_clients is not None  # noqa: SLF001
        has_paid_any = (
            cfg.has_paid_gemini_key
            or bool(extra_paid_key)
            or gw._injected_paid_client is not None  # noqa: SLF001
        )
        has_or_any = cfg.has_openrouter_key or bool(extra_or_keys)
        if not has_gemini_any and not has_paid_any and not has_or_any:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No Gemini (free or paid) or OpenRouter API key configured (.env or AI Settings).",
            )

        raw_bytes = await image.read()
        max_bytes = cfg.max_upload_mb * 1024 * 1024
        if len(raw_bytes) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image too large (max {cfg.max_upload_mb} MB).",
            )

        try:
            prepared = await asyncio.to_thread(prepare_investigation_image, raw_bytes)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid or unreadable image: {exc}",
            ) from exc

        resolved_cfg = cfg.resolve_model_config(override)
        # Interactive cycle-by-cycle mode: each launch runs 1 controlled cycle then hands control back to the user
        if override is None or override.max_cycles is None:
            resolved_cfg.max_cycles = 1

        if is_paid_only_gemini_model(resolved_cfg.reasoning_model):
            resolved_cfg.use_paid_api = True
        wants_paid = resolved_cfg.use_paid_api or is_paid_only_gemini_model(resolved_cfg.reasoning_model)
        if wants_paid and not has_paid_any:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"The Paid API (Tier 1) / {resolved_cfg.reasoning_model} option requires a paid Gemini API key. "
                    "Add your key in AI Settings or via GEMINI_PAID_API_KEY in .env."
                ),
            )

        session = store.create_session(
            filename=image.filename or "upload.jpg",
            config=resolved_cfg,
            original_bytes=prepared.original_bytes,
            original_ext=prepared.original_ext,
            original_media_type=prepared.original_media_type,
            gemini_jpeg_bytes=prepared.gemini_jpeg_bytes,
        )
        session.api_keys = extra_keys
        session.paid_api_key = extra_paid_key or None
        session.openrouter_api_keys = extra_or_keys
        if not has_gemini_any and not has_paid_any and has_or_any and not is_openrouter_model(session.state.active_reasoning_model):
            session.state.active_reasoning_model = f"{DEFAULT_OPENROUTER_FREE_FALLBACKS[0]} (OpenRouter)"
        elif is_openrouter_model(session.state.active_reasoning_model):
            session.state.active_reasoning_model = f"{session.state.active_reasoning_model} (OpenRouter)"
        elif (wants_paid or not has_gemini_any) and has_paid_any:
            session.state.active_reasoning_model = f"{session.state.active_reasoning_model} (Paid · Tier 1)"
        session.state.predefined_area = predefined_area

        initial_focus_constraint: dict[str, object] | None = None
        if predefined_area is not None:
            # A Specific Search (predefined Region or City) starts directly at Cycle 2
            # (District / Zone + Venn spatial intersection inside the chosen area), since Cycle 1 is already established!
            session.state.current_cycle = 2
            session.state.zone_history.append(
                GeoZone(
                    level=(
                        "district"
                        if predefined_area.area_type == "circle"
                        else ("city" if predefined_area.area_type == "city" else "region")
                    ),
                    label=predefined_area.label,
                    center_lat=predefined_area.lat,
                    center_lng=predefined_area.lng,
                    radius_km=max(0.15, round(predefined_area.radius_m / 1000.0, 2)),
                )
            )
            initial_focus_constraint = {
                "target_stage": "district",
                "focus_label": predefined_area.label,
                "focus_lat": predefined_area.lat,
                "focus_lng": predefined_area.lng,
                "focus_radius_m": predefined_area.radius_m,
                "predefined_area_type": predefined_area.area_type,
                "predefined_bbox": predefined_area.bbox,
            }

        # Register any additional photos submitted right from Cycle 1 (max 4)
        parsed_proximities: list[str] = []
        if extra_proximities_raw and extra_proximities_raw.strip():
            try:
                raw_prox = json.loads(extra_proximities_raw)
                if isinstance(raw_prox, list):
                    parsed_proximities = [str(p) for p in raw_prox]
            except Exception:
                parsed_proximities = []

        additional_ctx_images: list[ExtraQueryImage] = []
        for idx_ex, ex_upload in enumerate((extra_images or [])[:4]):
            ex_bytes = await ex_upload.read()
            if not ex_bytes or len(ex_bytes) > max_bytes:
                continue
            try:
                ex_prep = await asyncio.to_thread(prepare_investigation_image, ex_bytes)
            except Exception:
                continue
            raw_p = parsed_proximities[idx_ex] if idx_ex < len(parsed_proximities) else "within_500m"
            prox: PhotoProximityRelation = "exact_spot" if raw_p == "exact_spot" else "within_500m"
            ex_item = store.add_additional_photo(
                session.state.investigation_id,
                filename=ex_upload.filename or f"extra_{idx_ex + 2}.jpg",
                proximity=prox,
                original_bytes=ex_prep.original_bytes,
                original_media_type=ex_prep.original_media_type,
                gemini_jpeg_bytes=ex_prep.gemini_jpeg_bytes,
                exif=ex_prep.exif,
            )
            additional_ctx_images.append(ExtraQueryImage(item=ex_item, gemini_bytes=ex_prep.gemini_jpeg_bytes))

        agent_ctx = AgentContext(
            state=session.state,
            event_bus=session.event_bus,
            gateway=gw,
            gemini_image_bytes=prepared.gemini_jpeg_bytes,
            full_res_image_bytes=prepared.original_bytes,
            additional_images=additional_ctx_images,
            imagery_aggregator=aggregator,
            session_store=store,
            tool_bundle=tools,
            cancel_event=session.cancel_event,
            http_user_agent=cfg.http_user_agent,
            api_keys=extra_keys,
            paid_api_key=session.paid_api_key,
            openrouter_api_keys=extra_or_keys,
            focus_constraint=initial_focus_constraint,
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
            raise HTTPException(status_code=404, detail="Investigation not found or expired.")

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
            raise HTTPException(status_code=404, detail="Investigation not found or expired.")
        return session.state

    @router.post("/investigations/{investigation_id}/cancel")
    async def cancel_investigation(investigation_id: str) -> dict[str, str]:
        cancelled = await store.cancel(investigation_id)
        if not cancelled:
            raise HTTPException(status_code=404, detail="Investigation not found or expired.")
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
        """Interactive post-result drilldown: City -> District -> Exact street with thinking level & time budget."""
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Investigation not found or expired.")
        if session.state.forensic_report is None or session.state.exif is None:
            raise HTTPException(
                status_code=409,
                detail="Initial forensic extraction must complete before drilling down into a zone.",
            )
        if session.task is not None and not session.task.done():
            raise HTTPException(status_code=409, detail="An analysis pass is already running on this investigation.")

        ov = payload.model_config_override or ModelConfigOverride()
        extra_keys = (
            parse_api_key_list(ov.api_keys, placeholder="your_gemini_api_key_here")
            or session.api_keys
        )
        extra_paid_key = (ov.paid_api_key or "").strip() or session.paid_api_key
        extra_or_keys = (
            parse_api_key_list(ov.openrouter_api_keys, placeholder="your_openrouter_api_key_here")
            or session.openrouter_api_keys
        )
        session.api_keys = extra_keys
        session.paid_api_key = extra_paid_key
        session.openrouter_api_keys = extra_or_keys
        session.state.is_final_locked = False

        # "Retry this cycle excluding false results" mode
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

        next_reasoning = (ov.reasoning_model or session.state.config.reasoning_model).strip()
        next_use_paid = (
            ov.use_paid_api
            if ov.use_paid_api is not None
            else session.state.config.use_paid_api
        )
        if is_paid_only_gemini_model(next_reasoning):
            next_use_paid = True
        has_paid_drill = (
            cfg.has_paid_gemini_key
            or bool(extra_paid_key)
            or gw._injected_paid_client is not None  # noqa: SLF001
        )
        if next_use_paid and not has_paid_drill:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"The Paid API (Tier 1) / {next_reasoning} option requires a paid Gemini API key. "
                    "Add your key in AI Settings or via GEMINI_PAID_API_KEY in .env."
                ),
            )

        # Update effective config with post-result choices (thinking level + time budget)
        updated_cfg = session.state.config.model_copy(
            update={
                "reasoning_model": next_reasoning,
                "fast_model": (ov.fast_model or session.state.config.fast_model).strip(),
                "fallback_model": (ov.fallback_model or session.state.config.fallback_model).strip(),
                "thinking_level": payload.thinking_level,
                "time_budget_seconds": payload.time_budget_seconds,
                "use_paid_api": next_use_paid,
                "enable_search_grounding": (
                    ov.enable_search_grounding
                    if ov.enable_search_grounding is not None
                    else session.state.config.enable_search_grounding
                ),
            }
        )
        session.state.config = updated_cfg
        if is_openrouter_model(next_reasoning):
            session.state.active_reasoning_model = f"{next_reasoning} (OpenRouter)"
        elif next_use_paid and has_paid_drill:
            session.state.active_reasoning_model = f"{next_reasoning} (Paid · Tier 1)"
        else:
            session.state.active_reasoning_model = next_reasoning
        session.cancel_event.clear()
        session.event_bus.reopen()

        if payload.custom_circle_aoi and session.state.current_cycle >= 3:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Tactical circle search (<= 25 km) is only available before Cycle 1 and between Cycles 1-2 and 2-3.",
            )

        focus_constraint: dict[str, object] | None = None
        if payload.mode == "continue_zone" and payload.focus_lat is not None and payload.focus_lng is not None:
            effective_radius_m = (
                min(25_000.0, max(150.0, float(payload.focus_radius_m)))
                if payload.custom_circle_aoi
                else float(payload.focus_radius_m)
            )
            focus_constraint = {
                "target_stage": payload.target_stage,
                "focus_label": payload.focus_label or "Selected zone",
                "focus_lat": payload.focus_lat,
                "focus_lng": payload.focus_lng,
                "focus_radius_m": effective_radius_m,
            }
            if payload.custom_circle_aoi:
                focus_constraint["predefined_area_type"] = "circle"
                focus_constraint["custom_circle_aoi"] = True
                session.state.predefined_area = PredefinedSearchArea(
                    id=f"circle_{round(payload.focus_lat, 4)}_{round(payload.focus_lng, 4)}",
                    label=payload.focus_label or f"Tactical AOI ({effective_radius_m / 1000:.1f} km)",
                    short_name=f"AOI · {effective_radius_m / 1000:.1f} km",
                    area_type="circle",
                    lat=payload.focus_lat,
                    lng=payload.focus_lng,
                    radius_m=effective_radius_m,
                )
        elif payload.mode == "retry_exclude":
            focus_constraint = {"target_stage": payload.target_stage}
            if session.state.predefined_area is not None:
                pa = session.state.predefined_area
                focus_constraint.update(
                    {
                        "focus_label": pa.label,
                        "focus_lat": pa.lat,
                        "focus_lng": pa.lng,
                        "focus_radius_m": pa.radius_m,
                        "predefined_area_type": pa.area_type,
                        "predefined_bbox": pa.bbox,
                    }
                )

        gemini_bytes = session.gemini_image_path.read_bytes()
        full_bytes = session.original_image_path.read_bytes() if session.original_image_path.is_file() else None
        extra_loaded = [
            ExtraQueryImage(item=ex_item, gemini_bytes=ex_gbytes)
            for ex_item, ex_gbytes in store.load_additional_gemini_images(investigation_id)
        ]
        agent_ctx = AgentContext(
            state=session.state,
            event_bus=session.event_bus,
            gateway=gw,
            gemini_image_bytes=gemini_bytes,
            full_res_image_bytes=full_bytes,
            additional_images=extra_loaded,
            imagery_aggregator=aggregator,
            session_store=store,
            tool_bundle=tools,
            cancel_event=session.cancel_event,
            http_user_agent=cfg.http_user_agent,
            api_keys=extra_keys,
            paid_api_key=session.paid_api_key,
            openrouter_api_keys=extra_or_keys,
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
        """Lock the chosen candidate as the Final Result (hides the temporary uncertainty circle)."""
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Investigation not found or expired.")

        session.state.is_final_locked = True
        if payload.candidate_id and session.state.verdict is not None:
            chosen = next((c for c in session.state.candidates if c.id == payload.candidate_id), None)
            if chosen is not None:
                verdict = session.state.verdict
                prev_cand_id = verdict.best_candidate_id
                matched_verif = next(
                    (v for v in reversed(session.state.verifications) if v.candidate_id == chosen.id),
                    None,
                )
                verdict.lat = chosen.lat
                verdict.lng = chosen.lng
                verdict.estimated_error_m = max(5.0, float(chosen.uncertainty_radius_m))
                verdict.location_label = chosen.name
                verdict.country = chosen.country
                verdict.region = chosen.region
                verdict.city = chosen.city
                verdict.address_or_street = chosen.street_hint
                verdict.best_candidate_id = chosen.id
                if chosen.rationale and (chosen.id != prev_cand_id or not verdict.summary.strip()):
                    verdict.summary = chosen.rationale
                if matched_verif is not None:
                    verdict.visual_match_score = matched_verif.visual_match_score
                    verdict.best_evidence_photo = matched_verif.best_photo
                    verdict.street_coverage_available = matched_verif.street_coverage_found
                else:
                    verdict.visual_match_score = 0
                    verdict.best_evidence_photo = None
                    verdict.street_coverage_available = False

                if matched_verif is not None and matched_verif.visual_match_score >= 65:
                    calibrated_conf = max(10, min(99, int(matched_verif.visual_match_score)))
                elif (
                    matched_verif is not None
                    and matched_verif.street_coverage_found
                    and matched_verif.visual_match_score < 40
                ):
                    calibrated_conf = max(10, min(40, int(matched_verif.visual_match_score)))
                else:
                    prior_cap = 78 if chosen.source != "visual_reasoning" else 62
                    calibrated_conf = max(10, min(prior_cap, int(round(float(chosen.prior_confidence) * 100))))

                if chosen.id != prev_cand_id:
                    verdict.confidence_score = calibrated_conf
                elif matched_verif is None or matched_verif.visual_match_score < 65:
                    verdict.confidence_score = min(verdict.confidence_score, calibrated_conf)

                heading_deg: float | None = None
                if matched_verif is not None and matched_verif.best_photo is not None:
                    heading_deg = getattr(matched_verif.best_photo, "heading_deg", None)
                    if heading_deg is None:
                        heading_deg = matched_verif.best_photo.compass_angle_deg
                if heading_deg is None and session.state.forensic_report is not None:
                    heading_deg = session.state.forensic_report.estimated_camera_heading_deg
                if heading_deg is None and session.state.exif is not None:
                    heading_deg = session.state.exif.gps_img_direction_deg
                verdict.verification_links = build_verification_links(
                    chosen.lat,
                    chosen.lng,
                    heading_deg=heading_deg,
                )

        return session.state

    @router.post(
        "/investigations/{investigation_id}/extra-photos",
        response_model=AdditionalPhotoItem,
        status_code=status.HTTP_201_CREATED,
    )
    async def add_extra_photo(
        investigation_id: str,
        image: UploadFile = File(...),
        proximity: PhotoProximityRelation = Form(default="within_500m"),
    ) -> AdditionalPhotoItem:
        """Add an additional photo (exact same spot or < 500 m) during an investigation."""
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Investigation not found or expired.")
        if len(session.state.additional_photos) >= 4:
            raise HTTPException(status_code=400, detail="Maximum 4 additional photos per investigation.")

        raw_bytes = await image.read()
        max_bytes = cfg.max_upload_mb * 1024 * 1024
        if not raw_bytes or len(raw_bytes) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Empty or oversized image (max {cfg.max_upload_mb} MB).",
            )
        try:
            prepared = await asyncio.to_thread(prepare_investigation_image, raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid or unreadable image: {exc}") from exc

        return store.add_additional_photo(
            investigation_id,
            filename=image.filename or "extra.jpg",
            proximity=proximity,
            original_bytes=prepared.original_bytes,
            original_media_type=prepared.original_media_type,
            gemini_jpeg_bytes=prepared.gemini_jpeg_bytes,
            exif=prepared.exif,
        )

    @router.patch(
        "/investigations/{investigation_id}/extra-photos/{photo_id}",
        response_model=AdditionalPhotoItem,
    )
    async def update_extra_photo_proximity(
        investigation_id: str,
        photo_id: str,
        payload: ExtraPhotoProximityRequest,
    ) -> AdditionalPhotoItem:
        """Update the proximity relation ('exact_spot' vs 'within_500m') of an additional photo."""
        updated = store.update_additional_photo_proximity(investigation_id, photo_id, payload.proximity)
        if updated is None:
            raise HTTPException(status_code=404, detail="Investigation or additional photo not found.")
        return updated

    @router.delete("/investigations/{investigation_id}/extra-photos/{photo_id}")
    async def delete_extra_photo(investigation_id: str, photo_id: str) -> dict[str, object]:
        """Remove an additional photo from the session."""
        removed = store.remove_additional_photo(investigation_id, photo_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Investigation or additional photo not found.")
        return {"removed": True, "photo_id": photo_id}

    @router.post("/investigations/{investigation_id}/rollback-cycle", response_model=InvestigationState)
    async def rollback_investigation_cycle(investigation_id: str) -> InvestigationState:
        """Cleanly roll back one cycle (e.g. Cycle 3 -> Cycle 2 or Cycle 2 -> Cycle 1)."""
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Investigation not found or expired.")
        if session.task is not None and not session.task.done():
            raise HTTPException(
                status_code=409,
                detail="Cannot roll back while a cycle is currently running.",
            )
        min_cycle = 2 if session.state.predefined_area is not None else 1
        if session.state.current_cycle <= min_cycle:
            raise HTTPException(
                status_code=400,
                detail=f"Already at Cycle {min_cycle} (initial cycle for this investigation).",
            )

        target_cycle = max(min_cycle, session.state.current_cycle - 1)
        state = session.state
        state.candidates = [c for c in state.candidates if c.cycle <= target_cycle]
        state.verifications = [v for v in state.verifications if v.cycle <= target_cycle]
        state.web_searches = [w for w in state.web_searches if w.cycle <= target_cycle]
        state.overpass_queries = [q for q in state.overpass_queries if q.cycle <= target_cycle]
        state.critiques = [cr for cr in state.critiques if cr.cycle <= target_cycle]
        state.reverse_image_samples = [s for s in state.reverse_image_samples if s.cycle <= target_cycle]
        state.adversarial_audits = [a for a in state.adversarial_audits if a.cycle <= target_cycle]
        if state.intersection_overlay is not None and state.intersection_overlay.cycle > target_cycle:
            state.intersection_overlay = None
        state.current_cycle = target_cycle
        state.is_final_locked = False
        state.status = "completed"
        state.error_message = None

        # Restore a consistent verdict aligned with the top candidate of the restored cycle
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
            verif = next((v for v in reversed(state.verifications) if v.candidate_id == top.id), None)
            latest_audit = state.adversarial_audits[-1] if state.adversarial_audits else None
            heading = (
                state.forensic_report.estimated_camera_heading_deg
                if state.forensic_report is not None
                else None
            )
            if heading is None and verif is not None and verif.best_photo is not None:
                heading = verif.best_photo.compass_angle_deg
            if verif is not None and verif.visual_match_score >= 65:
                restored_conf = max(10, min(99, verif.visual_match_score))
            elif verif is not None and verif.street_coverage_found and verif.visual_match_score < 40:
                restored_conf = max(10, min(40, verif.visual_match_score))
            else:
                prior_cap = 78 if top.source != "visual_reasoning" else 62
                restored_conf = max(10, min(prior_cap, int(round(top.prior_confidence * 100))))
            causal_summary = (
                state.forensic_report.causal_scene.scene_activity_narrative.strip()
                if (
                    state.forensic_report is not None
                    and state.forensic_report.causal_scene is not None
                    and state.forensic_report.causal_scene.scene_activity_narrative
                    and state.forensic_report.causal_scene.scene_activity_narrative.strip()
                )
                else None
            )
            state.verdict = FinalVerdict(
                lat=top.lat,
                lng=top.lng,
                estimated_error_m=max(5.0, top.uncertainty_radius_m),
                confidence_score=restored_conf,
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
                caveats=[f"Rollback to Cycle #{state.current_cycle} requested by analyst."],
                ach_verdict=latest_audit.overall_verdict if latest_audit else None,
                provenance_score=(
                    int(round(latest_audit.provenance_verified_ratio * 100)) if latest_audit else None
                ),
                causal_scene_summary=causal_summary,
                verification_links=build_verification_links(top.lat, top.lng, heading_deg=heading),
            )
        else:
            state.verdict = None

        return state

    @router.post("/reverse-image/google-lens", response_model=GoogleLensSearchResponse)
    async def google_lens_reverse_search(
        image: UploadFile | None = File(default=None),
        investigation_id: str | None = Form(default=None),
        crop_bbox: str | None = Form(default=None),
        search_type: Literal["all", "exact_matches", "visual_matches"] = Form(default="all"),
        engine: Literal["auto", "serpapi_lens", "google_vision"] = Form(default="auto"),
        serpapi_api_key: str | None = Form(default=None),
        google_vision_api_key: str | None = Form(default=None),
    ) -> GoogleLensSearchResponse:
        """
        100% user-triggered on-demand Google Lens / Google Cloud Vision reverse image search.
        Works at ANY time: before Cycle 1 (with an uploaded image), during a cycle, between cycles,
        or after Final Result. Never invoked automatically by any agent.
        """
        session = store.get(investigation_id) if investigation_id else None
        raw_bytes: bytes | None = None
        max_bytes = cfg.max_upload_mb * 1024 * 1024

        if image is not None:
            raw_bytes = await image.read()
            if not raw_bytes:
                raw_bytes = None
            elif len(raw_bytes) > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Image too large (max {cfg.max_upload_mb} MB).",
                )

        if raw_bytes is None and session is not None:
            if session.original_image_path.is_file():
                raw_bytes = session.original_image_path.read_bytes()
            elif session.gemini_image_path.is_file():
                raw_bytes = session.gemini_image_path.read_bytes()

        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide an image file or an active investigation_id to run Google Lens.",
            )

        parsed_bbox: list[int] | None = None
        if crop_bbox and crop_bbox.strip():
            try:
                raw_box = json.loads(crop_bbox)
                if isinstance(raw_box, list) and len(raw_box) == 4:
                    parsed_bbox = [int(round(float(v))) for v in raw_box]
            except Exception:
                parsed_bbox = None

        eff_serpapi = (serpapi_api_key or "").strip() or cfg.serpapi_api_key.strip()
        eff_vision = (google_vision_api_key or "").strip() or cfg.google_vision_api_key.strip()

        try:
            response, new_samples = await run_google_lens_search(
                image_bytes=raw_bytes,
                crop_bbox_0_1000=parsed_bbox,
                search_type=search_type,
                engine_preference=engine,
                serpapi_api_key=eff_serpapi,
                google_vision_api_key=eff_vision,
                investigation_id=session.state.investigation_id if session is not None else None,
                current_cycle=session.state.current_cycle if session is not None else 1,
                session_store=store if session is not None else None,
                user_agent=cfg.http_user_agent,
            )
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        if session is not None and new_samples:
            existing_by_url = {s.page_url: s for s in session.state.reverse_image_samples}
            merged = list(session.state.reverse_image_samples)
            for s in new_samples:
                if s.page_url not in existing_by_url:
                    merged.append(s)
                    existing_by_url[s.page_url] = s
            merged.sort(
                key=lambda s: (
                    2 if s.user_decision == "confirmed" else (0 if s.user_decision == "rejected" else 1),
                    1 if s.match_type == "exact_match" else 0,
                    s.similarity_score,
                ),
                reverse=True,
            )
            session.state.reverse_image_samples = merged[:15]
            if not session.event_bus.is_closed:
                session.event_bus.emit(
                    "reverse_samples_ready",
                    {"samples": [s.model_dump(mode="json") for s in session.state.reverse_image_samples]},
                    agent="UserAnalyst",
                    cycle=session.state.current_cycle,
                )

        return response

    @router.post("/investigations/{investigation_id}/reverse-samples/{sample_id}")
    async def update_reverse_sample_decision(
        investigation_id: str,
        sample_id: str,
        payload: ReverseSampleDecisionRequest,
    ):
        """Allow the user to confirm ('exact match / include') or reject a reverse-search sample."""
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Investigation not found or expired.")

        sample = next((s for s in session.state.reverse_image_samples if s.id == sample_id), None)
        if sample is None:
            raise HTTPException(status_code=404, detail="Reverse image search sample not found.")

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
                    label=f"Rejected reverse-search sample: {sample.extracted_location or sample.title}",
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
            raise HTTPException(status_code=404, detail="Investigation image not found or expired.")
        return FileResponse(
            path=session.original_image_path,
            media_type=session.original_media_type,
            headers={"Cache-Control": "private, max-age=1800"},
        )

    @router.get("/investigations/{investigation_id}/photos/{photo_id}")
    async def get_street_photo_proxy(investigation_id: str, photo_id: str) -> FileResponse:
        """Secure proxy by internal ID only (no arbitrary ?url= allowed)."""
        resolved = store.resolve_photo(investigation_id, photo_id)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Street-level photo not found or expired.")
        path, media_type = resolved
        return FileResponse(
            path=path,
            media_type=media_type,
            headers={"Cache-Control": "private, max-age=1800"},
        )

    @router.post("/keys/test", response_model=KeyTestResponse)
    async def test_configured_api_keys(payload: KeyTestRequest) -> KeyTestResponse:
        """
        Probe all configured Gemini Free, Gemini Paid Tier 1, and OpenRouter keys concurrently.
        Returns exact rotation indices (#1..#N), last-4-char suffixes, status, and shared projects
        without ever echoing or storing raw API keys.
        """
        data = await test_api_keys_pool(
            settings=cfg,
            ui_gemini_keys=payload.api_keys,
            ui_paid_gemini_key=payload.paid_api_key,
            ui_openrouter_keys=payload.openrouter_api_keys,
            model=payload.model,
            include_env_keys=payload.include_env_keys,
        )
        return KeyTestResponse.model_validate(data)

    @router.get("/investigations/{investigation_id}/export")
    async def export_investigation(
        investigation_id: str,
        format: Literal["markdown", "json"] = Query(default="markdown"),
    ):
        session = store.get(investigation_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Investigation not found or expired.")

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
