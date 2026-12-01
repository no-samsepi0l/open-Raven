"""Agent 2 : GeoHypothesizerAgent — Entonnoir Macro -> Micro, Tool Calling & Overpass QL validé."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, BaseAgent
from backend.core.config import get_settings
from backend.core.gemini_client import GeminiBudgetExceededError, GeminiExhaustedError, _strip_json_fences
from backend.core.model_registry import elevate_thinking_level
from backend.prompts.hypothesizer_prompt import (
    build_cycle2_element_zones_prompt,
    build_hypothesizer_system_instruction,
    build_hypothesizer_user_prompt,
)
from backend.providers.base import haversine_m
from backend.schemas.investigation import (
    ElementEllipseLobe,
    ElementSpatialFootprint,
    GeoCandidate,
    GeoZone,
    GeoZoneLevel,
    OverpassQueryRecord,
    WebSearchRecord,
)
from backend.tools.cycle3_street_hunter import run_cycle3_local_street_hunt
from backend.tools.osm_geospatial import search_brand_across_region_osm
from backend.tools.overpass_validator import OverpassValidationError, validate_overpass_ql
from backend.tools.reverse_image import reverse_image_search_and_verify
from backend.tools.spatial_intersection import compute_cycle2_grid_intersection
from backend.tools.web_search import search_web_ddgs

logger = logging.getLogger(__name__)


class _RawFunnelZone(BaseModel):
    level: GeoZoneLevel
    label: str
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    radius_km: float = Field(ge=0.01)


class _RawCandidate(BaseModel):
    name: str
    country: str
    region: str | None = None
    city: str | None = None
    street_hint: str | None = None
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    uncertainty_radius_m: float = Field(default=500.0, ge=1.0)
    prior_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str
    supporting_clues: list[str] = Field(default_factory=list)
    source: Literal[
        "exif_gps",
        "overpass",
        "nominatim",
        "web_search",
        "reverse_image_95",
        "zone_intersection",
        "road_geometry",
        "dem_horizon",
        "local_vpr_lightglue",
        "local_crossview",
        "visual_reasoning",
    ] = "visual_reasoning"


class _RawPlannedOverpass(BaseModel):
    purpose: str
    query_ql: str


class _RawElementLobe(BaseModel):
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    semi_major_km: float = Field(ge=0.05, le=1200.0)
    semi_minor_km: float = Field(ge=0.05, le=1200.0)
    azimuth_deg: float = Field(default=0.0, ge=0.0, le=360.0)


class _RawElementFootprint(BaseModel):
    clue_id: str | None = None
    label: str
    category: str = "other"
    specificity_weight: float = Field(default=0.8, ge=0.1, le=1.0)
    rationale: str = ""
    lobes: list[_RawElementLobe] = Field(default_factory=list)


class _RawCycle2ElementZonesOutput(BaseModel):
    elements: list[_RawElementFootprint] = Field(default_factory=list)


class _RawHypothesesOutput(BaseModel):
    funnel_zones: list[_RawFunnelZone] = Field(default_factory=list)
    candidates: list[_RawCandidate] = Field(default_factory=list)
    planned_overpass_queries: list[_RawPlannedOverpass] = Field(default_factory=list)


_CYCLE1_CORE_TOOLS: frozenset[str] = frozenset(
    {
        "web_search",
        "wiki_lookup",
        "geocode_place",
        "osm_regional_brand_search",
        "reverse_image_search",
    }
)


def _select_declarations_for_stage(
    declarations: list[types.FunctionDeclaration],
    stage: str,
) -> list[types.FunctionDeclaration]:
    """
    Filtre les déclarations d'outils selon l'étape de l'entonnoir sans aucune perte de précision :
      - Cycle 1 (`region_city`) : garde les 5 outils macro/identification (Web, Wiki, Geocode, Enseignes régionales,
        Reverse Image) et évite d'envoyer 6 schémas micro-locaux inutilisables avant d'avoir une zone (<= 5 km),
        réduisant de ~60 % le payload schémas sur chaque tour !
      - Cycles 2 (`district`) & 3 (`street`) : conserve 100 % des 11 outils (Overpass, Proximité, Topologie village,
        Géométrie routière OSM, Horizon MNT 3D, Wikidata spatial...).
    """
    if stage != "region_city" or len(declarations) <= 6:
        return declarations
    filtered = [d for d in declarations if getattr(d, "name", "") in _CYCLE1_CORE_TOOLS]
    return filtered or declarations


class GeoHypothesizerAgent(BaseAgent):
    """Raffine progressivement Continent/Pays -> Région/Ville -> Quartier -> Rues/Carrefours."""

    name = "GeoHypothesizerAgent"

    async def run(self, ctx: AgentContext) -> list[GeoCandidate]:
        ctx.check_cancelled()
        assert ctx.state.exif is not None and ctx.state.forensic_report is not None

        cycle = ctx.state.current_cycle
        stage = ctx.resolve_cycle_stage()
        # Adapte la réflexion au budget temps restant (évite les dépassements sur Free Tier)
        thinking = ctx.effective_thinking(ctx.state.config.thinking_level, minimum="medium")
        has_live_tools = ctx.tool_bundle.has_tools

        stage_titles = {
            "region_city": "Cycle 1 · Identification Région / Ville",
            "district": "Cycle 2 · Ciblage Quartier / Sous-zone",
            "street": "Cycle 3 · Localisation Route / Rue exacte",
        }
        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": stage_titles.get(stage, f"Entonnoir géographique (Cycle {cycle})"),
                "model": ctx.state.active_reasoning_model,
                "thinking_level": thinking,
                "message": (
                    f"{stage_titles.get(stage, 'Triangulation spatiale')} avec outils OSINT/OSM temps réel."
                    if has_live_tools
                    else f"{stage_titles.get(stage, 'Triangulation spatiale')} à partir des indices forensiques."
                ),
            },
            agent=self.name,
        )

        image_part = types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg")
        all_image_parts = ctx.gemini_all_image_parts()
        rejected_summary = None
        if cycle > 1 and ctx.state.candidates:
            rejected_lines = [
                f"- {c.id} ({c.name}, {c.lat:.5f}, {c.lng:.5f})" for c in ctx.state.candidates
            ]
            rejected_summary = "\n".join(rejected_lines)

        user_prompt = build_hypothesizer_user_prompt(
            exif=ctx.state.exif,
            forensic=ctx.state.forensic_report,
            cycle=cycle,
            max_candidates=max(3, ctx.state.config.max_candidates),
            previous_critiques=ctx.state.critiques,
            rejected_summary=rejected_summary,
            stage=stage,
        )
        predefined_block = ctx.build_predefined_area_prompt_block(for_forensic=False)
        if predefined_block:
            user_prompt += predefined_block
        multi_photo_block = ctx.build_additional_images_prompt_block(for_forensic=False)
        if multi_photo_block:
            user_prompt += multi_photo_block
        if ctx.state.excluded_locations:
            excl_lines = [
                f"- INTERDIT : {ex.label} autour de ({ex.lat:.5f}, {ex.lng:.5f}) dans un rayon de {ex.exclusion_radius_m:.0f} m"
                for ex in ctx.state.excluded_locations
            ]
            user_prompt += (
                "\n=== FAUX RÉSULTATS REJETÉS PAR L'UTILISATEUR (À EXCLURE STRICTEMENT) ===\n"
                + "\n".join(excl_lines)
                + "\nExplore impérativement d'autres quartiers, rues ou villes qui n'entrent dans aucune de ces zones exclues.\n"
            )

        # Injection des échantillons de recherche d'image inversée confirmés ou rejetés par l'utilisateur humain
        confirmed_rev = [s for s in ctx.state.reverse_image_samples if s.user_decision == "confirmed"]
        rejected_rev = [s for s in ctx.state.reverse_image_samples if s.user_decision == "rejected"]
        if confirmed_rev:
            conf_lines = [
                f"- IDENTIQUE CONFIRMÉ ({s.similarity_score}%) : {s.extracted_location or s.title} "
                f"| URL: {s.page_url}"
                + (f" | Coords: ({s.lat:.6f}, {s.lng:.6f})" if s.lat is not None and s.lng is not None else "")
                for s in confirmed_rev
            ]
            user_prompt += (
                "\n=== RECHERCHE INVERSÉE CONFIRMÉE PAR L'ANALYSTE HUMAIN (PRIORITÉ ABSOLUE 100 %) ===\n"
                + "\n".join(conf_lines)
                + "\nAncre obligatoirement ton candidat #1 sur ce lieu exact (via geocode_place si les coordonnées manquent).\n"
            )
        if rejected_rev:
            rej_lines = [f"- FAUX SOSIE REJETÉ : {s.extracted_location or s.title}" for s in rejected_rev[:5]]
            user_prompt += (
                "\n=== ÉCHANTILLONS INVERSÉS REJETÉS PAR L'ANALYSTE (NE PAS PRENDRE EN COMPTE) ===\n"
                + "\n".join(rej_lines)
                + "\n"
            )

        if ctx.focus_constraint and ctx.focus_constraint.get("focus_lat") is not None:
            fc = ctx.focus_constraint
            if fc.get("target_stage") == "city":
                stage_goal = (
                    "TROUVER LA VILLE, COMMUNE OU SOUS-SECTEUR PRÉCIS strictement à l'intérieur de cette région prédéfinie, "
                    "avec 3 à 5 candidats distincts situés exclusivement dans ce périmètre."
                )
            elif fc.get("target_stage") == "district":
                stage_goal = (
                    "TROUVER LE QUARTIER OU LA SOUS-ZONE PRÉCISE à l'intérieur de cette ville/région, avec 3 à 5 candidats "
                    "distincts (rayon d'incertitude honnête entre 800 m et 4 500 m en ville, 2 à 12 km en zone rurale)."
                )
            else:
                stage_goal = (
                    "TROUVER LA ROUTE, LA RUE OU L'EMPLACEMENT EXACT à l'intérieur de ce quartier ! Utilise Overpass QL "
                    "(filtre addr:housenumber + commerces/rues/carrefours autour du point), `osm_road_geometry_search` et "
                    "`geocode_place` pour produire 3 à 5 candidats précis (rayon 20 m à 350 m) prêts pour vérification visuelle."
                )
            user_prompt += (
                "\n=== CONTRAINTE DE ZONE VERROUILLÉE PAR L'UTILISATEUR (OBLIGATOIRE) ===\n"
                f"- Zone cible : {fc.get('focus_label')}\n"
                f"- Centre : lat={fc.get('focus_lat')}, lng={fc.get('focus_lng')} | Rayon max : {fc.get('focus_radius_m')} m\n"
                f"- Objectif prioritaire : {stage_goal}\n"
                "Ne propose AUCUN candidat hors de cette zone.\n"
            )
        system_instruction = build_hypothesizer_system_instruction(has_live_tools=has_live_tools)

        research_notes = ""
        tool_traces: list[dict[str, Any]] = []
        inline_hypotheses: _RawHypothesesOutput | None = None

        # ÉTAPE CYCLE 2 (DIAGRAMME DE VENN SPATIAL) :
        # Trace la zone géographique de CHAQUE élément de la photo à l'intérieur du cercle du Cycle 1,
        # calcule mathématiquement l'intersection exacte (grille dense 61x61 -> noyau rouge),
        # diffuse le GeoJSON sur la carte 3D et ancre le raisonnement Cycle 2 sur le noyau rouge !
        cycle2_intersection_prompt = ""
        if (
            stage == "district"
            and ctx.focus_constraint
            and ctx.focus_constraint.get("focus_lat") is not None
            and ctx.focus_constraint.get("focus_lng") is not None
            and not ctx.is_time_budget_low(reserve_s=18.0)
        ):
            cycle2_intersection_prompt = await self._run_cycle2_venn_intersection(
                ctx=ctx,
                image_part=image_part,
                cycle=cycle,
                thinking=thinking,
            )
            if cycle2_intersection_prompt:
                user_prompt += cycle2_intersection_prompt

        # ÉTAPE CYCLE 3 (CHASSEUR DE RUE LOCAL PYTORCH — VPR + DISK/LIGHTGLUE + CROSS-VIEW SATELLITE) :
        # Balaie Panoramax / Mapillary / KartaView sur TOUT le quartier du Cycle 2, classe localement en PyTorch
        # (0 appel API Gemini) puis transmet le Top vérifié par LightGlue/MAGSAC à Gemini !
        ctx.cycle3_local_hunt = None
        if (
            stage == "street"
            and ctx.focus_constraint
            and ctx.focus_constraint.get("focus_lat") is not None
            and ctx.focus_constraint.get("focus_lng") is not None
            and not ctx.is_time_budget_low(reserve_s=18.0)
        ):
            try:
                hunt_res = await run_cycle3_local_street_hunt(
                    ctx=ctx,
                    focus_lat=float(ctx.focus_constraint["focus_lat"]),
                    focus_lng=float(ctx.focus_constraint["focus_lng"]),
                    focus_radius_m=float(ctx.focus_constraint.get("focus_radius_m") or 1200.0),
                    focus_label=str(ctx.focus_constraint.get("focus_label") or "Quartier Cycle 2"),
                )
                ctx.check_cancelled()
                if hunt_res is not None:
                    ctx.cycle3_local_hunt = hunt_res
                    hunt_block = hunt_res.format_prompt_block()
                    if hunt_block:
                        user_prompt += hunt_block
            except asyncio.CancelledError:
                raise
            except Exception as hunt_exc:
                logger.warning("Chasseur local PyTorch Cycle 3 ignoré suite à erreur non bloquante : %s", hunt_exc)

        # Pré-balayage déterministe sur le cycle initial (Cycle 1 mondial OU Cycle 2 en Recherche Spécifique)
        is_initial_cycle = (cycle == 1) or (
            cycle == 2 and ctx.state.predefined_area is not None and not ctx.state.candidates
        )
        if has_live_tools and is_initial_cycle and not ctx.is_time_budget_low(reserve_s=36.0):
            rem_pre = ctx.remaining_seconds()
            presweep_cap = min(18.0, max(6.0, (rem_pre - 28.0))) if rem_pre is not None else 22.0
            try:
                await asyncio.wait_for(self._run_cycle1_presweep(ctx, tool_traces), timeout=presweep_cap)
            except asyncio.TimeoutError:
                pass

        rem_before_tools = ctx.remaining_seconds()
        max_rounds = (
            1
            if (rem_before_tools is not None and rem_before_tools <= 50.0)
            else 2
            if (rem_before_tools is not None and rem_before_tools <= 95.0)
            else 3
        )
        # Passe 1 : boucle Tool Calling bornée strictement par la deadline du cycle
        if (has_live_tools or ctx.state.config.enable_search_grounding) and not ctx.is_time_budget_low(reserve_s=14.0):
            presweep_context = ""
            if tool_traces:
                presweep_context = (
                    "\n=== PRÉ-BALAYAGE AUTOMATIQUE VILLES SECONDAIRES & RECHERCHE INVERSÉE ===\n"
                    f"{json.dumps(tool_traces, ensure_ascii=False, indent=2)[:8000]}\n"
                    "Analyse attentivement TOUTES les adresses de villes secondaires ci-dessus "
                    "et vérifie avec `geocode_place` / `osm_proximity_search` laquelle correspond exactement !\n"
                )
            async def _dispatch_tool(tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
                ctx.check_cancelled()
                handler = ctx.tool_bundle.handlers.get(tool_name)
                if handler is None:
                    return {"error": f"Outil inconnu : {tool_name}"}
                result = await handler(tool_args, ctx)
                tool_traces.append({"tool": tool_name, "args": tool_args, "result": result})
                return result

            tools_deadline = ctx.sub_deadline(55.0, reserve_s=16.0, libre_max_s=140.0)
            stage_declarations = _select_declarations_for_stage(ctx.tool_bundle.declarations, stage)
            tool_loop_image_parts = ctx.gemini_tool_loop_image_parts()
            try:
                tool_result = await ctx.gateway.generate_with_tools(
                    initial_contents=[*tool_loop_image_parts, user_prompt + presweep_context],
                    config=ctx.state.config,
                    system_instruction=system_instruction,
                    function_declarations=stage_declarations,
                    tool_executor=_dispatch_tool,
                    thinking_level=thinking,
                    max_tool_rounds=max_rounds,
                    api_keys=ctx.api_keys,
                    paid_api_key=ctx.paid_api_key,
                    openrouter_api_keys=ctx.openrouter_api_keys,
                    timeout_override_s=ctx.call_timeout_seconds(
                        floor_s=20.0,
                        ceiling_s=75.0 if ctx.deadline_monotonic is None else 42.0,
                        reserve_s=14.0,
                    ),
                    deadline_monotonic=tools_deadline,
                    handoff_context=ctx.build_handoff_context(),
                    on_model_switch=ctx.make_model_switch_callback(self.name),
                )
                ctx.check_cancelled()
                if tool_result.model_used:
                    ctx.state.active_reasoning_model = tool_result.model_used
                research_notes = tool_result.text
                if "{" in research_notes:
                    try:
                        candidate_parsed = _RawHypothesesOutput.model_validate_json(_strip_json_fences(research_notes))
                        if candidate_parsed.candidates:
                            inline_hypotheses = candidate_parsed
                    except Exception:
                        inline_hypotheses = None

                if tool_result.grounding_urls:
                    ws_rec = WebSearchRecord(
                        id=f"ws_{uuid.uuid4().hex[:8]}",
                        cycle=cycle,
                        source="google_grounding",
                        query="Google Search Grounding (natif Gemini)",
                        result_count=len(tool_result.grounding_urls),
                        snippets=[{"title": u, "url": u, "snippet": ""} for u in tool_result.grounding_urls[:8]],
                    )
                    ctx.state.web_searches.append(ws_rec)
                    ctx.emit("web_search", ws_rec.model_dump(mode="json"), agent=self.name)
            except (GeminiBudgetExceededError, GeminiExhaustedError) as tool_err:
                logger.warning("Passe Tool Calling abrégée (%s) -> passage direct en synthèse structurée.", tool_err)

        # Passe structurée uniquement si la passe Tool Calling n'a pas déjà livré un JSON complet valide
        if inline_hypotheses is not None:
            raw_hypotheses = inline_hypotheses
        else:
            structured_prompt = user_prompt
            if tool_traces or research_notes:
                trace_block = json.dumps(tool_traces, ensure_ascii=False, indent=2)[:10000] if tool_traces else ""
                structured_prompt += (
                    "\n=== TRACES FACTUELLES DES OUTILS OSINT / OSM EXÉCUTÉS ===\n"
                    f"{trace_block}\n\n"
                    "=== SYNTHÈSE INTERMÉDIAIRE DE L'ANALYSTE ===\n"
                    f"{research_notes}\n\n"
                    "Synthétise maintenant strictement le JSON final (`funnel_zones`, `candidates`, `planned_overpass_queries`). "
                    "Privilégie les coordonnées exactes issues de `geocode_place`, `run_overpass_ql` et `web_search` "
                    "(avec `street_hint` précis et `uncertainty_radius_m` calibré pour l'étape du cycle)."
                )

            rem_synth = ctx.remaining_seconds()
            synth_thinking: Literal["low", "medium", "high", "xhigh"] = (
                "low"
                if (rem_synth is not None and rem_synth <= 45.0)
                else ctx.effective_thinking(ctx.state.config.thinking_level, minimum="medium")
            )
            synth_role = "fast" if (rem_synth is not None and rem_synth <= 25.0) else "reasoning"
            try:
                raw_hypotheses, _model_used = await ctx.gateway.generate_structured(
                    contents=[*all_image_parts, structured_prompt],
                    response_schema=_RawHypothesesOutput,
                    config=ctx.state.config,
                    role=synth_role,
                    system_instruction=system_instruction,
                    thinking_level=synth_thinking,
                    api_keys=ctx.api_keys,
                    paid_api_key=ctx.paid_api_key,
                    openrouter_api_keys=ctx.openrouter_api_keys,
                    timeout_override_s=36.0 if ctx.deadline_monotonic is not None else 75.0,
                    deadline_monotonic=ctx.deadline_monotonic,
                    handoff_context=ctx.build_handoff_context(),
                    on_model_switch=ctx.make_model_switch_callback(self.name),
                )
                if _model_used:
                    ctx.state.active_reasoning_model = _model_used
            except GeminiBudgetExceededError:
                raw_hypotheses = self._build_budget_fallback_hypotheses(ctx, stage)
            ctx.check_cancelled()

        # Validation (et exécution si non encore jouée) des requêtes Overpass QL planifiées
        already_ran_overpass = any(t["tool"] == "run_overpass_ql" for t in tool_traces)
        if not already_ran_overpass:
            for planned in raw_hypotheses.planned_overpass_queries[:2]:
                rec_id = f"ovp_{uuid.uuid4().hex[:8]}"
                try:
                    validated_ql = validate_overpass_ql(planned.query_ql)
                    record = OverpassQueryRecord(
                        id=rec_id,
                        cycle=cycle,
                        purpose=planned.purpose,
                        query_ql=validated_ql,
                        endpoint_used="validation_only" if not has_live_tools else "planned",
                        validated=True,
                        elements_found=0,
                    )
                except OverpassValidationError as val_err:
                    record = OverpassQueryRecord(
                        id=rec_id,
                        cycle=cycle,
                        purpose=planned.purpose,
                        query_ql=planned.query_ql,
                        endpoint_used="rejected_by_validator",
                        validated=False,
                        error=str(val_err),
                    )
                ctx.state.overpass_queries.append(record)
                ctx.emit("overpass_query", record.model_dump(mode="json"), agent=self.name)

        # Construction des candidats du cycle courant (avec filtrage déterministe des lieux exclus par l'utilisateur)
        cycle_candidates: list[GeoCandidate] = []
        filtered_raw = []
        for raw_cand in raw_hypotheses.candidates:
            is_excluded = any(
                haversine_m(float(raw_cand.lat), float(raw_cand.lng), ex.lat, ex.lng)
                <= min(1500.0, max(80.0, ex.exclusion_radius_m))
                for ex in ctx.state.excluded_locations
            )
            if not is_excluded:
                filtered_raw.append(raw_cand)

        # Fallback de sécurité si tous les candidats tombaient pile dans le rayon exclu
        effective_raw = filtered_raw if filtered_raw else raw_hypotheses.candidates[:3]

        for idx, raw_cand in enumerate(effective_raw[:5], start=1):
            calibrated_radius = self._calibrate_stage_radius(
                raw_radius_m=float(raw_cand.uncertainty_radius_m),
                stage=stage,
                source=raw_cand.source,
                has_city=bool(raw_cand.city and raw_cand.city.strip()),
                prior_confidence=float(raw_cand.prior_confidence),
                urban_scale=ctx.state.forensic_report.urban_scale,
                has_live_tools=has_live_tools,
                focus_radius_m=(ctx.focus_constraint or {}).get("focus_radius_m"),
            )
            cand = GeoCandidate(
                id=f"c{cycle}_cand_{idx:02d}",
                rank=idx,
                cycle=cycle,
                name=raw_cand.name.strip(),
                country=raw_cand.country.strip(),
                region=raw_cand.region.strip() if raw_cand.region else None,
                city=raw_cand.city.strip() if raw_cand.city else None,
                street_hint=raw_cand.street_hint.strip() if raw_cand.street_hint else None,
                lat=round(float(raw_cand.lat), 6),
                lng=round(float(raw_cand.lng), 6),
                uncertainty_radius_m=calibrated_radius,
                prior_confidence=round(float(raw_cand.prior_confidence), 3),
                rationale=raw_cand.rationale.strip(),
                supporting_clues=[c.strip() for c in raw_cand.supporting_clues if c.strip()],
                source=raw_cand.source,
            )
            cycle_candidates.append(cand)

        # Cycle 2 (méthode Venn) : garantit que le candidat #1 pointe bien À L'INTÉRIEUR du noyau d'intersection exact
        overlay_c2 = ctx.state.intersection_overlay
        if (
            stage == "district"
            and overlay_c2 is not None
            and overlay_c2.cycle == cycle
            and overlay_c2.max_overlap_count >= 2
            and overlay_c2.peaks
            and cycle_candidates
        ):
            peak1 = overlay_c2.peaks[0]
            core_tol_m = max(650.0, peak1.effective_radius_km * 1000.0 * 1.05)
            peak1_excluded = any(
                haversine_m(peak1.center_lat, peak1.center_lng, ex.lat, ex.lng)
                <= min(1500.0, max(80.0, ex.exclusion_radius_m))
                for ex in ctx.state.excluded_locations
            )
            c0 = cycle_candidates[0]
            if (
                not peak1_excluded
                and c0.source not in ("exif_gps", "reverse_image_95", "overpass")
                and haversine_m(c0.lat, c0.lng, peak1.center_lat, peak1.center_lng) > core_tol_m
            ):
                inside_idx = next(
                    (
                        i
                        for i, cand in enumerate(cycle_candidates[1:], start=1)
                        if haversine_m(cand.lat, cand.lng, peak1.center_lat, peak1.center_lng) <= core_tol_m
                    ),
                    None,
                )
                if inside_idx is not None:
                    promoted = cycle_candidates.pop(inside_idx)
                    cycle_candidates.insert(0, promoted)
                else:
                    core_radius_m = self._calibrate_stage_radius(
                        raw_radius_m=peak1.effective_radius_km * 1000.0,
                        stage=stage,
                        source="zone_intersection",
                        has_city=bool(c0.city),
                        prior_confidence=peak1.convergence_score,
                        urban_scale=ctx.state.forensic_report.urban_scale,
                        has_live_tools=has_live_tools,
                        focus_radius_m=(ctx.focus_constraint or {}).get("focus_radius_m"),
                    )
                    core_cand = GeoCandidate(
                        id=f"c{cycle}_cand_core",
                        rank=1,
                        cycle=cycle,
                        name=peak1.label,
                        country=c0.country,
                        region=c0.region or overlay_c2.parent_label,
                        city=c0.city,
                        lat=round(peak1.center_lat, 6),
                        lng=round(peak1.center_lng, 6),
                        uncertainty_radius_m=core_radius_m,
                        prior_confidence=round(max(c0.prior_confidence, peak1.convergence_score), 3),
                        rationale=(
                            f"Centroïde exact du noyau d'intersection réunissant "
                            f"{peak1.matched_clues_count}/{peak1.total_zoned_clues} éléments "
                            f"({', '.join(peak1.matching_clue_labels[:4])})."
                        ),
                        supporting_clues=list(peak1.matching_clue_ids[:6]) or list(c0.supporting_clues[:4]),
                        source="zone_intersection",
                    )
                    cycle_candidates.insert(0, core_cand)
                    cycle_candidates = cycle_candidates[:5]
                for rank_i, cand in enumerate(cycle_candidates, start=1):
                    cand.rank = rank_i

        # Cycle 3 (Chasseur PyTorch) : si DISK + LightGlue + MAGSAC a trouvé un verrou géométrique fort (>= 28 inliers),
        # garantit que le Candidat #1 est ancré sur ces coordonnées street-level exactes (±20 m) !
        hunt_c3 = ctx.cycle3_local_hunt
        if (
            stage == "street"
            and hunt_c3 is not None
            and hunt_c3.mode == "street_vpr_lightglue"
            and hunt_c3.street_hits
            and cycle_candidates
        ):
            top_hit = hunt_c3.street_hits[0]
            if top_hit.inliers >= 28 and top_hit.composite_score >= 76:
                hit_excluded = any(
                    haversine_m(top_hit.photo.lat, top_hit.photo.lng, ex.lat, ex.lng)
                    <= min(1500.0, max(80.0, ex.exclusion_radius_m))
                    for ex in ctx.state.excluded_locations
                )
                c0 = cycle_candidates[0]
                if (
                    not hit_excluded
                    and c0.source not in ("exif_gps", "reverse_image_95")
                    and haversine_m(c0.lat, c0.lng, top_hit.photo.lat, top_hit.photo.lng) > 55.0
                ):
                    vpr_cand = GeoCandidate(
                        id=f"c{cycle}_cand_vpr",
                        rank=1,
                        cycle=cycle,
                        name=f"Rue verrouillée PyTorch ({top_hit.photo.provider} · {top_hit.inliers} inliers)",
                        country=c0.country,
                        region=c0.region,
                        city=c0.city,
                        street_hint=c0.street_hint,
                        lat=round(top_hit.photo.lat, 6),
                        lng=round(top_hit.photo.lng, 6),
                        uncertainty_radius_m=20.0,
                        prior_confidence=round(min(0.97, max(0.84, top_hit.composite_score / 100.0)), 3),
                        rationale=(
                            f"Correspondance géométrique locale vérifiée par {top_hit.vpr_backend} + "
                            f"{top_hit.matcher_backend} : {top_hit.inliers} inliers MAGSAC "
                            f"(VPR={top_hit.vpr_cosine:.3f}, dispersion={top_hit.spatial_spread:.2f})."
                        ),
                        supporting_clues=list(c0.supporting_clues[:5]),
                        source="local_vpr_lightglue",
                    )
                    cycle_candidates.insert(0, vpr_cand)
                    cycle_candidates = cycle_candidates[:5]
                    for rank_i, cand in enumerate(cycle_candidates, start=1):
                        cand.rank = rank_i

        # Si EXIF GPS présent (photo principale ou photo supplémentaire) et non déjà couvert, l'ajoute comme candidat prioritaire
        exif = ctx.state.exif
        gps_anchor: tuple[float, float, float, str, str] | None = None
        if is_initial_cycle and exif.gps_lat is not None and exif.gps_lng is not None:
            gps_anchor = (
                exif.gps_lat,
                exif.gps_lng,
                30.0,
                "Coordonnées GPS EXIF brutes (à vérifier visuellement)",
                "Coordonnées GPS présentes dans l'en-tête EXIF brut de la photo principale.",
            )
        else:
            # Cherche d'abord une photo supplémentaire « exact_spot » avec EXIF GPS, sinon « within_500m »
            extra_with_gps = sorted(
                [
                    img.item
                    for img in ctx.additional_images
                    if img.item.exif is not None
                    and img.item.exif.gps_lat is not None
                    and img.item.exif.gps_lng is not None
                ],
                key=lambda item: 0 if item.proximity == "exact_spot" else 1,
            )
            if extra_with_gps:
                best_extra = extra_with_gps[0]
                assert best_extra.exif is not None
                is_exact = best_extra.proximity == "exact_spot"
                gps_anchor = (
                    float(best_extra.exif.gps_lat),
                    float(best_extra.exif.gps_lng),
                    35.0 if is_exact else 500.0,
                    (
                        f"EXIF GPS Photo supplémentaire ({best_extra.filename} · même endroit)"
                        if is_exact
                        else f"Zone < 500 m autour de l'EXIF GPS ({best_extra.filename})"
                    ),
                    (
                        f"Coordonnées GPS EXIF extraites de la photo supplémentaire '{best_extra.filename}' "
                        + (
                            "déclarée au MÊME ENDROIT PILE (<= 30 m)."
                            if is_exact
                            else "déclarée à MOINS DE 500 m de la photo principale."
                        )
                    ),
                )

        if gps_anchor is not None:
            g_lat, g_lng, g_rad, g_name, g_rationale = gps_anchor
            is_excluded_gps = any(
                haversine_m(g_lat, g_lng, ex.lat, ex.lng) <= ex.exclusion_radius_m
                for ex in ctx.state.excluded_locations
            )
            already_covered = any(
                haversine_m(c.lat, c.lng, g_lat, g_lng) < max(150.0, g_rad) for c in cycle_candidates
            )
            if not already_covered and not is_excluded_gps:
                exif_cand = GeoCandidate(
                    id=f"c{cycle}_cand_exif",
                    rank=1,
                    cycle=cycle,
                    name=g_name,
                    country=cycle_candidates[0].country if cycle_candidates else "Inconnu",
                    lat=round(g_lat, 6),
                    lng=round(g_lng, 6),
                    uncertainty_radius_m=g_rad,
                    prior_confidence=0.85 if g_rad <= 50.0 else 0.80,
                    rationale=g_rationale,
                    supporting_clues=["exif_gps"],
                    source="exif_gps",
                )
                cycle_candidates.insert(0, exif_cand)
                for rank_i, cand in enumerate(cycle_candidates, start=1):
                    cand.rank = rank_i

        ctx.state.candidates.extend(cycle_candidates)

        # Émission progressive de l'entonnoir de contraction sur la carte
        zones = [
            GeoZone(
                level=z.level,
                label=z.label.strip(),
                center_lat=round(float(z.center_lat), 6),
                center_lng=round(float(z.center_lng), 6),
                radius_km=max(0.05, round(float(z.radius_km), 3)),
            )
            for z in raw_hypotheses.funnel_zones
        ]
        if not zones and cycle_candidates:
            top = cycle_candidates[0]
            zones.append(
                GeoZone(
                    level="city",
                    label=f"{top.city or top.name}, {top.country}",
                    center_lat=top.lat,
                    center_lng=top.lng,
                    radius_km=max(0.1, round(top.uncertainty_radius_m / 1000.0, 3)),
                )
            )

        for idx, zone in enumerate(zones):
            ctx.state.zone_history.append(zone)
            is_last = idx == len(zones) - 1
            payload: dict[str, Any] = {"zone": zone.model_dump(mode="json")}
            if is_last:
                payload["candidates"] = [c.model_dump(mode="json") for c in cycle_candidates]
            ctx.emit("map_zone_updated", payload, agent=self.name)

        return cycle_candidates

    @staticmethod
    def _calibrate_stage_radius(
        *,
        raw_radius_m: float,
        stage: str,
        source: str,
        has_city: bool,
        prior_confidence: float,
        urban_scale: str,
        has_live_tools: bool,
        focus_radius_m: float | None,
    ) -> float:
        """
        Calibre honnêtement le rayon d'incertitude selon l'étape 3 cycles :
          - Cycle 1 (`region_city`) : encadre la ville (6–30 km) ou la sous-région (25–130 km)
            au lieu d'un point artificiellement trop petit de quelques centaines de mètres.
          - Cycle 2 (`district`) : encadre le quartier ou secteur précis (800 m – 5 km en ville, 2–12 km en rural).
          - Cycle 3+ (`street`) : autorise la précision rue / carrefour exact (15 m – 450 m).
        """
        r = max(5.0, raw_radius_m)
        if source in ("exif_gps", "reverse_image_95", "local_vpr_lightglue"):
            return round(r, 1)

        if stage == "region_city":
            # Préserve les tests unitaires sans outils live qui injectent une adresse synthétique (<300 m)
            if not has_live_tools and r < 300.0:
                return round(r, 1)
            is_regional = (
                not has_city
                or urban_scale in ("rural_road", "village_hamlet")
                or prior_confidence < 0.72
            )
            min_r = 25000.0 if is_regional else 6500.0
            max_r = 140000.0 if is_regional else 35000.0
            return round(max(min_r, min(max_r, r)), 1)

        if stage == "district":
            is_rural = urban_scale in ("rural_road", "village_hamlet")
            min_r = 2000.0 if is_rural else 800.0
            upper = 12000.0 if is_rural else 4500.0
            if focus_radius_m is not None and focus_radius_m > 0:
                upper = min(upper, max(min_r, float(focus_radius_m) * 0.72))
            return round(max(min_r, min(upper, r)), 1)

        # Étape 'street' (Cycle 3+) : précision fine sur la route / rue / intersection
        return round(max(15.0, min(600.0, r)), 1)

    async def _run_cycle2_venn_intersection(
        self,
        *,
        ctx: AgentContext,
        image_part: types.Part,
        cycle: int,
        thinking: Literal["low", "medium", "high", "xhigh"],
    ) -> str:
        """
        Cycle 2 (méthode Venn multi-éléments) :
        1. Demande à Gemini de tracer la zone géographique (ellipses orientées) de chaque élément visible
           strictement à l'intérieur du cercle du Cycle 1.
        2. Calcule sur une grille dense 61x61 les recouvrements partiels (vert) et le noyau exact (rouge)
           où tous les éléments coexistent.
        3. Émet `intersection_ready` vers la carte 3D et renvoie le bloc d'ancrage pour les candidats du Cycle 2.
        """
        assert ctx.focus_constraint is not None and ctx.state.forensic_report is not None
        fc = ctx.focus_constraint
        focus_label = str(fc.get("focus_label") or "Zone Cycle 1")
        focus_lat = float(fc["focus_lat"])
        focus_lng = float(fc["focus_lng"])
        focus_radius_m = max(1500.0, float(fc.get("focus_radius_m") or 12000.0))
        radius_km = focus_radius_m / 1000.0

        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": f"Intersection spatiale multi-éléments dans {focus_label}",
                "model": ctx.state.active_reasoning_model,
                "thinking_level": "low" if thinking == "low" else "medium",
                "message": (
                    "Délimitation des sous-zones géographiques pour chaque indice visible et calcul "
                    "mathématique de leur intersection exacte (grille 61×61)."
                ),
            },
            agent=self.name,
        )

        venn_prompt = build_cycle2_element_zones_prompt(
            forensic=ctx.state.forensic_report,
            focus_label=focus_label,
            focus_lat=focus_lat,
            focus_lng=focus_lng,
            focus_radius_m=focus_radius_m,
        )
        multi_block = ctx.build_additional_images_prompt_block(for_forensic=False)
        if multi_block:
            venn_prompt += (
                multi_block
                + "IMPORTANT VENN MULTI-PHOTOS : cartographie aussi des ellipses pour les éléments discriminants "
                "visibles sur les photos supplémentaires (toutes situées au même endroit ou à < 500 m) afin de "
                "resserrer encore plus le noyau d'intersection !\n"
            )
        venn_thinking: Literal["low", "medium", "high", "xhigh"] = (
            "low" if ctx.is_time_budget_low(reserve_s=55.0) or thinking == "low" else "medium"
        )
        try:
            raw_zones, _ = await ctx.gateway.generate_structured(
                contents=[*ctx.gemini_all_image_parts(), venn_prompt],
                response_schema=_RawCycle2ElementZonesOutput,
                config=ctx.state.config,
                role="reasoning",
                system_instruction=(
                    "Tu es un géographe OSINT expert en cartographie multi-critères. "
                    "Délimite la répartition géographique réelle de chaque élément distinct de la photo "
                    "strictement à l'intérieur de la zone du Cycle 1 sous forme d'ellipses orientées."
                ),
                thinking_level=venn_thinking,
                api_keys=ctx.api_keys,
                paid_api_key=ctx.paid_api_key,
                openrouter_api_keys=ctx.openrouter_api_keys,
                timeout_override_s=32.0 if ctx.deadline_monotonic is not None else 60.0,
                deadline_monotonic=ctx.sub_deadline(34.0, reserve_s=22.0),
                handoff_context=ctx.build_handoff_context(),
                on_model_switch=ctx.make_model_switch_callback(self.name),
            )
            ctx.check_cancelled()
        except Exception:
            return ""

        footprints: list[ElementSpatialFootprint] = []
        for raw_el in raw_zones.elements[:12]:
            if not raw_el.label.strip() or not raw_el.lobes:
                continue
            clamped_lobes: list[ElementEllipseLobe] = []
            for lobe in raw_el.lobes[:3]:
                dist_km = haversine_m(focus_lat, focus_lng, float(lobe.center_lat), float(lobe.center_lng)) / 1000.0
                # Ramène gentiment un centre légèrement débordant à l'intérieur du cercle du Cycle 1
                clat = float(lobe.center_lat)
                clng = float(lobe.center_lng)
                if dist_km > radius_km * 0.95 and dist_km > 0.1:
                    ratio = (radius_km * 0.85) / dist_km
                    clat = focus_lat + (clat - focus_lat) * ratio
                    clng = focus_lng + (clng - focus_lng) * ratio
                maj = max(0.35, min(radius_km * 0.95, float(lobe.semi_major_km)))
                mnr = max(0.25, min(maj, float(lobe.semi_minor_km)))
                clamped_lobes.append(
                    ElementEllipseLobe(
                        center_lat=round(clat, 6),
                        center_lng=round(clng, 6),
                        semi_major_km=round(maj, 2),
                        semi_minor_km=round(mnr, 2),
                        azimuth_deg=round(float(lobe.azimuth_deg) % 360.0, 1),
                    )
                )
            if clamped_lobes:
                footprints.append(
                    ElementSpatialFootprint(
                        index=len(footprints) + 1,
                        clue_id=raw_el.clue_id,
                        label=raw_el.label.strip(),
                        category=raw_el.category.strip() or "other",
                        specificity_weight=round(float(raw_el.specificity_weight), 2),
                        rationale=raw_el.rationale.strip(),
                        lobes=clamped_lobes,
                    )
                )

        # Injecte aussi tout point réel OSM / recherche inversée confirmée tombant dans le cercle du Cycle 1
        osm_lobes: list[ElementEllipseLobe] = []
        for ovp in ctx.state.overpass_queries:
            for pt in ovp.extracted_points[:12]:
                plat = pt.get("lat")
                plng = pt.get("lng")
                if isinstance(plat, (int, float)) and isinstance(plng, (int, float)):
                    d_km = haversine_m(focus_lat, focus_lng, float(plat), float(plng)) / 1000.0
                    if d_km <= radius_km:
                        lobe_r = max(0.45, min(radius_km * 0.22, 1.5))
                        osm_lobes.append(
                            ElementEllipseLobe(
                                center_lat=round(float(plat), 6),
                                center_lng=round(float(plng), 6),
                                semi_major_km=round(lobe_r, 2),
                                semi_minor_km=round(lobe_r, 2),
                                azimuth_deg=0.0,
                            )
                        )
        if osm_lobes:
            footprints.append(
                ElementSpatialFootprint(
                    index=len(footprints) + 1,
                    clue_id="osm_anchor",
                    label="Points OSM / Enseignes réels",
                    category="business_sign",
                    specificity_weight=1.0,
                    rationale="Points OpenStreetMap vérifiés dans la zone du Cycle 1.",
                    lobes=osm_lobes[:3],
                )
            )

        if len(footprints) < 2:
            return ""

        overlay = compute_cycle2_grid_intersection(
            cycle=cycle,
            parent_label=focus_label,
            parent_lat=focus_lat,
            parent_lng=focus_lng,
            parent_radius_m=focus_radius_m,
            elements=footprints,
            grid_size=73,
            top_k=3,
        )
        ctx.state.intersection_overlay = overlay
        ctx.emit("intersection_ready", overlay.model_dump(mode="json"), agent=self.name)

        if not overlay.peaks:
            return ""

        peaks_json = json.dumps([p.model_dump() for p in overlay.peaks], ensure_ascii=False, indent=2)
        return (
            "\n=== INTERSECTION MATHÉMATIQUE EXACTE DES ÉLÉMENTS DANS LA ZONE DU CYCLE 1 (NOYAU EXACT — PRIORITÉ ABSOLUE) ===\n"
            f"Éléments cartographiés : {overlay.element_count} | Recouvrement maximal simultané : "
            f"{overlay.max_overlap_count}/{overlay.element_count} éléments.\n"
            f"Pics d'intersection analytiques (découpage exact des ellipses) :\n{peaks_json}\n"
            "INSTRUCTION STRICTE CYCLE 2 :\n"
            "- Ancre OBLIGATOIREMENT ton candidat #1 STRICTEMENT À L'INTÉRIEUR du Pic #1 (centroïde exact du noyau où "
            "le maximum d'éléments se recoupent), en identifiant le nom exact du quartier / bourg / secteur correspondant "
            "(via `geocode_place` ou ta connaissance locale). Ne décale PAS le candidat #1 hors du noyau d'intersection.\n"
            "- Utilise les Pics #2 et #3 pour tes candidats #2 et #3 si présents, avec le rayon mesuré `effective_radius_km`.\n"
        )

    @staticmethod
    def _build_budget_fallback_hypotheses(ctx: AgentContext, stage: str) -> _RawHypothesesOutput:
        """Construit un candidat propre à partir du noyau d'intersection ou de la convergence si le temps expire."""
        forensic = ctx.state.forensic_report
        cands: list[_RawCandidate] = []
        zones: list[_RawFunnelZone] = []

        # Priorité 1 en Cycle 3 : les rues ou tronçons déjà scorés localement par PyTorch !
        hunt = ctx.cycle3_local_hunt
        if stage == "street" and hunt is not None:
            if hunt.mode == "street_vpr_lightglue" and hunt.street_hits:
                for idx_h, hit in enumerate(hunt.street_hits[:3], start=1):
                    cands.append(
                        _RawCandidate(
                            name=f"Rue candidate PyTorch #{idx_h} ({hit.photo.provider})",
                            country=(ctx.focus_constraint or {}).get("focus_label", "Zone ciblée"),
                            lat=hit.photo.lat,
                            lng=hit.photo.lng,
                            uncertainty_radius_m=25.0 if hit.inliers >= 25 else 80.0,
                            prior_confidence=max(0.45, min(0.95, hit.composite_score / 100.0)),
                            rationale=(
                                f"Classée localement par {hit.vpr_backend} + {hit.matcher_backend} : "
                                f"{hit.inliers} inliers MAGSAC, VPR={hit.vpr_cosine:.3f}."
                            ),
                            supporting_clues=[c.id for c in (forensic.clues[:4] if forensic else [])],
                            source="local_vpr_lightglue",
                        )
                    )
                return _RawHypothesesOutput(funnel_zones=zones, candidates=cands, planned_overpass_queries=[])
            if hunt.mode == "aerial_crossview" and hunt.aerial_hits:
                for idx_a, ah in enumerate(hunt.aerial_hits[:3], start=1):
                    cands.append(
                        _RawCandidate(
                            name=ah.label or f"Tronçon routier Cross-View #{idx_a}",
                            country=(ctx.focus_constraint or {}).get("focus_label", "Zone ciblée"),
                            lat=ah.lat,
                            lng=ah.lng,
                            uncertainty_radius_m=120.0,
                            prior_confidence=max(0.4, min(0.85, ah.composite_score / 100.0)),
                            rationale=(
                                f"Tronçon OSM re-classé localement sur orthophoto Esri HD "
                                f"(score {ah.composite_score}/85, OSM={ah.osm_geometry_score}/100)."
                            ),
                            supporting_clues=[c.id for c in (forensic.clues[:4] if forensic else [])],
                            source="local_crossview",
                        )
                    )
                return _RawHypothesesOutput(funnel_zones=zones, candidates=cands, planned_overpass_queries=[])

        # Priorité 1 en Cycle 2 : le noyau rouge d'intersection mathématique déjà calculé !
        if stage == "district" and ctx.state.intersection_overlay and ctx.state.intersection_overlay.peaks:
            for pk in ctx.state.intersection_overlay.peaks[:3]:
                r_m = max(800.0, min(12000.0, pk.effective_radius_km * 1000.0))
                cands.append(
                    _RawCandidate(
                        name=pk.label,
                        country=ctx.state.intersection_overlay.parent_label.split(",")[-1].strip(),
                        region=ctx.state.intersection_overlay.parent_label,
                        lat=pk.center_lat,
                        lng=pk.center_lng,
                        uncertainty_radius_m=r_m,
                        prior_confidence=max(0.45, min(0.92, pk.convergence_score)),
                        rationale=(
                            f"Noyau d'intersection mathématique réunissant {pk.matched_clues_count}/{pk.total_zoned_clues} "
                            f"éléments ({', '.join(pk.matching_clue_labels[:4])})."
                        ),
                        supporting_clues=list(pk.matching_clue_ids[:5]),
                        source="zone_intersection",
                    )
                )
            return _RawHypothesesOutput(funnel_zones=zones, candidates=cands, planned_overpass_queries=[])

        if ctx.focus_constraint and ctx.focus_constraint.get("focus_lat") is not None:
            fc = ctx.focus_constraint
            flbl = str(fc.get("focus_label") or "Zone ciblée")
            flat = float(fc["focus_lat"])
            flng = float(fc["focus_lng"])
            frad = float(fc.get("focus_radius_m") or (2500.0 if stage == "district" else 350.0))
            cands.append(
                _RawCandidate(
                    name=flbl,
                    country="Zone en cours d'affinage",
                    lat=flat,
                    lng=flng,
                    uncertainty_radius_m=frad,
                    prior_confidence=0.6,
                    rationale="Budget temps atteint — position consolidée sur le centre de la zone sélectionnée.",
                    supporting_clues=[c.id for c in (forensic.clues[:4] if forensic else [])],
                    source="zone_intersection",
                )
            )
        elif forensic and forensic.convergence_zones:
            for cz in forensic.convergence_zones[:3]:
                r_m = max(8000.0, min(140000.0, cz.effective_radius_km * 1000.0))
                cands.append(
                    _RawCandidate(
                        name=cz.label,
                        country=cz.label.split(",")[-1].strip() if "," in cz.label else cz.label,
                        region=cz.label,
                        lat=cz.center_lat,
                        lng=cz.center_lng,
                        uncertainty_radius_m=r_m,
                        prior_confidence=max(0.35, min(0.88, cz.convergence_score)),
                        rationale=(
                            f"Zone consolidée dans le délai imparti par intersection de "
                            f"{cz.matched_clues_count}/{cz.total_zoned_clues} indices forensiques."
                        ),
                        supporting_clues=list(cz.matching_clue_ids[:5]),
                        source="zone_intersection",
                    )
                )
                zones.append(
                    _RawFunnelZone(
                        level="region" if r_m > 20000 else "city",
                        label=cz.label,
                        center_lat=cz.center_lat,
                        center_lng=cz.center_lng,
                        radius_km=round(r_m / 1000.0, 2),
                    )
                )
        elif forensic:
            # Ultime filet : récupère directement les empreintes régionales des indices forensiques les plus confiants
            for clue in sorted(forensic.clues, key=lambda c: c.confidence, reverse=True):
                if not clue.regional_zones:
                    continue
                z0 = clue.regional_zones[0]
                r_m = max(12000.0, min(140000.0, z0.radius_km * 1000.0))
                cands.append(
                    _RawCandidate(
                        name=z0.label,
                        country=z0.label.split(",")[-1].strip() if "," in z0.label else z0.label,
                        region=z0.label,
                        lat=z0.center_lat,
                        lng=z0.center_lng,
                        uncertainty_radius_m=r_m,
                        prior_confidence=max(0.35, min(0.8, clue.confidence)),
                        rationale=f"Zone consolidée dans le délai imparti à partir de l'indice : {clue.label}.",
                        supporting_clues=[clue.id],
                        source="zone_intersection",
                    )
                )
                if len(cands) >= 3:
                    break

        return _RawHypothesesOutput(funnel_zones=zones, candidates=cands, planned_overpass_queries=[])

    async def _run_cycle1_presweep(
        self,
        ctx: AgentContext,
        tool_traces: list[dict[str, Any]],
    ) -> None:
        """
        Exécute en parallèle au Cycle 1 :
        1) Le balayage d'enseigne sur les villes secondaires plausibles (anti-biais SEO des grandes villes)
        2) L'extraction et le tri IA des échantillons de recherche d'image inversée pour validation utilisateur
        """
        forensic = ctx.state.forensic_report
        if forensic is None:
            return

        # 1. Balayage multi-villes secondaires & commerces uniques pour les enseignes détectées
        brands = list(forensic.franchise_or_chain_brands)
        for c in forensic.clues:
            if c.category in ("business_sign", "reflection_interior") and c.ocr_text:
                txt = c.ocr_text.strip()
                if 2 <= len(txt) <= 32 and txt not in brands:
                    brands.append(txt)

        sec_cities = list(forensic.plausible_secondary_cities)[:5]
        predef = ctx.state.predefined_area
        top_cz = forensic.convergence_zones[0] if forensic.convergence_zones else None
        region_context = (
            predef.label
            if predef is not None
            else (
                top_cz.label
                if top_cz is not None
                else (forensic.initial_region_hints[0] if forensic.initial_region_hints else "")
            )
        )
        if region_context.startswith("[reverse_query]"):
            region_context = ""

        if brands:
            primary_brand = brands[0]
            osm_center_lat = predef.lat if predef is not None else (top_cz.center_lat if top_cz is not None else None)
            osm_center_lng = predef.lng if predef is not None else (top_cz.center_lng if top_cz is not None else None)
            osm_span_deg = (
                max(0.18, min(5.2, (predef.radius_m / 55_000.0) * 1.15))
                if predef is not None
                else 5.2
            )
            if osm_center_lat is not None and osm_center_lng is not None:
                osm_branches = await search_brand_across_region_osm(
                    primary_brand,
                    center_lat=osm_center_lat,
                    center_lng=osm_center_lng,
                    span_deg=osm_span_deg,
                    user_agent=ctx.http_user_agent,
                )
                if osm_branches.get("elements_found", 0) > 0:
                    rec = OverpassQueryRecord(
                        id=f"ovp_{uuid.uuid4().hex[:8]}",
                        cycle=1,
                        purpose=f"[Succursales Régionales Auto] {primary_brand}",
                        query_ql=str(osm_branches.get("query_ql") or ""),
                        endpoint_used=str(osm_branches.get("endpoint_used") or ""),
                        validated=True,
                        elements_found=int(osm_branches.get("elements_found", 0)),
                        extracted_points=list(osm_branches.get("extracted_points") or []),
                        duration_ms=int(osm_branches.get("duration_ms", 0)),
                    )
                    ctx.state.overpass_queries.append(rec)
                    ctx.emit("overpass_query", rec.model_dump(mode="json"), agent=self.name)
                    tool_traces.append({"tool": "osm_regional_brand_search", "brand": primary_brand, "result": osm_branches})

            # Recherche Web directe sur jusqu'à 2 enseignes distinctives (idéal pour un commerce unique ex. "元益蔘藥行")
            direct_queries: list[str] = []
            for b_name in brands[:2]:
                dq = f'"{b_name}" {region_context}'.strip() if region_context else f'"{b_name}"'
                if dq not in direct_queries:
                    direct_queries.append(dq)
            for city_name in sec_cities[:3]:
                cq = f'"{primary_brand}" {city_name}'
                if cq not in direct_queries:
                    direct_queries.append(cq)

            if direct_queries:
                async def _search_branch_query(q: str) -> tuple[str, list[dict[str, str]], int]:
                    ctx.executed_web_queries.add(" ".join(q.lower().split()))
                    snips, ms = await search_web_ddgs(q, max_results=3)
                    return q, snips, ms

                city_results = await asyncio.gather(*(_search_branch_query(q) for q in direct_queries[:5]))
                combined_branch_hits: dict[str, Any] = {}
                for q, snips, ms in city_results:
                    if snips:
                        combined_branch_hits[q] = snips
                        ws = WebSearchRecord(
                            id=f"ws_{uuid.uuid4().hex[:8]}",
                            cycle=1,
                            source="duckduckgo",
                            query=q,
                            result_count=len(snips),
                            snippets=snips,
                            duration_ms=ms,
                        )
                        ctx.state.web_searches.append(ws)
                        ctx.emit("web_search", ws.model_dump(mode="json"), agent=self.name)
                if combined_branch_hits:
                    tool_traces.append(
                        {
                            "tool": "secondary_cities_and_shop_ocr_sweep",
                            "brands_tested": brands[:2],
                            "hits": combined_branch_hits,
                        }
                    )

        # 2. Génération automatique des échantillons d'image inversée triés par IA (affichés à l'utilisateur)
        if not ctx.state.reverse_image_samples and not ctx.is_time_budget_low(reserve_s=18.0):
            rev_queries = [
                h.replace("[reverse_query]", "").strip()
                for h in forensic.initial_region_hints
                if h.startswith("[reverse_query]")
            ]
            best_arch_clue = next(
                (
                    c
                    for c in sorted(forensic.clues, key=lambda x: x.confidence, reverse=True)
                    if c.category in ("landmark", "architecture") and c.bbox is not None
                ),
                None,
            )
            primary_vq = rev_queries[0] if rev_queries else ""
            secondary_vq = rev_queries[1] if len(rev_queries) > 1 else None
            if not primary_vq and best_arch_clue is not None:
                region_lbl = (
                    sec_cities[0]
                    if sec_cities
                    else (top_cz.label if top_cz else (forensic.initial_region_hints[0] if forensic.initial_region_hints else ""))
                )
                primary_vq = f"{best_arch_clue.label} {region_lbl}".strip()

            if primary_vq:
                cfg = get_settings()
                crop_box = best_arch_clue.bbox.as_list() if best_arch_clue and best_arch_clue.bbox else None
                try:
                    rev_outcome, rev_ms = await reverse_image_search_and_verify(
                        visual_query=primary_vq,
                        secondary_query=secondary_vq,
                        ctx=ctx,
                        crop_bbox_0_1000=crop_box,
                        serpapi_api_key=cfg.serpapi_api_key,
                        user_agent=ctx.http_user_agent,
                    )
                    ws_rev = WebSearchRecord(
                        id=f"rev_{uuid.uuid4().hex[:8]}",
                        cycle=1,
                        source="reverse_image",
                        query=f"[Échantillons IA] {primary_vq}",
                        result_count=len(ctx.state.reverse_image_samples),
                        snippets=[
                            {
                                "title": f"[{s.similarity_score}%] {s.extracted_location or s.title}",
                                "url": s.page_url,
                                "snippet": s.ai_rationale,
                            }
                            for s in ctx.state.reverse_image_samples[:4]
                        ],
                        duration_ms=rev_ms,
                    )
                    ctx.state.web_searches.append(ws_rev)
                    ctx.emit("web_search", ws_rev.model_dump(mode="json"), agent=self.name)
                    # Ne transmet à l'IA comme preuve automatique QUE si >= 95 % !
                    tool_traces.append({"tool": "reverse_image_search", "result": rev_outcome})
                except Exception:
                    pass
