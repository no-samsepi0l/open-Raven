"""Agent 2 : GeoHypothesizerAgent — Entonnoir Macro -> Micro, Tool Calling & Overpass QL validé."""

from __future__ import annotations

import json
import uuid
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, BaseAgent
from backend.core.gemini_client import _strip_json_fences
from backend.core.model_registry import elevate_thinking_level
from backend.prompts.hypothesizer_prompt import (
    build_hypothesizer_system_instruction,
    build_hypothesizer_user_prompt,
)
from backend.providers.base import haversine_m
from backend.schemas.investigation import (
    GeoCandidate,
    GeoZone,
    GeoZoneLevel,
    OverpassQueryRecord,
    WebSearchRecord,
)
from backend.tools.overpass_validator import OverpassValidationError, validate_overpass_ql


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
    source: Literal["exif_gps", "overpass", "nominatim", "web_search", "visual_reasoning"] = "visual_reasoning"


class _RawPlannedOverpass(BaseModel):
    purpose: str
    query_ql: str


class _RawHypothesesOutput(BaseModel):
    funnel_zones: list[_RawFunnelZone] = Field(default_factory=list)
    candidates: list[_RawCandidate] = Field(default_factory=list)
    planned_overpass_queries: list[_RawPlannedOverpass] = Field(default_factory=list)


class GeoHypothesizerAgent(BaseAgent):
    """Raffine progressivement Continent/Pays -> Région/Ville -> Quartier -> Rues/Carrefours."""

    name = "GeoHypothesizerAgent"

    async def run(self, ctx: AgentContext) -> list[GeoCandidate]:
        ctx.check_cancelled()
        assert ctx.state.exif is not None and ctx.state.forensic_report is not None

        cycle = ctx.state.current_cycle
        # Règle spec : thinking_level="high" sur Hydrogen si le budget temps le permet, adapté sinon
        thinking = ctx.effective_thinking(ctx.state.config.thinking_level, minimum="high")
        has_live_tools = ctx.tool_bundle.has_tools

        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": f"Entonnoir géographique Macro -> Micro (Cycle {cycle})",
                "model": ctx.state.active_reasoning_model,
                "thinking_level": thinking,
                "message": (
                    "Triangulation spatiale avec outils OSINT/OSM temps réel."
                    if has_live_tools
                    else "Triangulation spatiale Macro -> Micro à partir des indices forensiques."
                ),
            },
            agent=self.name,
        )

        image_part = types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg")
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
        )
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

        if ctx.focus_constraint:
            fc = ctx.focus_constraint
            stage_goal = (
                "TROUVER LE QUARTIER PRÉCIS (district) à l'intérieur de cette ville/région, avec 3 candidats "
                "de quartiers ou d'axes distincts (incertitude <= 800 m)."
                if fc.get("target_stage") == "district"
                else "TROUVER LA RUE ET L'ADRESSE EXACTE à l'intérieur de ce quartier ! Utilise Overpass QL "
                "(filtre addr:housenumber + commerces/rues autour du point) et geocode_place pour produire "
                "3 candidats d'adresses/rues précises (incertitude <= 150 m) prêtes pour la vérification visuelle."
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
        rem_before_tools = ctx.remaining_seconds()
        max_rounds = 1 if (rem_before_tools is not None and rem_before_tools <= 45.0) else 2
        # Passe 1 : boucle Tool Calling groupée (max 2 tours pour préserver le quota RPM Free Tier)
        if (has_live_tools or ctx.state.config.enable_search_grounding) and not ctx.is_time_budget_low(reserve_s=8.0):
            async def _dispatch_tool(tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
                ctx.check_cancelled()
                handler = ctx.tool_bundle.handlers.get(tool_name)
                if handler is None:
                    return {"error": f"Outil inconnu : {tool_name}"}
                result = await handler(tool_args, ctx)
                tool_traces.append({"tool": tool_name, "args": tool_args, "result": result})
                return result

            tool_result = await ctx.gateway.generate_with_tools(
                initial_contents=[image_part, user_prompt],
                config=ctx.state.config,
                system_instruction=system_instruction,
                function_declarations=ctx.tool_bundle.declarations,
                tool_executor=_dispatch_tool,
                thinking_level=thinking,
                max_tool_rounds=max_rounds,
                api_keys=ctx.api_keys,
                timeout_override_s=ctx.call_timeout_seconds(floor_s=45.0, ceiling_s=90.0),
                handoff_context=ctx.build_handoff_context(),
                on_model_switch=ctx.make_model_switch_callback(self.name),
            )
            ctx.check_cancelled()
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
                    "(avec `street_hint` précis et `uncertainty_radius_m` calibré)."
                )

            synth_thinking = ctx.effective_thinking(ctx.state.config.thinking_level, minimum="medium")
            raw_hypotheses, _model_used = await ctx.gateway.generate_structured(
                contents=[image_part, structured_prompt],
                response_schema=_RawHypothesesOutput,
                config=ctx.state.config,
                role="reasoning",
                system_instruction=system_instruction,
                thinking_level=synth_thinking,
                api_keys=ctx.api_keys,
                timeout_override_s=ctx.call_timeout_seconds(floor_s=50.0, ceiling_s=90.0),
                handoff_context=ctx.build_handoff_context(),
                on_model_switch=ctx.make_model_switch_callback(self.name),
            )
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
                uncertainty_radius_m=max(5.0, round(float(raw_cand.uncertainty_radius_m), 1)),
                prior_confidence=round(float(raw_cand.prior_confidence), 3),
                rationale=raw_cand.rationale.strip(),
                supporting_clues=[c.strip() for c in raw_cand.supporting_clues if c.strip()],
                source=raw_cand.source,
            )
            cycle_candidates.append(cand)

        # Si EXIF GPS présent et non déjà couvert à <150m, l'ajoute comme candidat prioritaire à vérifier
        exif = ctx.state.exif
        if cycle == 1 and exif.gps_lat is not None and exif.gps_lng is not None:
            already_covered = any(
                haversine_m(c.lat, c.lng, exif.gps_lat, exif.gps_lng) < 150.0 for c in cycle_candidates
            )
            if not already_covered:
                exif_cand = GeoCandidate(
                    id=f"c{cycle}_cand_exif",
                    rank=1,
                    cycle=cycle,
                    name="Coordonnées GPS EXIF brutes (à vérifier visuellement)",
                    country=cycle_candidates[0].country if cycle_candidates else "Inconnu",
                    lat=round(exif.gps_lat, 6),
                    lng=round(exif.gps_lng, 6),
                    uncertainty_radius_m=30.0,
                    prior_confidence=0.85,
                    rationale="Coordonnées GPS présentes dans l'en-tête EXIF brut du fichier.",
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
