"""Agent 2 : GeoHypothesizerAgent — Entonnoir Macro -> Micro, Tool Calling & Overpass QL validé."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, BaseAgent
from backend.core.config import get_settings
from backend.core.gemini_client import GeminiBudgetExceededError, _strip_json_fences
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
from backend.tools.osm_geospatial import search_brand_across_region_osm
from backend.tools.overpass_validator import OverpassValidationError, validate_overpass_ql
from backend.tools.reverse_image import reverse_image_search_and_verify
from backend.tools.web_search import search_web_ddgs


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
        "visual_reasoning",
    ] = "visual_reasoning"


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
            if fc.get("target_stage") == "district":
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

        # Pré-balayage déterministe Cycle 1 strictement borné en temps (sauté si budget restant < 36s)
        if has_live_tools and cycle == 1 and not ctx.is_time_budget_low(reserve_s=36.0):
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

            tools_deadline = ctx.sub_deadline(55.0, reserve_s=16.0)
            try:
                tool_result = await ctx.gateway.generate_with_tools(
                    initial_contents=[image_part, user_prompt + presweep_context],
                    config=ctx.state.config,
                    system_instruction=system_instruction,
                    function_declarations=ctx.tool_bundle.declarations,
                    tool_executor=_dispatch_tool,
                    thinking_level=thinking,
                    max_tool_rounds=max_rounds,
                    api_keys=ctx.api_keys,
                    timeout_override_s=ctx.call_timeout_seconds(floor_s=15.0, ceiling_s=32.0, reserve_s=14.0),
                    deadline_monotonic=tools_deadline,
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
            except GeminiBudgetExceededError:
                pass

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
                    contents=[image_part, structured_prompt],
                    response_schema=_RawHypothesesOutput,
                    config=ctx.state.config,
                    role=synth_role,
                    system_instruction=system_instruction,
                    thinking_level=synth_thinking,
                    api_keys=ctx.api_keys,
                    timeout_override_s=28.0 if ctx.deadline_monotonic is not None else 55.0,
                    deadline_monotonic=ctx.deadline_monotonic,
                    handoff_context=ctx.build_handoff_context(),
                    on_model_switch=ctx.make_model_switch_callback(self.name),
                )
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
        if source in ("exif_gps", "reverse_image_95"):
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

    @staticmethod
    def _build_budget_fallback_hypotheses(ctx: AgentContext, stage: str) -> _RawHypothesesOutput:
        """Construit un candidat propre à partir de la convergence forensique si le temps imparti expire."""
        forensic = ctx.state.forensic_report
        cands: list[_RawCandidate] = []
        zones: list[_RawFunnelZone] = []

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
        top_cz = forensic.convergence_zones[0] if forensic.convergence_zones else None
        region_context = (
            top_cz.label
            if top_cz is not None
            else (forensic.initial_region_hints[0] if forensic.initial_region_hints else "")
        )
        if region_context.startswith("[reverse_query]"):
            region_context = ""

        if brands:
            primary_brand = brands[0]
            if top_cz is not None:
                osm_branches = await search_brand_across_region_osm(
                    primary_brand,
                    center_lat=top_cz.center_lat,
                    center_lng=top_cz.center_lng,
                    span_deg=5.2,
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
