"""Agent 4: OrchestratorAgent — Asynchronous state machine, critique loop, and final verdict."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from backend.agents.adversarial_arbiter import (
    AdversarialArbiterAgent,
    is_point_in_excluded_locations,
    is_point_outside_predefined_area,
)
from backend.agents.base import AgentContext, BaseAgent
from backend.agents.forensic_extractor import ForensicExtractorAgent
from backend.agents.geo_hypothesizer import GeoHypothesizerAgent
from backend.agents.street_verifier import StreetImageryVerifierAgent
from backend.prompts.orchestrator_prompt import (
    build_critique_system_instruction,
    build_critique_user_prompt,
    build_verdict_system_instruction,
    build_verdict_user_prompt,
)
from backend.providers.base import haversine_m
from backend.schemas.investigation import (
    AdversarialAuditReport,
    CycleCritique,
    ExcludedLocation,
    ExifMetadata,
    FinalVerdict,
    GeoCandidate,
    GeoZone,
    InvestigationState,
    NeuralGeoCluster,
    VisualVerificationResult,
)
from backend.tools.external_links import build_verification_links
from backend.tools.neural_geo_prior import is_neural_geo_prior_available, predict_neural_geo_prior

logger = logging.getLogger(__name__)

VISUAL_CONFIRMATION_THRESHOLD = 80
PRIOR_CONFIDENCE_NO_COVERAGE_THRESHOLD = 0.72


class _RawCritiqueOutput(BaseModel):
    rejected_candidates: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    refinement_directives: list[str] = Field(default_factory=list)


class _RawFinalVerdictOutput(BaseModel):
    best_candidate_id: str | None = None
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    estimated_error_m: float = Field(ge=1.0)
    confidence_score: int = Field(ge=0, le=100)
    location_label: str
    country: str
    region: str | None = None
    city: str | None = None
    address_or_street: str | None = None
    summary: str
    key_evidence: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class OrchestratorAgent(BaseAgent):
    """Drive the full state machine and critical refinement loop (< 80%)."""

    name = "OrchestratorAgent"

    def __init__(self) -> None:
        self._forensic = ForensicExtractorAgent()
        self._hypothesizer = GeoHypothesizerAgent()
        self._verifier = StreetImageryVerifierAgent()
        self._arbiter = AdversarialArbiterAgent()

    @staticmethod
    def _score_candidate_deterministic(
        cand: GeoCandidate,
        *,
        verif: VisualVerificationResult | None,
        ach_verdict: str | None,
    ) -> tuple[float, int, float]:
        """Deterministically rank an eligible candidate without letting rejected street matches outrank strong priors."""
        score = float(cand.prior_confidence) * 50.0
        if cand.source != "visual_reasoning":
            score += 10.0

        vis_tie = 0
        if verif is not None:
            v_score = int(verif.visual_match_score)
            if v_score >= 55:
                score += float(v_score)
                if verif.street_coverage_found:
                    score += 15.0
                vis_tie = v_score
            elif verif.street_coverage_found and v_score < 40:
                score -= 60.0
            elif verif.crossview_osm_score is not None and verif.crossview_osm_score >= 60:
                score += float(verif.crossview_osm_score) * 0.45

        if ach_verdict == "REFUTE":
            score -= 55.0
        elif ach_verdict == "SUPPORT":
            score += 8.0

        return (score, vis_tie, float(cand.prior_confidence))

    def _advance_focus_constraint_for_next_cycle(
        self,
        *,
        ctx: AgentContext,
        cycle_candidates: list[GeoCandidate],
        cycle_verifications: list[VisualVerificationResult],
        audit: AdversarialAuditReport,
    ) -> None:
        """
        Auto-propagate `ctx.focus_constraint` across automatic multi-cycle runs (`region_city -> district -> street`)
        from the best non-refuted, non-excluded, in-zone candidate without ever downgrading a finer user-locked stage.
        """
        stage_rank = {"region_city": 0, "district": 1, "street": 2}
        cur_stage = ctx.resolve_cycle_stage()
        if cur_stage == "region_city":
            next_target_stage = "district"
        else:
            next_target_stage = "street"

        existing_fc = ctx.focus_constraint or {}
        existing_raw_stage = existing_fc.get("target_stage")
        existing_norm_stage = (
            "region_city"
            if existing_raw_stage == "city"
            else (str(existing_raw_stage) if existing_raw_stage in ("district", "street") else None)
        )
        if (
            existing_norm_stage is not None
            and stage_rank.get(existing_norm_stage, 0) > stage_rank.get(next_target_stage, 0)
        ):
            return
        if (
            cur_stage == "street"
            and existing_fc.get("focus_lat") is not None
            and not existing_fc.get("auto_propagated")
        ):
            return

        audit_verdict_by_id = {ha.candidate_id: ha.verdict for ha in audit.hypothesis_audits}
        verif_by_id = {v.candidate_id: v for v in cycle_verifications}

        eligible = [
            c
            for c in cycle_candidates
            if audit_verdict_by_id.get(c.id) != "REFUTE"
            and is_point_in_excluded_locations(c.lat, c.lng, ctx.state) is None
            and not is_point_outside_predefined_area(c.lat, c.lng, ctx.state)
        ]
        if not eligible:
            return

        best = max(
            eligible,
            key=lambda c: self._score_candidate_deterministic(
                c,
                verif=verif_by_id.get(c.id),
                ach_verdict=audit_verdict_by_id.get(c.id),
            ),
        )
        if next_target_stage == "district":
            focus_radius_m = round(max(1500.0, min(50000.0, float(best.uncertainty_radius_m))), 1)
            focus_label = (
                f"{best.name}, {best.city}"
                if best.city and best.city.lower() not in best.name.lower()
                else best.name
            )
        else:
            focus_radius_m = round(max(300.0, min(4000.0, float(best.uncertainty_radius_m))), 1)
            focus_label = best.name

        new_fc: dict[str, object] = {
            "target_stage": next_target_stage,
            "focus_label": focus_label,
            "focus_lat": best.lat,
            "focus_lng": best.lng,
            "focus_radius_m": focus_radius_m,
            "auto_propagated": True,
        }
        if ctx.state.predefined_area is not None:
            new_fc["predefined_area_type"] = ctx.state.predefined_area.area_type
            if ctx.state.predefined_area.bbox is not None:
                new_fc["predefined_bbox"] = ctx.state.predefined_area.bbox
        ctx.focus_constraint = new_fc

    async def run(self, ctx: AgentContext, exif: ExifMetadata) -> InvestigationState:
        ctx.state.status = "running"
        start_cycle = 2 if ctx.state.predefined_area is not None else 1
        ctx.state.current_cycle = start_cycle
        if ctx.state.config.time_budget_seconds is not None and ctx.deadline_monotonic is None:
            ctx.deadline_monotonic = time.monotonic() + float(ctx.state.config.time_budget_seconds)
        try:
            # STEP 0 (new photo only, never between cycles):
            # Tiered parallel probing of all API keys to immediately target
            # the fastest key on the strongest available model!
            routing_plan = await ctx.gateway.probe_and_rank_keys(
                config=ctx.state.config,
                api_keys=ctx.api_keys,
                openrouter_api_keys=ctx.openrouter_api_keys,
                deadline_monotonic=ctx.deadline_monotonic,
            )
            ctx.check_cancelled()
            if routing_plan is not None and routing_plan.entries:
                total_probed = len(routing_plan.entries)
                top_entry = next((e for e in routing_plan.entries if e.best_model), None)
                if top_entry is not None and top_entry.best_model:
                    top_label = (
                        f"{top_entry.best_model} (Key #{top_entry.key_index})"
                        if total_probed > 1
                        else top_entry.best_model
                    )
                    ctx.state.active_reasoning_model = top_label
                ctx.emit(
                    "agent_started",
                    {
                        "agent": self.name,
                        "step": "Parallel Gemini API key probing",
                        "model": ctx.state.active_reasoning_model,
                        "message": f"Targeted routing established: {routing_plan.describe_french()}",
                    },
                    agent=self.name,
                )

            # STEP 1: Forensic extraction & Local neural prior (PLONK CVPR 2025 + Chipoint-2 + GeoCLIP) IN PARALLEL!
            # Zero added latency: the neural prior runs on CPU while Gemini extracts forensic clues.
            is_mocked_gw = (
                ctx.gateway._injected_clients is not None  # noqa: SLF001
                or ctx.gateway._injected_paid_client is not None  # noqa: SLF001
                or ctx.gateway._openrouter_http_client is not None  # noqa: SLF001
            )
            should_run_neural_prior = (
                not is_mocked_gw
                and (
                    ctx.state.predefined_area is None
                    or ctx.state.predefined_area.radius_m >= 80_000.0
                )
                and is_neural_geo_prior_available()
                and not ctx.is_time_budget_low(reserve_s=22.0)
            )
            if should_run_neural_prior:
                extra_geo_imgs = [ex.gemini_bytes for ex in ctx.additional_images[:2]]
                rem_np = ctx.remaining_seconds()
                neural_timeout_s = 25.0 if rem_np is None else min(18.0, max(8.0, rem_np - 14.0))

                async def _safe_neural_prior() -> tuple[list[NeuralGeoCluster], list[str], int]:
                    try:
                        return await asyncio.wait_for(
                            predict_neural_geo_prior(
                                ctx.gemini_image_bytes,
                                extra_query_images=extra_geo_imgs,
                                user_agent=ctx.http_user_agent,
                                reverse_geocode=True,
                                top_clusters=5,
                            ),
                            timeout=neural_timeout_s,
                        )
                    except Exception as np_exc:
                        logger.warning("Neural prior skipped (%s).", np_exc)
                        return [], [], 0

                forensic_report, (neural_clusters, neural_backends, neural_ms) = await asyncio.gather(
                    self._forensic.run(ctx, exif),
                    _safe_neural_prior(),
                )
                ctx.check_cancelled()
                if neural_clusters and forensic_report is not None:
                    forensic_report.neural_geo_clusters = neural_clusters
                    forensic_report.neural_geo_backends = neural_backends
                    top_nc = neural_clusters[0]
                    ctx.emit(
                        "agent_started",
                        {
                            "agent": "NeuralGeoPrior",
                            "step": f"Global Neural Prior ({' + '.join(neural_backends)}) · {neural_ms / 1000.0:.1f}s",
                            "model": " + ".join(neural_backends),
                            "message": (
                                f"Top #1: {top_nc.label} ({top_nc.lat:.3f}, {top_nc.lng:.3f} · ±{top_nc.radius_km:.0f} km · "
                                f"mass {int(round(top_nc.probability_mass * 100))}%)"
                                + (
                                    f" | #2: {neural_clusters[1].label} ({int(round(neural_clusters[1].probability_mass * 100))}%)"
                                    if len(neural_clusters) >= 2
                                    else ""
                                )
                            ),
                        },
                        agent="NeuralGeoPrior",
                    )
                    if not forensic_report.convergence_zones and (
                        ctx.state.predefined_area is None
                        or not is_point_outside_predefined_area(top_nc.lat, top_nc.lng, ctx.state)
                    ):
                        nc_zone = GeoZone(
                            level="region" if top_nc.radius_km > 35.0 else "city",
                            label=f"Neural prior · {top_nc.label}",
                            center_lat=top_nc.lat,
                            center_lng=top_nc.lng,
                            radius_km=max(1.0, top_nc.radius_km),
                        )
                        ctx.state.zone_history.append(nc_zone)
                        ctx.emit(
                            "map_zone_updated",
                            {"zone": nc_zone.model_dump(mode="json")},
                            agent="NeuralGeoPrior",
                        )
            else:
                await self._forensic.run(ctx, exif)
                ctx.check_cancelled()

            # STEP 2 & 3: Macro -> Micro loop + active visual verification + Adversarial ACH audit
            # In Targeted Search (Predefined Region or City), starts directly at Cycle 2!
            cycles_to_run = max(1, ctx.state.config.max_cycles)
            end_cycle = start_cycle + cycles_to_run - 1
            for cycle in range(start_cycle, end_cycle + 1):
                ctx.state.current_cycle = cycle
                ctx.check_cancelled()

                cycle_candidates = await self._hypothesizer.run(ctx)
                ctx.check_cancelled()

                if not cycle_candidates:
                    logger.warning("No candidate generated in cycle %d.", cycle)
                    break

                has_verifiable_cand = any(c.uncertainty_radius_m <= 3500.0 for c in cycle_candidates)
                if has_verifiable_cand and not ctx.is_time_budget_low(reserve_s=14.0):
                    try:
                        cycle_verifications = await self._verifier.run(ctx, cycle_candidates)
                    except asyncio.CancelledError:
                        raise
                    except Exception as verif_exc:
                        logger.warning("Visual verification cut short (%s) to stay within time budget.", verif_exc)
                        cycle_verifications = []
                    ctx.check_cancelled()
                else:
                    cycle_verifications = []

                audit = await self._arbiter.run(ctx, cycle_candidates, cycle_verifications)
                ctx.check_cancelled()

                any_street_coverage = any(v.street_coverage_found for v in cycle_verifications)
                best_visual_score = max((v.visual_match_score for v in cycle_verifications), default=0)
                verif_by_cand_cycle = {v.candidate_id: v for v in cycle_verifications}

                # Stop or critical-refinement loop decision (respects time budget)
                if ctx.is_time_budget_low(reserve_s=20.0):
                    break
                if cycle >= end_cycle:
                    break

                # Never abort multi-cycle runs early at region_city/district scale solely due to high prior confidence.
                # Early-stop before end_cycle ONLY on pinpoint street-level confirmation (<= 50 m) with ACH SUPPORT.
                best_error_m = min(
                    (
                        float(c.uncertainty_radius_m)
                        for c in cycle_candidates
                        if c.id in verif_by_cand_cycle
                        and verif_by_cand_cycle[c.id].street_coverage_found
                        and verif_by_cand_cycle[c.id].visual_match_score >= VISUAL_CONFIRMATION_THRESHOLD
                    ),
                    default=float("inf"),
                )
                if (
                    any_street_coverage
                    and best_visual_score >= VISUAL_CONFIRMATION_THRESHOLD
                    and best_error_m <= 50.0
                    and audit.overall_verdict == "SUPPORT"
                ):
                    break

                critique = await self._produce_critique(
                    ctx=ctx,
                    cycle=cycle,
                    best_score=best_visual_score,
                    candidates=cycle_candidates,
                    verifications=cycle_verifications,
                    audit=audit,
                )
                ctx.state.critiques.append(critique)
                ctx.emit("cycle_refined", critique.model_dump(mode="json"), agent=self.name, cycle=cycle)

                self._advance_focus_constraint_for_next_cycle(
                    ctx=ctx,
                    cycle_candidates=cycle_candidates,
                    cycle_verifications=cycle_verifications,
                    audit=audit,
                )

            # STEP 4: Final arbitration & manual verification links
            ctx.check_cancelled()
            verdict = await self._produce_final_verdict(ctx)
            ctx.state.verdict = verdict
            ctx.state.status = "completed"
            ctx.state.completed_at = datetime.now(timezone.utc)

            ctx.emit(
                "final_report",
                {
                    "verdict": verdict.model_dump(mode="json"),
                    "cycles_executed": ctx.state.current_cycle,
                    "active_model": ctx.state.active_reasoning_model,
                    "candidates_count": len(ctx.state.candidates),
                },
                agent=self.name,
            )
            return ctx.state

        except asyncio.CancelledError:
            ctx.state.status = "cancelled"
            ctx.state.completed_at = datetime.now(timezone.utc)
            ctx.state.error_message = "Investigation cancelled by user."
            if not ctx.event_bus.is_closed:
                ctx.emit(
                    "cancelled",
                    {
                        "investigation_id": ctx.state.investigation_id,
                        "reason": ctx.state.error_message,
                    },
                    agent=self.name,
                )
            raise
        except Exception as exc:
            logger.exception("OrchestratorAgent pipeline error (%s)", ctx.state.investigation_id)
            ctx.state.status = "failed"
            ctx.state.completed_at = datetime.now(timezone.utc)
            ctx.state.error_message = str(exc)
            ctx.emit(
                "error",
                {
                    "code": type(exc).__name__,
                    "message": str(exc),
                    "recoverable": False,
                },
                agent=self.name,
            )
            return ctx.state

    async def run_drilldown(self, ctx: AgentContext) -> InvestigationState:
        """
        Resume an existing investigation to drill down into a user-selected area
        (City -> District -> Exact street) while reusing all previously gathered context.
        """
        ctx.state.status = "running"
        ctx.state.error_message = None
        if ctx.state.config.time_budget_seconds is not None:
            ctx.deadline_monotonic = time.monotonic() + float(ctx.state.config.time_budget_seconds)
        prev_cycle = ctx.state.current_cycle
        try:
            ctx.state.current_cycle += 1
            stage_label = (
                "District" if (ctx.focus_constraint or {}).get("target_stage") == "district" else "Exact Street & Address"
            )
            focus_name = (ctx.focus_constraint or {}).get("focus_label", "Selected zone")
            budget_label = (
                f"{ctx.state.config.time_budget_seconds}s"
                if ctx.state.config.time_budget_seconds is not None
                else "unlimited"
            )
            ctx.emit(
                "agent_started",
                {
                    "agent": self.name,
                    "step": f"Targeted drill-down → {stage_label} ({focus_name})",
                    "model": ctx.state.active_reasoning_model,
                    "thinking_level": ctx.state.config.thinking_level,
                    "message": (
                        f"Resuming with full context in {focus_name} "
                        f"(time budget: {budget_label})."
                    ),
                },
                agent=self.name,
            )

            cycle_candidates = await self._hypothesizer.run(ctx)
            ctx.check_cancelled()

            verifications: list[VisualVerificationResult] = []
            has_verifiable_cand = any(c.uncertainty_radius_m <= 3500.0 for c in cycle_candidates)
            if cycle_candidates and has_verifiable_cand and not ctx.is_time_budget_low(reserve_s=12.0):
                try:
                    verifications = await self._verifier.run(ctx, cycle_candidates)
                except asyncio.CancelledError:
                    raise
                except Exception as verif_exc:
                    logger.warning("Drill-down visual verification cut short (%s) to stay within time budget.", verif_exc)
                ctx.check_cancelled()

            audit: AdversarialAuditReport | None = None
            if cycle_candidates:
                audit = await self._arbiter.run(ctx, cycle_candidates, verifications)
                ctx.check_cancelled()

            # Critique loop & targeted retry during drill-down if street-level verification fails (< 68/100)
            # OR the adversarial ACH audit emits REFUTE, and a comfortable time budget remains (>= 38 s).
            best_drill_score = max((v.visual_match_score for v in verifications), default=0)
            any_drill_street = any(v.street_coverage_found for v in verifications)
            should_retry_drilldown = (
                bool(cycle_candidates)
                and (
                    (any_drill_street and best_drill_score < 68)
                    or (audit is not None and audit.overall_verdict == "REFUTE")
                )
                and not ctx.is_time_budget_low(reserve_s=38.0)
            )
            if should_retry_drilldown:
                try:
                    verif_by_cand_drill = {v.candidate_id: v for v in verifications}
                    failed_street_pairs = [
                        (c, verif_by_cand_drill[c.id])
                        for c in cycle_candidates
                        if c.id in verif_by_cand_drill
                        and verif_by_cand_drill[c.id].street_coverage_found
                        and verif_by_cand_drill[c.id].visual_match_score < 68
                    ]
                    retry_extra_directives: list[str] = []
                    temp_retry_exclusions: list[ExcludedLocation] = []
                    retry_excluded_spots: list[dict[str, object]] = []
                    for failed_cand, failed_verif in failed_street_pairs:
                        retry_extra_directives.append(
                            f"Do NOT repeat failed street spot '{failed_cand.name}' "
                            f"({failed_cand.lat:.6f}, {failed_cand.lng:.6f}, visual match {failed_verif.visual_match_score}/100); "
                            "search distinct streets and intersections."
                        )
                        excl_rad = max(60.0, min(200.0, float(failed_cand.uncertainty_radius_m)))
                        temp_retry_exclusions.append(
                            ExcludedLocation(
                                label=f"[Retry avoid: {failed_verif.visual_match_score}/100] {failed_cand.name}",
                                lat=failed_cand.lat,
                                lng=failed_cand.lng,
                                exclusion_radius_m=excl_rad,
                            )
                        )
                        retry_excluded_spots.append(
                            {
                                "label": failed_cand.name,
                                "lat": failed_cand.lat,
                                "lng": failed_cand.lng,
                                "visual_match_score": failed_verif.visual_match_score,
                                "exclusion_radius_m": excl_rad,
                            }
                        )

                    critique = await self._produce_critique(
                        ctx=ctx,
                        cycle=ctx.state.current_cycle,
                        best_score=best_drill_score,
                        candidates=cycle_candidates,
                        verifications=verifications,
                        audit=audit,
                        extra_directives=retry_extra_directives,
                    )
                    ctx.state.critiques.append(critique)
                    ctx.emit("cycle_refined", critique.model_dump(mode="json"), agent=self.name)

                    # Mark attempt 2 in focus_constraint to prevent candidate ID collisions (c{cycle}_r2_cand_01)
                    # and grant a fresh web-search sub-budget so the retry is never starved.
                    next_fc = dict(ctx.focus_constraint) if ctx.focus_constraint is not None else {}
                    next_fc["retry_attempt"] = 2
                    if retry_excluded_spots:
                        next_fc["retry_excluded_spots"] = retry_excluded_spots
                    ctx.focus_constraint = next_fc

                    cur_cycle = ctx.state.current_cycle
                    cur_ws = ctx.cycle_web_search_counts.get(cur_cycle, 0)
                    ctx.cycle_web_search_counts[cur_cycle] = max(0, cur_ws - 4)

                    if temp_retry_exclusions:
                        ctx.state.excluded_locations.extend(temp_retry_exclusions)
                    try:
                        refined_candidates = await self._hypothesizer.run(ctx)
                    finally:
                        if temp_retry_exclusions:
                            temp_ids = {id(item) for item in temp_retry_exclusions}
                            ctx.state.excluded_locations = [
                                item for item in ctx.state.excluded_locations if id(item) not in temp_ids
                            ]

                    ctx.check_cancelled()
                    retry_verifications: list[VisualVerificationResult] = []
                    has_retry_verifiable = any(c.uncertainty_radius_m <= 3500.0 for c in refined_candidates)
                    if refined_candidates and has_retry_verifiable and not ctx.is_time_budget_low(reserve_s=12.0):
                        retry_verifications = await self._verifier.run(ctx, refined_candidates)
                        ctx.check_cancelled()
                    if refined_candidates:
                        await self._arbiter.run(ctx, refined_candidates, retry_verifications)
                        ctx.check_cancelled()
                except asyncio.CancelledError:
                    raise
                except Exception as retry_exc:
                    logger.warning("Drill-down critique retry cut short (%s).", retry_exc)

            verdict = await self._produce_final_verdict(ctx)
            ctx.state.verdict = verdict
            ctx.state.status = "completed"
            ctx.state.completed_at = datetime.now(timezone.utc)
            ctx.emit(
                "final_report",
                {
                    "verdict": verdict.model_dump(mode="json"),
                    "cycles_executed": ctx.state.current_cycle,
                    "active_model": ctx.state.active_reasoning_model,
                    "candidates_count": len(ctx.state.candidates),
                    "drilldown_stage": (ctx.focus_constraint or {}).get("target_stage"),
                },
                agent=self.name,
            )
            return ctx.state
        except asyncio.CancelledError:
            if not any(c.cycle == ctx.state.current_cycle for c in ctx.state.candidates):
                ctx.state.current_cycle = prev_cycle
            ctx.state.status = "cancelled"
            ctx.state.completed_at = datetime.now(timezone.utc)
            ctx.state.error_message = "Drill-down cancelled by user."
            if not ctx.event_bus.is_closed:
                ctx.emit(
                    "cancelled",
                    {"investigation_id": ctx.state.investigation_id, "reason": ctx.state.error_message},
                    agent=self.name,
                )
            raise
        except Exception as exc:
            logger.exception("OrchestratorAgent drill-down error (%s)", ctx.state.investigation_id)
            if not any(c.cycle == ctx.state.current_cycle for c in ctx.state.candidates):
                ctx.state.current_cycle = prev_cycle
            ctx.state.status = "failed"
            ctx.state.completed_at = datetime.now(timezone.utc)
            ctx.state.error_message = str(exc)
            ctx.emit(
                "error",
                {"code": type(exc).__name__, "message": str(exc), "recoverable": True},
                agent=self.name,
            )
            return ctx.state

    async def _produce_critique(
        self,
        *,
        ctx: AgentContext,
        cycle: int,
        best_score: int,
        candidates: list[GeoCandidate],
        verifications: list[VisualVerificationResult],
        audit: AdversarialAuditReport | None = None,
        extra_directives: list[str] | None = None,
    ) -> CycleCritique:
        assert ctx.state.forensic_report is not None
        thinking = ctx.effective_thinking(ctx.state.config.thinking_level, minimum="medium")
        has_verifs = bool(verifications)
        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": f"Critical arbitration & refinement (Cycle {cycle} -> {cycle + 1})",
                "model": ctx.state.active_reasoning_model,
                "thinking_level": thinking,
                "message": (
                    f"Best visual score {best_score}/100 (< 80%). Analyzing mismatches and launching targeted retry."
                    if has_verifs
                    else f"Cycle {cycle} macro funnel complete (no street verification yet). Consolidating region/corridor directives for Cycle {cycle + 1}."
                ),
            },
            agent=self.name,
            cycle=cycle,
        )

        audit_compact = (
            {
                "overall_verdict": audit.overall_verdict,
                "lead_candidate_id": audit.lead_candidate_id,
                "refinement_directives": audit.refinement_directives[:4],
                "hallucination_flags": audit.hallucination_flags[:4],
            }
            if audit is not None
            else None
        )
        raw, _ = await ctx.gateway.generate_structured(
            contents=build_critique_user_prompt(
                cycle=cycle,
                forensic=ctx.state.forensic_report,
                candidates=candidates,
                verifications=verifications,
                audit_summary=audit_compact,
            ),
            response_schema=_RawCritiqueOutput,
            config=ctx.state.config,
            role="reasoning",
            system_instruction=build_critique_system_instruction(has_verifications=has_verifs),
            thinking_level=thinking,
            api_keys=ctx.api_keys,
            paid_api_key=ctx.paid_api_key,
            openrouter_api_keys=ctx.openrouter_api_keys,
            timeout_override_s=ctx.call_timeout_seconds(floor_s=25.0, ceiling_s=45.0),
            deadline_monotonic=ctx.sub_deadline(45.0, reserve_s=5.0),
            handoff_context=ctx.build_handoff_context(),
            on_model_switch=ctx.make_model_switch_callback(self.name),
        )
        failure_reasons = list(dict.fromkeys(r.strip() for r in raw.failure_reasons if r.strip()))
        directives = list(dict.fromkeys(d.strip() for d in raw.refinement_directives if d.strip()))
        arbiter_verdict = audit.overall_verdict if audit is not None else None
        if audit is not None and audit.overall_verdict in ("REFUTE", "REFINE"):
            for d in audit.refinement_directives:
                cleaned = d.strip()
                if cleaned and cleaned not in directives:
                    directives.append(cleaned)
            for flag in audit.hallucination_flags:
                cleaned = flag.strip()
                if cleaned and cleaned not in failure_reasons:
                    failure_reasons.append(cleaned)
        if extra_directives:
            for d in extra_directives:
                cleaned = d.strip()
                if cleaned and cleaned not in directives:
                    directives.append(cleaned)
        return CycleCritique(
            cycle=cycle,
            best_score=best_score,
            arbiter_verdict=arbiter_verdict,
            rejected_candidates=raw.rejected_candidates or [c.name for c in candidates],
            failure_reasons=failure_reasons,
            refinement_directives=directives,
        )

    @staticmethod
    def _build_audit_summary_text(audit: AdversarialAuditReport | None) -> str | None:
        if audit is None:
            return None
        prov_pct = int(round(audit.provenance_verified_ratio * 100))
        lines = [
            f"- Cycle {audit.cycle} Overall ACH Verdict: {audit.overall_verdict} "
            f"(Provenance verified: {prov_pct}%, Model: {audit.model_used})",
        ]
        if audit.lead_candidate_id:
            lines.append(f"- Lead candidate: {audit.lead_candidate_id}")
        if audit.hallucination_flags:
            lines.append("- Hallucination / provenance flags:")
            for flag in audit.hallucination_flags[:8]:
                lines.append(f"  * {flag}")
        if audit.hypothesis_audits:
            lines.append("- Per-candidate ACH audits:")
            for ha in audit.hypothesis_audits[:6]:
                sup = "; ".join(ha.supporting_evidence[:2]) or "none"
                con = "; ".join(ha.contradicting_evidence[:2]) or "none"
                lines.append(
                    f"  * {ha.candidate_id} ({ha.candidate_name}): {ha.verdict} "
                    f"(falsification={ha.falsification_score}/100) | supporting: {sup} | contradicting: {con}"
                )
        return "\n".join(lines)

    @staticmethod
    def _build_excluded_locations_summary(ctx: AgentContext) -> str | None:
        if not ctx.state.excluded_locations:
            return None
        lines = [
            f"- {ex.label}: ({ex.lat:.6f}, {ex.lng:.6f}), exclusion radius {ex.exclusion_radius_m:.0f} m"
            for ex in ctx.state.excluded_locations
        ]
        return "\n".join(lines)

    @staticmethod
    def _build_zone_constraint_summary(ctx: AgentContext) -> str | None:
        lines: list[str] = []
        pa = ctx.state.predefined_area
        if pa is not None:
            bbox_txt = (
                f", bbox=[{pa.bbox[0]:.4f}, {pa.bbox[1]:.4f}, {pa.bbox[2]:.4f}, {pa.bbox[3]:.4f}]"
                if pa.bbox and len(pa.bbox) == 4
                else ""
            )
            lines.append(
                f"- Predefined area ({pa.area_type}): {pa.label} | center=({pa.lat:.5f}, {pa.lng:.5f}), "
                f"radius={pa.radius_m:.0f} m{bbox_txt}"
            )
        fc = ctx.focus_constraint
        if fc and fc.get("focus_lat") is not None and fc.get("focus_lng") is not None:
            lines.append(
                f"- Active focus zone ({fc.get('target_stage', 'zone')}): {fc.get('focus_label', 'Selected zone')} | "
                f"center=({fc.get('focus_lat')}, {fc.get('focus_lng')}), radius={fc.get('focus_radius_m')} m"
            )
        return "\n".join(lines) if lines else None

    async def _produce_final_verdict(self, ctx: AgentContext) -> FinalVerdict:
        assert ctx.state.forensic_report is not None
        thinking = ctx.effective_thinking(ctx.state.config.thinking_level, minimum="medium")
        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": "Final arbitration & GEOINT dossier compilation",
                "model": ctx.state.active_reasoning_model,
                "thinking_level": thinking,
                "message": "Consolidating final coordinates, error margin, visual evidence, and manual verification links.",
            },
            agent=self.name,
        )

        # 1. Filter candidates: prioritize active-cycle valid candidates, falling back to latest cycle
        #    with valid candidates, strictly excluding excluded_locations and out-of-predefined-area points.
        def _is_candidate_valid(cand: GeoCandidate) -> bool:
            return (
                is_point_in_excluded_locations(cand.lat, cand.lng, ctx.state) is None
                and not is_point_outside_predefined_area(cand.lat, cand.lng, ctx.state)
            )

        all_candidates = list(ctx.state.candidates)
        all_candidates_violated = False
        eligible_candidates: list[GeoCandidate] = []

        active_cycle = ctx.state.current_cycle
        active_valid = [c for c in all_candidates if c.cycle == active_cycle and _is_candidate_valid(c)]
        if active_valid:
            eligible_candidates = active_valid
        else:
            distinct_cycles = sorted({c.cycle for c in all_candidates}, reverse=True)
            for cyc in distinct_cycles:
                cyc_valid = [c for c in all_candidates if c.cycle == cyc and _is_candidate_valid(c)]
                if cyc_valid:
                    eligible_candidates = cyc_valid
                    break

        if not eligible_candidates and all_candidates:
            # Graceful fallback ONLY when every candidate ever produced violated an exclusion or zone boundary
            all_candidates_violated = True
            active_any = [c for c in all_candidates if c.cycle == active_cycle]
            eligible_candidates = active_any if active_any else all_candidates

        eligible_by_id = {c.id: c for c in eligible_candidates}
        verif_by_cand: dict[str, VisualVerificationResult] = {v.candidate_id: v for v in ctx.state.verifications}
        eligible_verifications = [verif_by_cand[c.id] for c in eligible_candidates if c.id in verif_by_cand]

        # 2. Gather adversarial ACH audit context
        latest_audit = ctx.state.adversarial_audits[-1] if ctx.state.adversarial_audits else None
        audit_by_cand: dict[str, str] = {}
        for rep in ctx.state.adversarial_audits:
            for ha in rep.hypothesis_audits:
                audit_by_cand[ha.candidate_id] = ha.verdict

        # 3. Deterministic candidate ranking (fixes broken visual_match_score > 0 fallback)
        fallback_cand: GeoCandidate | None = (
            max(
                eligible_candidates,
                key=lambda c: self._score_candidate_deterministic(
                    c,
                    verif=verif_by_cand.get(c.id),
                    ach_verdict=audit_by_cand.get(c.id),
                ),
            )
            if eligible_candidates
            else None
        )

        def _deterministic_verdict() -> _RawFinalVerdictOutput:
            assert fallback_cand is not None
            fb_verif = verif_by_cand.get(fallback_cand.id)
            if fb_verif is not None and fb_verif.visual_match_score >= 65:
                fb_score = fb_verif.visual_match_score
            elif fb_verif is not None and fb_verif.street_coverage_found and fb_verif.visual_match_score < 40:
                fb_score = min(35, fb_verif.visual_match_score)
            else:
                fb_score = int(round(fallback_cand.prior_confidence * 100))
            return _RawFinalVerdictOutput(
                best_candidate_id=fallback_cand.id,
                lat=fallback_cand.lat,
                lng=fallback_cand.lng,
                estimated_error_m=max(5.0, fallback_cand.uncertainty_radius_m),
                confidence_score=max(10, min(99, fb_score)),
                location_label=fallback_cand.name,
                country=fallback_cand.country,
                region=fallback_cand.region,
                city=fallback_cand.city,
                address_or_street=fallback_cand.street_hint,
                summary=fallback_cand.rationale,
                key_evidence=list(fallback_cand.supporting_clues[:5]),
                caveats=["Synthesis consolidated directly within the user-specified time budget."],
            )

        # 4. LLM synthesis over ONLY filtered eligible candidates/verifications + audit/exclusion/zone summaries
        if fallback_cand is not None and ctx.is_time_budget_low(reserve_s=14.0):
            raw_verdict = _deterministic_verdict()
        else:
            try:
                raw_verdict, _ = await ctx.gateway.generate_structured(
                    contents=build_verdict_user_prompt(
                        forensic=ctx.state.forensic_report,
                        candidates=eligible_candidates,
                        verifications=eligible_verifications,
                        adversarial_audit_summary=self._build_audit_summary_text(latest_audit),
                        excluded_locations_summary=self._build_excluded_locations_summary(ctx),
                        zone_constraint_summary=self._build_zone_constraint_summary(ctx),
                    ),
                    response_schema=_RawFinalVerdictOutput,
                    config=ctx.state.config,
                    role="fast",
                    system_instruction=build_verdict_system_instruction(),
                    thinking_level="low",
                    api_keys=ctx.api_keys,
                    paid_api_key=ctx.paid_api_key,
                    openrouter_api_keys=ctx.openrouter_api_keys,
                    timeout_override_s=ctx.call_timeout_seconds(floor_s=8.0, ceiling_s=22.0, reserve_s=1.0),
                    deadline_monotonic=ctx.sub_deadline(22.0, reserve_s=0.5, libre_max_s=35.0),
                    handoff_context=ctx.build_handoff_context(),
                    on_model_switch=None,
                )
            except asyncio.CancelledError:
                raise
            except Exception as verdict_exc:
                if fallback_cand is None:
                    raise
                logger.warning(
                    "LLM verdict synthesis unavailable (%s) -> deterministic fallback to best candidate %s",
                    verdict_exc,
                    fallback_cand.id,
                )
                raw_verdict = _deterministic_verdict()

        # 5. Deterministic Post-LLM Anti-Hallucination Clamping
        raw_id = (raw_verdict.best_candidate_id or "").strip() or None
        raw_lat = float(raw_verdict.lat)
        raw_lng = float(raw_verdict.lng)
        raw_coords_invalid = (
            is_point_in_excluded_locations(raw_lat, raw_lng, ctx.state) is not None
            or is_point_outside_predefined_area(raw_lat, raw_lng, ctx.state)
        )

        overridden_candidate = False
        if raw_id is not None and raw_id in eligible_by_id:
            chosen_cand: GeoCandidate | None = eligible_by_id[raw_id]
        else:
            chosen_cand = fallback_cand
            overridden_candidate = fallback_cand is not None and (raw_id is not None or raw_coords_invalid)

        chosen_cand_id = chosen_cand.id if chosen_cand is not None else None
        chosen_verif = verif_by_cand.get(chosen_cand_id) if chosen_cand_id else None
        street_available = bool(chosen_verif and chosen_verif.street_coverage_found)
        visual_score = chosen_verif.visual_match_score if chosen_verif else 0
        best_photo = chosen_verif.best_photo if chosen_verif else None

        # Snap coordinates to confirmed street photo (>= 80) or anchor to chosen_cand on drift / violation
        lat = raw_lat
        lng = raw_lng
        if (
            chosen_verif is not None
            and chosen_verif.street_coverage_found
            and chosen_verif.visual_match_score >= VISUAL_CONFIRMATION_THRESHOLD
            and chosen_verif.best_photo is not None
        ):
            lat = float(chosen_verif.best_photo.lat)
            lng = float(chosen_verif.best_photo.lng)
        elif chosen_cand is not None:
            drift_m = haversine_m(lat, lng, chosen_cand.lat, chosen_cand.lng)
            drift_limit_m = max(500.0, float(chosen_cand.uncertainty_radius_m))
            if overridden_candidate or drift_m > drift_limit_m or raw_coords_invalid:
                lat = float(chosen_cand.lat)
                lng = float(chosen_cand.lng)

        location_label = raw_verdict.location_label.strip()
        country = raw_verdict.country.strip()
        region = raw_verdict.region.strip() if raw_verdict.region else None
        city = raw_verdict.city.strip() if raw_verdict.city else None
        address_or_street = raw_verdict.address_or_street.strip() if raw_verdict.address_or_street else None
        summary = raw_verdict.summary.strip()
        key_evidence = [e.strip() for e in raw_verdict.key_evidence if e.strip()]
        estimated_error_m = float(raw_verdict.estimated_error_m)
        confidence_score = int(raw_verdict.confidence_score)

        if overridden_candidate and chosen_cand is not None:
            location_label = chosen_cand.name
            country = chosen_cand.country
            region = chosen_cand.region
            city = chosen_cand.city
            address_or_street = chosen_cand.street_hint
            summary = chosen_cand.rationale
            key_evidence = list(chosen_cand.supporting_clues[:5]) or key_evidence
            estimated_error_m = max(5.0, float(chosen_cand.uncertainty_radius_m))
            if chosen_verif is not None and chosen_verif.visual_match_score >= 65:
                confidence_score = max(10, min(99, int(chosen_verif.visual_match_score)))
            else:
                confidence_score = max(10, min(99, int(round(float(chosen_cand.prior_confidence) * 100))))

        # Enforce honest error floor and confidence caps when not visually confirmed
        is_visually_confirmed = chosen_verif is not None and chosen_verif.visual_match_score >= 65
        chosen_ach = audit_by_cand.get(chosen_cand.id) if chosen_cand is not None else None
        if not is_visually_confirmed and chosen_cand is not None:
            estimated_error_m = max(estimated_error_m, float(chosen_cand.uncertainty_radius_m))
            confidence_cap = 78 if chosen_cand.source != "visual_reasoning" else 62
            confidence_score = min(confidence_score, confidence_cap)
            # If zero visual match AND zero tool provenance (0%) on an unverified visual/Venn guess,
            # NEVER report a falsely tight 2 km radius when only a broad regional prior backed it!
            if (
                visual_score == 0
                and latest_audit is not None
                and latest_audit.provenance_verified_ratio <= 0.0
                and chosen_cand.source in ("visual_reasoning", "zone_intersection")
            ):
                parent_radii = [
                    float(c.uncertainty_radius_m)
                    for c in all_candidates
                    if c.cycle < chosen_cand.cycle and c.uncertainty_radius_m > estimated_error_m
                ]
                honest_floor = max(15000.0, min(parent_radii)) if parent_radii else 15000.0
                estimated_error_m = max(estimated_error_m, honest_floor)
                confidence_score = min(confidence_score, 40)
        if not is_visually_confirmed and (
            (latest_audit is not None and latest_audit.overall_verdict == "REFUTE")
            or chosen_ach == "REFUTE"
        ):
            confidence_score = min(confidence_score, 45)
        elif chosen_ach == "REFUTE":
            confidence_score = min(confidence_score, 45)

        caveats = list(dict.fromkeys(c.strip() for c in raw_verdict.caveats if c.strip()))
        if latest_audit is not None:
            for flag in latest_audit.hallucination_flags:
                cleaned = flag.strip()
                if cleaned and cleaned not in caveats:
                    caveats.append(cleaned)
        if all_candidates_violated:
            viol_note = (
                "All generated candidates overlapped an excluded location or lay outside the active search zone; "
                "manual review required."
            )
            if viol_note not in caveats:
                caveats.append(viol_note)
        if not street_available and not any("street" in c.lower() or "coverage" in c.lower() for c in caveats):
            caveats.append(
                "No street-level visual verification available for this area; satellite / manual verification recommended."
            )

        heading = ctx.state.forensic_report.estimated_camera_heading_deg
        if heading is None and ctx.state.exif is not None:
            heading = ctx.state.exif.gps_img_direction_deg
        if heading is None and best_photo is not None and best_photo.compass_angle_deg is not None:
            heading = best_photo.compass_angle_deg

        ach_verdict = latest_audit.overall_verdict if latest_audit is not None else None
        provenance_score = (
            int(round(latest_audit.provenance_verified_ratio * 100))
            if latest_audit is not None
            else None
        )
        causal_scene_summary = (
            ctx.state.forensic_report.causal_scene.scene_activity_narrative.strip()
            if (
                ctx.state.forensic_report is not None
                and ctx.state.forensic_report.causal_scene is not None
                and ctx.state.forensic_report.causal_scene.scene_activity_narrative
                and ctx.state.forensic_report.causal_scene.scene_activity_narrative.strip()
            )
            else None
        )

        lat_r = round(lat, 6)
        lng_r = round(lng, 6)
        return FinalVerdict(
            lat=lat_r,
            lng=lng_r,
            estimated_error_m=max(5.0, round(estimated_error_m, 1)),
            confidence_score=max(0, min(100, confidence_score)),
            visual_match_score=visual_score,
            location_label=location_label,
            country=country,
            region=region,
            city=city,
            address_or_street=address_or_street,
            best_candidate_id=chosen_cand_id,
            best_evidence_photo=best_photo,
            street_coverage_available=street_available,
            summary=summary,
            key_evidence=key_evidence,
            caveats=caveats,
            ach_verdict=ach_verdict,
            provenance_score=provenance_score,
            causal_scene_summary=causal_scene_summary,
            verification_links=build_verification_links(lat_r, lng_r, heading_deg=heading),
        )
