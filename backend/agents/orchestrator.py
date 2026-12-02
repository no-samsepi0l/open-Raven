"""Agent 4: OrchestratorAgent — Asynchronous state machine, critique loop, and final verdict."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, BaseAgent
from backend.agents.forensic_extractor import ForensicExtractorAgent
from backend.agents.geo_hypothesizer import GeoHypothesizerAgent
from backend.agents.street_verifier import StreetImageryVerifierAgent
from backend.core.model_registry import elevate_thinking_level
from backend.prompts.orchestrator_prompt import (
    build_critique_system_instruction,
    build_critique_user_prompt,
    build_verdict_system_instruction,
    build_verdict_user_prompt,
)
from backend.schemas.investigation import (
    CycleCritique,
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

            # STEP 1: Forensic extraction & Local neural prior (PLONK CVPR 2025 + GeoCLIP) IN PARALLEL!
            # Zero added latency: the neural prior runs on CPU while Gemini extracts forensic clues.
            is_mocked_gw = (
                ctx.gateway._injected_clients is not None  # noqa: SLF001
                or ctx.gateway._injected_paid_client is not None  # noqa: SLF001
                or ctx.gateway._openrouter_http_client is not None  # noqa: SLF001
            )
            should_run_neural_prior = (
                not is_mocked_gw
                and ctx.state.predefined_area is None
                and is_neural_geo_prior_available()
                and not ctx.is_time_budget_low(reserve_s=22.0)
            )
            if should_run_neural_prior:
                extra_geo_imgs = [ex.gemini_bytes for ex in ctx.additional_images[:2]]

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
                            timeout=18.0,
                        )
                    except Exception as np_exc:
                        logger.warning("Cycle 1 neural prior skipped (%s).", np_exc)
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
                    if not forensic_report.convergence_zones:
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

            # STEP 2 & 3: Macro -> Micro loop + active visual verification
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

                any_street_coverage = any(v.street_coverage_found for v in cycle_verifications)
                best_visual_score = max((v.visual_match_score for v in cycle_verifications), default=0)
                best_prior_conf = max((c.prior_confidence for c in cycle_candidates), default=0.0)

                # Stop or critical-refinement loop decision (respects time budget)
                if ctx.is_time_budget_low(reserve_s=20.0):
                    break
                if any_street_coverage and best_visual_score >= VISUAL_CONFIRMATION_THRESHOLD:
                    break

                should_refine = (
                    cycle < end_cycle
                    and (
                        (any_street_coverage and best_visual_score < VISUAL_CONFIRMATION_THRESHOLD)
                        or (not any_street_coverage and best_prior_conf < PRIOR_CONFIDENCE_NO_COVERAGE_THRESHOLD)
                    )
                )
                if not should_refine:
                    break

                critique = await self._produce_critique(
                    ctx=ctx,
                    cycle=cycle,
                    best_score=best_visual_score,
                    candidates=cycle_candidates,
                    verifications=cycle_verifications,
                )
                ctx.state.critiques.append(critique)
                ctx.emit("cycle_refined", critique.model_dump(mode="json"), agent=self.name, cycle=cycle)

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

            # Critique loop & targeted retry during drill-down if street-level verification fails (< 68/100)
            # and a comfortable time budget remains (>= 38 s) — avoids getting stuck on a single failed attempt!
            best_drill_score = max((v.visual_match_score for v in verifications), default=0)
            any_drill_street = any(v.street_coverage_found for v in verifications)
            if (
                any_drill_street
                and best_drill_score < 68
                and not ctx.is_time_budget_low(reserve_s=38.0)
            ):
                try:
                    critique = await self._produce_critique(
                        ctx=ctx,
                        cycle=ctx.state.current_cycle,
                        best_score=best_drill_score,
                        candidates=cycle_candidates,
                        verifications=verifications,
                    )
                    ctx.state.critiques.append(critique)
                    ctx.emit("cycle_refined", critique.model_dump(mode="json"), agent=self.name)
                    refined_candidates = await self._hypothesizer.run(ctx)
                    ctx.check_cancelled()
                    if refined_candidates and not ctx.is_time_budget_low(reserve_s=12.0):
                        await self._verifier.run(ctx, refined_candidates)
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
    ) -> CycleCritique:
        assert ctx.state.forensic_report is not None
        thinking = ctx.effective_thinking(ctx.state.config.thinking_level, minimum="medium")
        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": f"Critical arbitration & refinement (Cycle {cycle} -> {cycle + 1})",
                "model": ctx.state.active_reasoning_model,
                "thinking_level": thinking,
                "message": f"Best visual score {best_score}/100 (< 80%). Analyzing mismatches and launching targeted retry.",
            },
            agent=self.name,
            cycle=cycle,
        )

        raw, _ = await ctx.gateway.generate_structured(
            contents=build_critique_user_prompt(
                cycle=cycle,
                forensic=ctx.state.forensic_report,
                candidates=candidates,
                verifications=verifications,
            ),
            response_schema=_RawCritiqueOutput,
            config=ctx.state.config,
            role="reasoning",
            system_instruction=build_critique_system_instruction(),
            thinking_level=thinking,
            api_keys=ctx.api_keys,
            paid_api_key=ctx.paid_api_key,
            openrouter_api_keys=ctx.openrouter_api_keys,
            timeout_override_s=ctx.call_timeout_seconds(floor_s=25.0, ceiling_s=45.0),
            deadline_monotonic=ctx.sub_deadline(45.0, reserve_s=5.0),
            handoff_context=ctx.build_handoff_context(),
            on_model_switch=ctx.make_model_switch_callback(self.name),
        )
        return CycleCritique(
            cycle=cycle,
            best_score=best_score,
            rejected_candidates=raw.rejected_candidates or [c.name for c in candidates],
            failure_reasons=raw.failure_reasons,
            refinement_directives=raw.refinement_directives,
        )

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

        verif_by_cand = {v.candidate_id: v for v in ctx.state.verifications}
        best_verif = max(
            ctx.state.verifications,
            key=lambda v: (v.visual_match_score, 1 if v.street_coverage_found else 0),
            default=None,
        )
        best_cand = (
            next((c for c in ctx.state.candidates if best_verif and c.id == best_verif.candidate_id), None)
            if best_verif and best_verif.visual_match_score > 0
            else max(ctx.state.candidates, key=lambda c: c.prior_confidence, default=None)
        )

        heading = ctx.state.forensic_report.estimated_camera_heading_deg
        if heading is None and ctx.state.exif is not None:
            heading = ctx.state.exif.gps_img_direction_deg

        def _deterministic_verdict() -> _RawFinalVerdictOutput:
            assert best_cand is not None
            fb_verif = verif_by_cand.get(best_cand.id)
            fb_score = (
                fb_verif.visual_match_score
                if fb_verif and fb_verif.visual_match_score > 0
                else int(round(best_cand.prior_confidence * 100))
            )
            return _RawFinalVerdictOutput(
                best_candidate_id=best_cand.id,
                lat=best_cand.lat,
                lng=best_cand.lng,
                estimated_error_m=max(5.0, best_cand.uncertainty_radius_m),
                confidence_score=max(10, min(99, fb_score)),
                location_label=best_cand.name,
                country=best_cand.country,
                region=best_cand.region,
                city=best_cand.city,
                address_or_street=best_cand.street_hint,
                summary=best_cand.rationale,
                key_evidence=list(best_cand.supporting_clues[:5]),
                caveats=["Synthesis consolidated directly within the user-specified time budget."],
            )

        # If time budget is nearly exhausted (<= 14s), conclude immediately in 0 ms without another LLM call!
        if best_cand is not None and ctx.is_time_budget_low(reserve_s=14.0):
            raw_verdict = _deterministic_verdict()
        else:
            try:
                raw_verdict, _ = await ctx.gateway.generate_structured(
                    contents=build_verdict_user_prompt(
                        forensic=ctx.state.forensic_report,
                        candidates=ctx.state.candidates,
                        verifications=ctx.state.verifications,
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
                if best_cand is None:
                    raise
                logger.warning(
                    "LLM verdict synthesis unavailable (%s) -> deterministic fallback to best candidate %s",
                    verdict_exc,
                    best_cand.id,
                )
                raw_verdict = _deterministic_verdict()

        chosen_cand_id = raw_verdict.best_candidate_id or (best_cand.id if best_cand else None)
        chosen_verif = verif_by_cand.get(chosen_cand_id) if chosen_cand_id else best_verif
        street_available = bool(chosen_verif and chosen_verif.street_coverage_found)
        visual_score = chosen_verif.visual_match_score if chosen_verif else 0
        best_photo = chosen_verif.best_photo if chosen_verif else None

        caveats = [c.strip() for c in raw_verdict.caveats if c.strip()]
        if not street_available and not any("street" in c.lower() or "coverage" in c.lower() for c in caveats):
            caveats.append(
                "No street-level visual verification available for this area; satellite / manual verification recommended."
            )

        lat = round(float(raw_verdict.lat), 6)
        lng = round(float(raw_verdict.lng), 6)
        return FinalVerdict(
            lat=lat,
            lng=lng,
            estimated_error_m=max(5.0, round(float(raw_verdict.estimated_error_m), 1)),
            confidence_score=raw_verdict.confidence_score,
            visual_match_score=visual_score,
            location_label=raw_verdict.location_label.strip(),
            country=raw_verdict.country.strip(),
            region=raw_verdict.region.strip() if raw_verdict.region else None,
            city=raw_verdict.city.strip() if raw_verdict.city else None,
            address_or_street=raw_verdict.address_or_street.strip() if raw_verdict.address_or_street else None,
            best_candidate_id=chosen_cand_id,
            best_evidence_photo=best_photo,
            street_coverage_available=street_available,
            summary=raw_verdict.summary.strip(),
            key_evidence=[e.strip() for e in raw_verdict.key_evidence if e.strip()],
            caveats=caveats,
            verification_links=build_verification_links(lat, lng, heading_deg=heading),
        )
