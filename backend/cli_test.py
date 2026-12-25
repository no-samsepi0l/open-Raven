#!/usr/bin/env python3
"""Open-Raven GEOINT CLI test script: runs the live multi-agent pipeline in the terminal."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Ensure `backend.*` imports work even when launched via `python backend/cli_test.py <image>`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.table import Table  # noqa: E402

from backend.agents.base import AgentContext  # noqa: E402
from backend.agents.orchestrator import OrchestratorAgent  # noqa: E402
from backend.core.config import get_settings  # noqa: E402
from backend.core.gemini_client import GeminiConfigError, GeminiGateway  # noqa: E402
from backend.core.session_store import SessionStore  # noqa: E402
from backend.providers.factory import build_default_imagery_aggregator  # noqa: E402
from backend.schemas.models import ModelConfigOverride  # noqa: E402
from backend.tools.image_utils import prepare_investigation_image  # noqa: E402
from backend.tools.tool_registry import build_default_tool_bundle  # noqa: E402

console = Console()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open-Raven CLI — Accuracy test of the multi-agent GEOINT pipeline on a real image."
    )
    parser.add_argument("image_path", type=Path, help="Path to the image to geolocate (JPEG, PNG, WEBP)")
    parser.add_argument("--model", type=str, default=None, help="Override reasoning_model (e.g. gemini-helium)")
    parser.add_argument("--fast-model", type=str, default=None, help="Override fast_model")
    parser.add_argument("--fallback-model", type=str, default=None, help="Override fallback_model")
    parser.add_argument(
        "--thinking",
        choices=["minimal", "low", "medium", "high", "xhigh"],
        default=None,
        help="Thinking level (.env default: medium, auto-elevated to high for hypotheses/arbitration)",
    )
    parser.add_argument("--cycles", type=int, choices=[1, 2, 3], default=None, help="Maximum number of cycles (1..3)")
    parser.add_argument(
        "--grounding",
        action="store_true",
        default=None,
        help="Enable Google Search Grounding (disabled by default on Free Tier)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Save the full JSON state to this file")
    parser.add_argument(
        "--resume-cycle2-from",
        type=Path,
        default=None,
        help="Resume Cycle 2 drill-down from a validated Cycle 1 JSON report (reuses Cycle 1 forensic/candidates).",
    )
    return parser.parse_args()


async def _print_sse_stream(event_bus) -> None:
    async for event in event_bus.subscribe():
        etype = event.type
        p = event.payload
        if etype == "heartbeat":
            continue
        elif etype == "agent_started":
            console.print(
                f"[bold cyan]▶ [{event.agent}][/bold cyan] {p.get('step')} "
                f"[dim](model={p.get('model')}, thinking={p.get('thinking_level')})[/dim]"
            )
        elif etype == "model_switched":
            console.print(
                f"[bold yellow]⚡ MODEL SWITCH[/bold yellow] {p.get('from_model')} → {p.get('to_model')} "
                f"[dim](reason: {p.get('reason')})[/dim]"
            )
        elif etype == "exif_extracted":
            gps = (
                f"{p['gps_lat']:.6f}, {p['gps_lng']:.6f}"
                if p.get("gps_lat") is not None and p.get("gps_lng") is not None
                else "None"
            )
            console.print(
                f"  [dim]EXIF: {p.get('width')}x{p.get('height')} ({p.get('format')}) | "
                f"exif_transpose={'yes' if p.get('orientation_applied') else 'no'} | GPS={gps}[/dim]"
            )
        elif etype == "clue_detected":
            conf = int(float(p.get("confidence", 0)) * 100)
            bbox = p.get("bbox")
            box_txt = f" [{bbox['ymin']},{bbox['xmin']},{bbox['ymax']},{bbox['xmax']}]" if bbox else ""
            console.print(
                f"  [cyan]• Clue[/cyan] [bold]{p.get('label')}[/bold] "
                f"({p.get('category')}, {conf}%){box_txt} → {p.get('geo_implication')}"
            )
        elif etype == "bbox_ready":
            console.print(
                f"  [green]✓ {p.get('count', 0)} normalized [0, 1000] bounding boxes ready.[/green]"
            )
        elif etype == "web_search":
            console.print(
                f"  [blue]🔎 [{p.get('source')}][/blue] {p.get('query')} "
                f"[dim]→ {p.get('result_count', 0)} results ({p.get('duration_ms', 0)} ms)[/dim]"
            )
        elif etype == "overpass_query":
            if p.get("validated"):
                err_txt = f" [yellow]({p.get('error')})[/yellow]" if p.get("error") else ""
                status_tag = f"[green]VALIDATED ({p.get('elements_found', 0)} pts)[/green]{err_txt}"
            else:
                status_tag = f"[red]REJECTED ({p.get('error')})[/red]"
            console.print(f"  [magenta]◈ Overpass QL[/magenta] {p.get('purpose')} — {status_tag}")
        elif etype == "map_zone_updated":
            z = p.get("zone", {})
            console.print(
                f"  [yellow]◎ Zone ({z.get('level')})[/yellow] {z.get('label')} "
                f"({z.get('center_lat')}, {z.get('center_lng')}) radius≈{z.get('radius_km')} km"
            )
        elif etype == "candidate_verified":
            cov = p.get("street_coverage_found")
            if cov:
                bp = p.get("best_photo") or {}
                prov_info = (
                    f" via {bp.get('provider')} ({bp.get('distance_m')} m)"
                    if bp
                    else ""
                )
                console.print(
                    f"  [#10b981]✓ Verification {p.get('candidate_id')}[/#10b981]: "
                    f"visual score = [bold]{p.get('visual_match_score')}/100[/bold]{prov_info}"
                )
                if p.get("matches"):
                    console.print(f"    [green]+ Matches:[/green] {'; '.join(p['matches'][:3])}")
                if p.get("mismatches"):
                    console.print(f"    [yellow]- Mismatches:[/yellow] {'; '.join(p['mismatches'][:2])}")
                if bp.get("viewer_url"):
                    console.print(f"    [dim]Evidence: {bp['viewer_url']}[/dim]")
            else:
                console.print(
                    f"  [dim]○ {p.get('candidate_id')}: {p.get('satellite_fallback_note')}[/dim]"
                )
        elif etype == "cycle_refined":
            console.print(
                f"[bold yellow]↻ Cycle {p.get('cycle')} Refinement[/bold yellow] "
                f"(best score {p.get('best_score')}/100): "
                + "; ".join(p.get("refinement_directives", []))
            )
        elif etype == "error":
            console.print(f"[bold red]✖ Error ({p.get('code')}):[/bold red] {p.get('message')}")
        elif etype == "cancelled":
            console.print(f"[bold yellow]■ Cancelled:[/bold yellow] {p.get('reason')}")


async def _run_cli(args: argparse.Namespace) -> int:
    image_path: Path = args.image_path
    if not image_path.is_file():
        console.print(f"[bold red]Error:[/bold red] File not found: {image_path}")
        return 1

    settings = get_settings()
    if not (settings.has_gemini_key or settings.has_paid_gemini_key or settings.has_openrouter_key):
        console.print(
            Panel(
                "No AI API key is configured (GEMINI_API_KEY, GEMINI_PAID_API_KEY, or OPENROUTER_API_KEY).\n"
                "Copy [bold].env.example[/bold] to [bold].env[/bold] and add your free Google AI Studio or OpenRouter key.",
                title="Configuration Required",
                border_style="red",
            )
        )
        return 2

    override = ModelConfigOverride(
        reasoning_model=args.model,
        fast_model=args.fast_model,
        fallback_model=args.fallback_model,
        thinking_level=args.thinking if args.thinking else None,  # type: ignore[arg-type]
        max_cycles=args.cycles,
        enable_search_grounding=args.grounding,
    )
    resolved_cfg = settings.resolve_model_config(override)

    raw_bytes = image_path.read_bytes()
    prepared = prepare_investigation_image(raw_bytes)

    console.print(
        Panel(
            f"[bold]Image:[/bold] {image_path.name} ({prepared.width}x{prepared.height} after exif_transpose, "
            f"Gemini copy {prepared.gemini_width}x{prepared.gemini_height})\n"
            f"[bold]Models:[/bold] reasoning={resolved_cfg.reasoning_model} | "
            f"fallback={resolved_cfg.fallback_model} | fast={resolved_cfg.fast_model}\n"
            f"[bold]Parameters:[/bold] thinking={resolved_cfg.thinking_level} | "
            f"cycles={resolved_cfg.max_cycles} | grounding={resolved_cfg.enable_search_grounding}",
            title="OPEN-RAVEN // GEOINT CLI",
            border_style="cyan",
        )
    )

    store = SessionStore(ttl_seconds=settings.session_ttl_seconds)
    session = store.create_session(
        filename=image_path.name,
        config=resolved_cfg,
        original_bytes=prepared.original_bytes,
        original_ext=prepared.original_ext,
        original_media_type=prepared.original_media_type,
        gemini_jpeg_bytes=prepared.gemini_jpeg_bytes,
    )

    gateway = GeminiGateway(settings=settings)
    imagery_aggregator = build_default_imagery_aggregator(settings)
    tool_bundle = build_default_tool_bundle(settings)
    ctx = AgentContext(
        state=session.state,
        event_bus=session.event_bus,
        gateway=gateway,
        gemini_image_bytes=prepared.gemini_jpeg_bytes,
        full_res_image_bytes=prepared.original_bytes,
        imagery_aggregator=imagery_aggregator,
        session_store=store,
        tool_bundle=tool_bundle,
        cancel_event=session.cancel_event,
        http_user_agent=settings.http_user_agent,
    )

    orchestrator = OrchestratorAgent()
    stream_task = asyncio.create_task(_print_sse_stream(session.event_bus))
    try:
        if args.resume_cycle2_from is not None:
            from backend.schemas.investigation import InvestigationState

            prior_raw = json.loads(args.resume_cycle2_from.read_text(encoding="utf-8"))
            prior_state = InvestigationState.model_validate(prior_raw)
            # Keep current session's investigation_id so session_store.register_photo works cleanly
            prior_state.investigation_id = session.state.investigation_id
            # Keep only Cycle 1 artifacts so we cleanly re-run Cycle 2 from scratch on the validated Cycle 1 focus zone
            prior_state.current_cycle = 1
            prior_state.candidates = [c for c in prior_state.candidates if c.cycle == 1]
            prior_state.verifications = [v for v in prior_state.verifications if v.cycle == 1]
            prior_state.critiques = [cr for cr in prior_state.critiques if cr.cycle == 1]
            prior_state.overpass_queries = [q for q in prior_state.overpass_queries if q.cycle == 1]
            prior_state.web_searches = [w for w in prior_state.web_searches if w.cycle == 1]
            prior_state.verdict = None
            prior_state.config = resolved_cfg
            session.state = prior_state
            ctx.state = prior_state
            # Fast key probing before drill-down so limit=0 keys are skipped in <2s
            await ctx.gateway.probe_and_rank_keys(
                config=ctx.state.config,
                api_keys=ctx.api_keys,
                openrouter_api_keys=ctx.openrouter_api_keys,
                deadline_monotonic=ctx.deadline_monotonic,
            )
            if prior_state.candidates:
                top_c1 = prior_state.candidates[0]
                ctx.focus_constraint = {
                    "target_stage": "street",
                    "focus_label": (
                        f"{top_c1.name}, {top_c1.city}"
                        if top_c1.city and top_c1.city.lower() not in top_c1.name.lower()
                        else top_c1.name
                    ),
                    "focus_lat": top_c1.lat,
                    "focus_lng": top_c1.lng,
                    "focus_radius_m": round(max(600.0, min(15000.0, float(top_c1.uncertainty_radius_m))), 1),
                    "auto_propagated": True,
                }
            state = await orchestrator.run_drilldown(ctx)
        else:
            state = await orchestrator.run(ctx, prepared.exif)
    except GeminiConfigError as exc:
        console.print(f"[bold red]Gemini Configuration:[/bold red] {exc}")
        return 2
    finally:
        session.event_bus.close()
        await stream_task

    # Candidate table
    if state.candidates:
        table = Table(title="Ranked Geographic Candidates", border_style="cyan")
        table.add_column("#", justify="center")
        table.add_column("Cycle", justify="center")
        table.add_column("Place / Street")
        table.add_column("Coordinates")
        table.add_column("Radius ±m", justify="right")
        table.add_column("Prior", justify="right")
        table.add_column("Source")
        for c in state.candidates:
            place_txt = f"{c.name} ({c.country})"
            if c.street_hint:
                place_txt += f"\n[dim]{c.street_hint}[/dim]"
            table.add_row(
                str(c.rank),
                str(c.cycle),
                place_txt,
                f"{c.lat:.6f}, {c.lng:.6f}",
                f"{c.uncertainty_radius_m:.0f}",
                f"{int(c.prior_confidence * 100)}%",
                c.source,
            )
        console.print(table)

    # Final verdict
    if state.verdict:
        v = state.verdict
        links = v.verification_links
        addr_line = f"[bold]Address / Street:[/bold] {v.address_or_street}\n" if v.address_or_street else ""
        evidence_line = (
            f"[bold]Street-Level Evidence ({v.best_evidence_photo.provider}):[/bold] {v.best_evidence_photo.viewer_url}\n"
            if v.best_evidence_photo and v.best_evidence_photo.viewer_url
            else ""
        )
        verdict_body = (
            f"[bold green]{v.location_label}[/bold green]\n"
            f"{addr_line}"
            f"[bold]Coordinates:[/bold] {v.lat:.6f}, {v.lng:.6f} (±{v.estimated_error_m:.0f} m)\n"
            f"[bold]Confidence:[/bold] {v.confidence_score}/100 | "
            f"[bold]Visual Score:[/bold] {v.visual_match_score}/100\n\n"
            f"{v.summary}\n\n"
            f"{evidence_line}"
            f"[bold]Google Maps:[/bold] {links.google_maps}\n"
            f"[bold]Street View:[/bold] {links.google_street_view}\n"
            f"[bold]OpenStreetMap:[/bold] {links.openstreetmap}\n"
            f"[bold]Panoramax:[/bold] {links.panoramax}\n"
            f"[bold]Mapillary:[/bold] {links.mapillary}"
        )
        if v.caveats:
            verdict_body += "\n\n[yellow]Caveats:[/yellow] " + " | ".join(v.caveats)
        console.print(Panel(verdict_body, title="FINAL GEOINT VERDICT", border_style="green"))

    if args.json_out:
        args.json_out.write_text(
            json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        console.print(f"[dim]JSON report saved to {args.json_out}[/dim]")

    return 0 if state.status == "completed" else 1


def main() -> None:
    args = _parse_args()
    try:
        code = asyncio.run(_run_cli(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Keyboard interrupt received — shutting down cleanly.[/yellow]")
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
