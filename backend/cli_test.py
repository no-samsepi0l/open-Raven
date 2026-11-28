#!/usr/bin/env python3
"""Script CLI de test GEOINT Open-Raven : exécute le pipeline multi-agents réel dans le terminal."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Assure les imports `backend.*` même lancé via `python backend/cli_test.py <image>`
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
        description="Open-Raven CLI — Test de précision du pipeline GEOINT multi-agents sur une image réelle."
    )
    parser.add_argument("image_path", type=Path, help="Chemin vers l'image à géolocaliser (JPEG, PNG, WEBP)")
    parser.add_argument("--model", type=str, default=None, help="Surcharge reasoning_model (ex. gemini-4-hydrogen)")
    parser.add_argument("--fast-model", type=str, default=None, help="Surcharge fast_model")
    parser.add_argument("--fallback-model", type=str, default=None, help="Surcharge fallback_model")
    parser.add_argument(
        "--thinking",
        choices=["low", "medium", "high", "xhigh"],
        default=None,
        help="Niveau de réflexion (défaut .env : medium, auto-élevé à high pour hypothèses/arbitrages)",
    )
    parser.add_argument("--cycles", type=int, choices=[1, 2, 3], default=None, help="Nombre maximal de cycles (1..3)")
    parser.add_argument(
        "--grounding",
        action="store_true",
        default=None,
        help="Active Google Search Grounding (désactivé par défaut pour le Free Tier)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Enregistre l'état complet JSON dans ce fichier")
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
                f"[dim](modèle={p.get('model')}, thinking={p.get('thinking_level')})[/dim]"
            )
        elif etype == "model_switched":
            console.print(
                f"[bold yellow]⚡ BASCULE MODÈLE[/bold yellow] {p.get('from_model')} → {p.get('to_model')} "
                f"[dim](raison: {p.get('reason')})[/dim]"
            )
        elif etype == "exif_extracted":
            gps = (
                f"{p['gps_lat']:.6f}, {p['gps_lng']:.6f}"
                if p.get("gps_lat") is not None and p.get("gps_lng") is not None
                else "Aucun"
            )
            console.print(
                f"  [dim]EXIF : {p.get('width')}x{p.get('height')} ({p.get('format')}) | "
                f"exif_transpose={'oui' if p.get('orientation_applied') else 'non'} | GPS={gps}[/dim]"
            )
        elif etype == "clue_detected":
            conf = int(float(p.get("confidence", 0)) * 100)
            bbox = p.get("bbox")
            box_txt = f" [{bbox['ymin']},{bbox['xmin']},{bbox['ymax']},{bbox['xmax']}]" if bbox else ""
            console.print(
                f"  [cyan]• Indice[/cyan] [bold]{p.get('label')}[/bold] "
                f"({p.get('category')}, {conf}%){box_txt} → {p.get('geo_implication')}"
            )
        elif etype == "bbox_ready":
            console.print(
                f"  [green]✓ {p.get('count', 0)} bounding boxes normalisées [0, 1000] prêtes.[/green]"
            )
        elif etype == "web_search":
            console.print(
                f"  [blue]🔎 [{p.get('source')}][/blue] {p.get('query')} "
                f"[dim]→ {p.get('result_count', 0)} résultats ({p.get('duration_ms', 0)} ms)[/dim]"
            )
        elif etype == "overpass_query":
            if p.get("validated"):
                err_txt = f" [yellow]({p.get('error')})[/yellow]" if p.get("error") else ""
                status_tag = f"[green]VALIDÉE ({p.get('elements_found', 0)} pts)[/green]{err_txt}"
            else:
                status_tag = f"[red]REJETÉE ({p.get('error')})[/red]"
            console.print(f"  [magenta]◈ Overpass QL[/magenta] {p.get('purpose')} — {status_tag}")
        elif etype == "map_zone_updated":
            z = p.get("zone", {})
            console.print(
                f"  [yellow]◎ Zone ({z.get('level')})[/yellow] {z.get('label')} "
                f"({z.get('center_lat')}, {z.get('center_lng')}) rayon≈{z.get('radius_km')} km"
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
                    f"  [#10b981]✓ Vérification {p.get('candidate_id')}[/#10b981] : "
                    f"score visuel = [bold]{p.get('visual_match_score')}/100[/bold]{prov_info}"
                )
                if p.get("matches"):
                    console.print(f"    [green]+ Concordances :[/green] {'; '.join(p['matches'][:3])}")
                if p.get("mismatches"):
                    console.print(f"    [yellow]- Discordances :[/yellow] {'; '.join(p['mismatches'][:2])}")
                if bp.get("viewer_url"):
                    console.print(f"    [dim]Preuve : {bp['viewer_url']}[/dim]")
            else:
                console.print(
                    f"  [dim]○ {p.get('candidate_id')} : {p.get('satellite_fallback_note')}[/dim]"
                )
        elif etype == "cycle_refined":
            console.print(
                f"[bold yellow]↻ Raffinement Cycle {p.get('cycle')}[/bold yellow] "
                f"(meilleur score {p.get('best_score')}/100) : "
                + "; ".join(p.get("refinement_directives", []))
            )
        elif etype == "error":
            console.print(f"[bold red]✖ Erreur ({p.get('code')}) :[/bold red] {p.get('message')}")
        elif etype == "cancelled":
            console.print(f"[bold yellow]■ Annulé :[/bold yellow] {p.get('reason')}")


async def _run_cli(args: argparse.Namespace) -> int:
    image_path: Path = args.image_path
    if not image_path.is_file():
        console.print(f"[bold red]Erreur :[/bold red] Fichier introuvable : {image_path}")
        return 1

    settings = get_settings()
    if not settings.has_gemini_key:
        console.print(
            Panel(
                "GEMINI_API_KEY est absente ou non configurée.\n"
                "Copiez [bold].env.example[/bold] vers [bold].env[/bold] et renseignez votre clé gratuite Google AI Studio.",
                title="Configuration requise",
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
            f"[bold]Image :[/bold] {image_path.name} ({prepared.width}x{prepared.height} après exif_transpose, "
            f"copie Gemini {prepared.gemini_width}x{prepared.gemini_height})\n"
            f"[bold]Modèles :[/bold] reasoning={resolved_cfg.reasoning_model} | "
            f"fallback={resolved_cfg.fallback_model} | fast={resolved_cfg.fast_model}\n"
            f"[bold]Paramètres :[/bold] thinking={resolved_cfg.thinking_level} | "
            f"cycles={resolved_cfg.max_cycles} | grounding={resolved_cfg.enable_search_grounding}",
            title="OPEN-RAVEN // CLI GEOINT",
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
        imagery_aggregator=imagery_aggregator,
        session_store=store,
        tool_bundle=tool_bundle,
        cancel_event=session.cancel_event,
        http_user_agent=settings.http_user_agent,
    )

    orchestrator = OrchestratorAgent()
    stream_task = asyncio.create_task(_print_sse_stream(session.event_bus))
    try:
        state = await orchestrator.run(ctx, prepared.exif)
    except GeminiConfigError as exc:
        console.print(f"[bold red]Configuration Gemini :[/bold red] {exc}")
        return 2
    finally:
        session.event_bus.close()
        await stream_task

    # Tableau des candidats
    if state.candidates:
        table = Table(title="Candidats Géographiques Classés", border_style="cyan")
        table.add_column("#", justify="center")
        table.add_column("Cycle", justify="center")
        table.add_column("Lieu / Rue")
        table.add_column("Coordonnées")
        table.add_column("Rayon ±m", justify="right")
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

    # Verdict final
    if state.verdict:
        v = state.verdict
        links = v.verification_links
        addr_line = f"[bold]Adresse / Rue :[/bold] {v.address_or_street}\n" if v.address_or_street else ""
        evidence_line = (
            f"[bold]Preuve Street-Level ({v.best_evidence_photo.provider}) :[/bold] {v.best_evidence_photo.viewer_url}\n"
            if v.best_evidence_photo and v.best_evidence_photo.viewer_url
            else ""
        )
        verdict_body = (
            f"[bold green]{v.location_label}[/bold green]\n"
            f"{addr_line}"
            f"[bold]Coordonnées :[/bold] {v.lat:.6f}, {v.lng:.6f} (±{v.estimated_error_m:.0f} m)\n"
            f"[bold]Confiance :[/bold] {v.confidence_score}/100 | "
            f"[bold]Score visuel :[/bold] {v.visual_match_score}/100\n\n"
            f"{v.summary}\n\n"
            f"{evidence_line}"
            f"[bold]Google Maps :[/bold] {links.google_maps}\n"
            f"[bold]Street View :[/bold] {links.google_street_view}\n"
            f"[bold]OpenStreetMap :[/bold] {links.openstreetmap}\n"
            f"[bold]Panoramax :[/bold] {links.panoramax}\n"
            f"[bold]Mapillary :[/bold] {links.mapillary}"
        )
        if v.caveats:
            verdict_body += "\n\n[yellow]Réserves :[/yellow] " + " | ".join(v.caveats)
        console.print(Panel(verdict_body, title="VERDICT FINAL GEOINT", border_style="green"))

    if args.json_out:
        args.json_out.write_text(
            json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        console.print(f"[dim]Rapport JSON enregistré dans {args.json_out}[/dim]")

    return 0 if state.status == "completed" else 1


def main() -> None:
    args = _parse_args()
    try:
        code = asyncio.run(_run_cli(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Interruption clavier reçue — arrêt propre.[/yellow]")
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
