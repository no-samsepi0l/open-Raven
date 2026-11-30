#!/usr/bin/env python3
"""
Benchmark automatisé Open-Raven : exécute en boucle un jeu de photos géotaguées (EXIF GPS retiré
avant envoi pour zéro triche) et calcule les statistiques réelles de précision :
  - % Bon pays
  - % Région / Ville (< 25 km)
  - % Quartier (< 2,5 km)
  - % Rue exacte (< 150 m)
  - Erreur médiane, erreur moyenne, temps moyen et mode `--vpr-only` (0 quota Gemini).

Exemples :
  ./backend/.venv/bin/python scripts/benchmark_accuracy.py --manifest tests/benchmark_manifest.json --cycles 3
  ./backend/.venv/bin/python scripts/benchmark_accuracy.py --folder ~/benchmark_photos --vpr-only --radius-m 1200
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agents.base import AgentContext
from backend.agents.orchestrator import OrchestratorAgent
from backend.api.routes import build_default_imagery_aggregator, build_default_tool_bundle
from backend.core.config import get_settings
from backend.core.gemini_client import GeminiGateway
from backend.core.session_store import SessionStore
from backend.providers.base import haversine_m
from backend.schemas.models import ModelConfigOverride
from backend.tools.cycle3_street_hunter import run_cycle3_local_street_hunt
from backend.tools.exif_extractor import extract_exif_from_raw_bytes
from backend.tools.image_utils import prepare_investigation_image


@dataclass
class BenchmarkItem:
    image_path: Path
    truth_lat: float
    truth_lng: float
    truth_country: str = ""
    label: str = ""


@dataclass
class BenchmarkResult:
    image: str
    label: str
    mode: str
    cycles_run: int
    pred_lat: float | None
    pred_lng: float | None
    pred_country: str
    error_m: float | None
    country_ok: bool
    within_25km: bool
    within_2_5km: bool
    within_150m: bool
    lightglue_inliers: int
    elapsed_s: float
    error_msg: str | None = None


def strip_exif_jpeg(image_path: Path) -> bytes:
    """Supprime intégralement les métadonnées EXIF/GPS afin que l'IA ne puisse jamais tricher."""
    raw = image_path.read_bytes()
    with Image.open(io.BytesIO(raw)) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = (transposed if transposed is not None else img).convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


def load_benchmark_items(*, manifest: Path | None, folder: Path | None) -> list[BenchmarkItem]:
    items: list[BenchmarkItem] = []
    if manifest is not None:
        raw_list = json.loads(manifest.read_text(encoding="utf-8"))
        base_dir = manifest.parent
        for row in raw_list:
            img_p = Path(row["image"])
            if not img_p.is_absolute():
                img_p = (base_dir / img_p).resolve()
            items.append(
                BenchmarkItem(
                    image_path=img_p,
                    truth_lat=float(row["lat"]),
                    truth_lng=float(row["lng"]),
                    truth_country=str(row.get("country") or ""),
                    label=str(row.get("label") or img_p.name),
                )
            )
    elif folder is not None:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() not in exts or not p.is_file():
                continue
            raw = p.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
                fmt = (im.format or "JPEG").upper()
            exif = extract_exif_from_raw_bytes(
                raw,
                transposed_width=w,
                transposed_height=h,
                raw_width=w,
                raw_height=h,
                image_format=fmt,
                orientation_applied=False,
            )
            if exif.gps_lat is not None and exif.gps_lng is not None:
                items.append(
                    BenchmarkItem(
                        image_path=p,
                        truth_lat=float(exif.gps_lat),
                        truth_lng=float(exif.gps_lng),
                        label=p.name,
                    )
                )
    return items


async def evaluate_one_item(
    item: BenchmarkItem,
    *,
    vpr_only: bool,
    cycles: int,
    radius_m: float,
    time_budget_s: int | None,
    thinking: str,
) -> BenchmarkResult:
    t0 = time.monotonic()
    settings = get_settings()
    clean_jpeg = strip_exif_jpeg(item.image_path)
    prep = prepare_investigation_image(clean_jpeg)

    store = SessionStore(ttl_seconds=600)
    gateway = GeminiGateway(settings=settings)
    aggregator = build_default_imagery_aggregator(settings)
    tools = build_default_tool_bundle(settings)

    override = ModelConfigOverride(
        thinking_level=thinking,  # type: ignore[arg-type]
        max_cycles=1,
        time_budget_seconds=time_budget_s,
    )
    resolved = settings.resolve_model_config(override)
    session = store.create_session(
        filename=item.image_path.name,
        config=resolved,
        original_bytes=prep.original_bytes,
        original_ext=prep.original_ext,
        original_media_type=prep.original_media_type,
        gemini_jpeg_bytes=prep.gemini_jpeg_bytes,
    )
    ctx = AgentContext(
        state=session.state,
        event_bus=session.event_bus,
        gateway=gateway,
        gemini_image_bytes=prep.gemini_jpeg_bytes,
        full_res_image_bytes=prep.original_bytes,
        imagery_aggregator=aggregator,
        session_store=store,
        tool_bundle=tools,
        http_user_agent=settings.http_user_agent,
    )

    try:
        if vpr_only:
            # Mode 0 quota API : teste uniquement le Chasseur de Rue local PyTorch dans un rayon simulé Cycle 2 !
            hunt = await run_cycle3_local_street_hunt(
                ctx=ctx,
                focus_lat=item.truth_lat,
                focus_lng=item.truth_lng,
                focus_radius_m=radius_m,
                focus_label=item.label,
            )
            elapsed = time.monotonic() - t0
            if hunt and hunt.mode == "street_vpr_lightglue" and hunt.street_hits:
                top = hunt.street_hits[0]
                err_m = haversine_m(item.truth_lat, item.truth_lng, top.photo.lat, top.photo.lng)
                return BenchmarkResult(
                    image=str(item.image_path),
                    label=item.label,
                    mode="vpr_only",
                    cycles_run=1,
                    pred_lat=top.photo.lat,
                    pred_lng=top.photo.lng,
                    pred_country=item.truth_country,
                    error_m=round(err_m, 1),
                    country_ok=True,
                    within_25km=err_m <= 25000.0,
                    within_2_5km=err_m <= 2500.0,
                    within_150m=err_m <= 150.0,
                    lightglue_inliers=top.inliers,
                    elapsed_s=round(elapsed, 2),
                )
            return BenchmarkResult(
                image=str(item.image_path),
                label=item.label,
                mode="vpr_only",
                cycles_run=1,
                pred_lat=None,
                pred_lng=None,
                pred_country="",
                error_m=None,
                country_ok=False,
                within_25km=False,
                within_2_5km=False,
                within_150m=False,
                lightglue_inliers=0,
                elapsed_s=round(elapsed, 2),
                error_msg="Aucune photo street-level exploitable dans la zone.",
            )

        orch = OrchestratorAgent()
        await orch.run(ctx, prep.exif)

        # Enchaîne automatiquement Cycle 2 (district) puis Cycle 3 (street + PyTorch) si demandé
        for target_stage in (("district", "street")[: max(0, cycles - 1)]):
            top_cand = max(
                [c for c in ctx.state.candidates if c.cycle == ctx.state.current_cycle],
                key=lambda c: -c.rank,
                default=None,
            )
            if top_cand is None:
                break
            ctx.focus_constraint = {
                "mode": "continue_zone",
                "target_stage": target_stage,
                "focus_label": top_cand.name,
                "focus_lat": top_cand.lat,
                "focus_lng": top_cand.lng,
                "focus_radius_m": top_cand.uncertainty_radius_m,
            }
            ctx.deadline_monotonic = (
                time.monotonic() + float(time_budget_s) if time_budget_s is not None else None
            )
            await orch.run_drilldown(ctx)

        verdict = ctx.state.verdict
        elapsed = time.monotonic() - t0
        if verdict is None:
            raise RuntimeError(ctx.state.error_message or "Verdict absent")
        err_m = haversine_m(item.truth_lat, item.truth_lng, verdict.lat, verdict.lng)
        country_ok = (
            item.truth_country.strip().lower() in verdict.country.strip().lower()
            if item.truth_country.strip()
            else (err_m <= 250000.0)
        )
        inliers = 0
        if ctx.cycle3_local_hunt and getattr(ctx.cycle3_local_hunt, "street_hits", None):
            inliers = int(ctx.cycle3_local_hunt.street_hits[0].inliers)

        return BenchmarkResult(
            image=str(item.image_path),
            label=item.label,
            mode=f"full_{cycles}c",
            cycles_run=ctx.state.current_cycle,
            pred_lat=verdict.lat,
            pred_lng=verdict.lng,
            pred_country=verdict.country,
            error_m=round(err_m, 1),
            country_ok=country_ok,
            within_25km=err_m <= 25000.0,
            within_2_5km=err_m <= 2500.0,
            within_150m=err_m <= 150.0,
            lightglue_inliers=inliers,
            elapsed_s=round(elapsed, 2),
        )
    except Exception as exc:
        return BenchmarkResult(
            image=str(item.image_path),
            label=item.label,
            mode="vpr_only" if vpr_only else f"full_{cycles}c",
            cycles_run=ctx.state.current_cycle,
            pred_lat=None,
            pred_lng=None,
            pred_country="",
            error_m=None,
            country_ok=False,
            within_25km=False,
            within_2_5km=False,
            within_150m=False,
            lightglue_inliers=0,
            elapsed_s=round(time.monotonic() - t0, 2),
            error_msg=str(exc),
        )


def summarize_results(results: list[BenchmarkResult]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {"total": 0}
    errs = [r.error_m for r in results if r.error_m is not None]
    return {
        "total": total,
        "completed": len(errs),
        "country_accuracy_pct": round(100.0 * sum(1 for r in results if r.country_ok) / total, 1),
        "within_25km_pct": round(100.0 * sum(1 for r in results if r.within_25km) / total, 1),
        "within_2_5km_pct": round(100.0 * sum(1 for r in results if r.within_2_5km) / total, 1),
        "within_150m_street_pct": round(100.0 * sum(1 for r in results if r.within_150m) / total, 1),
        "median_error_m": round(statistics.median(errs), 1) if errs else None,
        "mean_error_m": round(statistics.mean(errs), 1) if errs else None,
        "avg_elapsed_s": round(statistics.mean(r.elapsed_s for r in results), 2),
        "avg_lightglue_inliers": round(statistics.mean(r.lightglue_inliers for r in results), 1),
    }


async def _main_async(args: argparse.Namespace) -> int:
    items = load_benchmark_items(
        manifest=Path(args.manifest) if args.manifest else None,
        folder=Path(args.folder) if args.folder else None,
    )
    if args.limit and args.limit > 0:
        items = items[: args.limit]
    if not items:
        print("Aucune image géotaguée trouvée. Fournis --manifest <fichier.json> ou --folder <dossier>.")
        return 1

    results: list[BenchmarkResult] = []
    for idx, item in enumerate(items, start=1):
        print(f"[{idx}/{len(items)}] Évaluation de {item.label} ...", flush=True)
        res = await evaluate_one_item(
            item,
            vpr_only=args.vpr_only,
            cycles=args.cycles,
            radius_m=args.radius_m,
            time_budget_s=args.time_budget,
            thinking=args.thinking,
        )
        results.append(res)
        err_txt = f"{res.error_m:.0f} m" if res.error_m is not None else f"ERREUR ({res.error_msg})"
        print(
            f"   -> {err_txt} | inliers={res.lightglue_inliers} | {res.elapsed_s:.1f}s",
            flush=True,
        )

    summary = summarize_results(results)
    print("\n=== RÉSUMÉ BENCHMARK OPEN-RAVEN ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nRapport écrit dans : {out_p}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark en boucle de précision Open-Raven (EXIF GPS strippé).")
    parser.add_argument("--manifest", type=str, help="JSON [{'image': '...', 'lat': ..., 'lng': ..., 'country': '...'}]")
    parser.add_argument("--folder", type=str, help="Dossier de photos contenant un GPS EXIF (strippé avant analyse)")
    parser.add_argument("--vpr-only", action="store_true", help="Teste uniquement le Chasseur PyTorch local (0 appel Gemini)")
    parser.add_argument("--cycles", type=int, default=3, choices=[1, 2, 3], help="Nombre de cycles à exécuter (défaut: 3)")
    parser.add_argument("--radius-m", type=float, default=1200.0, help="Rayon du quartier simulé en mode --vpr-only")
    parser.add_argument("--time-budget", type=int, default=90, help="Budget temps par cycle en secondes")
    parser.add_argument("--thinking", type=str, default="medium", choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--limit", type=int, default=0, help="Limite le nombre d'images testées (0 = toutes)")
    parser.add_argument("--out-json", type=str, default="", help="Chemin d'export JSON du rapport complet")
    return asyncio.run(_main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
