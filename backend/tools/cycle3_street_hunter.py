"""Chasseur de Rue Cycle 3 piloté par PyTorch local (VPR + DISK/LightGlue/MAGSAC + Cross-View Satellite)."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import httpx

from backend.providers.base import haversine_m
from backend.schemas.investigation import StreetPhoto
from backend.tools.aerial_verifier import fetch_centered_aerial_orthophoto
from backend.tools.image_utils import extract_multi_angle_views
from backend.tools.local_vision_vpr import (
    LocalAerialCandidateInput,
    LocalAerialMatch,
    LocalVisionCandidateInput,
    is_local_vision_available,
    rank_aerial_orthophotos_local,
    rank_street_candidates_local,
)
from backend.tools.osm_geometry_matcher import search_osm_road_geometry

if TYPE_CHECKING:
    from backend.agents.base import AgentContext

logger = logging.getLogger(__name__)


@dataclass
class Cycle3LocalStreetHit:
    """Rue candidate classée et vérifiée géométriquement en local par PyTorch."""

    photo: StreetPhoto
    angle_tag: str
    view_bytes: bytes
    vpr_cosine: float
    raw_matches: int
    inliers: int
    inlier_ratio: float
    spatial_spread: float
    composite_score: int
    vpr_backend: str
    matcher_backend: str


@dataclass
class Cycle3LocalHuntResult:
    """Résultat agrégé du Chasseur de Rue local Cycle 3 (0 quota Gemini consommé)."""

    mode: Literal["street_vpr_lightglue", "aerial_crossview", "empty"]
    total_photos_discovered: int
    total_views_scanned: int
    providers_queried: list[str]
    search_radius_m: int
    elapsed_ms: int
    vpr_backend: str = ""
    matcher_backend: str = ""
    street_hits: list[Cycle3LocalStreetHit] = field(default_factory=list)
    aerial_hits: list[LocalAerialMatch] = field(default_factory=list)

    def format_prompt_block(self) -> str:
        """Formate un bloc factuel concis injecté dans GeoHypothesizerAgent Cycle 3."""
        if self.mode == "street_vpr_lightglue" and self.street_hits:
            lines = [
                "\n=== CHASSEUR DE RUE LOCAL PYTORCH CYCLE 3 (VPR + DISK/LIGHTGLUE + MAGSAC RANSAC — 0 APPEL API) ===",
                f"Couverture balayée : {self.total_photos_discovered} photos ({self.total_views_scanned} vues) dans ±{self.search_radius_m} m "
                f"via {', '.join(self.providers_queried)} en {self.elapsed_ms / 1000.0:.1f}s ({self.vpr_backend} + {self.matcher_backend}).",
                "Meilleures rues candidates classées géométriquement au pixel près :",
            ]
            for idx, hit in enumerate(self.street_hits[:5], start=1):
                lines.append(
                    f"  #{idx} [{hit.photo.provider} · id={hit.photo.id} · vue={hit.angle_tag}] "
                    f"coords=({hit.photo.lat:.6f}, {hit.photo.lng:.6f}) · dist={hit.photo.distance_m:.0f}m · "
                    f"score={hit.composite_score}/100 · inliers_MAGSAC={hit.inliers} (bruts={hit.raw_matches}, "
                    f"dispersion={hit.spatial_spread:.2f}) · VPR={hit.vpr_cosine:.3f}"
                )
            top = self.street_hits[0]
            if top.inliers >= 25 or top.composite_score >= 76:
                lines.append(
                    "VERROU GÉOMÉTRIQUE FORT DÉTECTÉ : ancre impérativement le Candidat #1 sur les coordonnées "
                    f"exactes ({top.photo.lat:.6f}, {top.photo.lng:.6f}) (rayon ±20 m, source='local_vpr_lightglue') "
                    "et identifie le nom exact de la rue via `geocode_place` / Overpass."
                )
            else:
                lines.append(
                    "Inspecte prioritairement ces coordonnées classées par VPR/LightGlue (en les croisant avec "
                    "les commerces/rues Overpass) pour proposer tes 3 meilleurs candidats de rue exacte."
                )
            return "\n".join(lines) + "\n"

        if self.mode == "aerial_crossview" and self.aerial_hits:
            lines = [
                "\n=== RE-RANKING CROSS-VIEW LOCAL SOL ↔ SATELLITE (AUCUNE COUVERTURE STREET-LEVEL DANS LE QUARTIER) ===",
                f"{len(self.aerial_hits)} tronçons routiers OSM scorés localement sur orthophotos Esri HD en {self.elapsed_ms / 1000.0:.1f}s :",
            ]
            for idx, ah in enumerate(self.aerial_hits[:4], start=1):
                lines.append(
                    f"  #{idx} ({ah.lat:.6f}, {ah.lng:.6f}) · score_local={ah.composite_score}/85 · "
                    f"OSM={ah.osm_geometry_score}/100 · axe={ah.orientation_agreement:.2f} · VPR={ah.visual_cosine:.3f} · {ah.label}"
                )
            lines.append(
                "Utilise prioritairement ces tronçons routiers compatibles (vérifiés par géométrie OSM + orthophoto) "
                "comme candidats Cycle 3 (source='local_crossview')."
            )
            return "\n".join(lines) + "\n"

        return ""


async def run_cycle3_local_street_hunt(
    *,
    ctx: AgentContext,
    focus_lat: float,
    focus_lng: float,
    focus_radius_m: float,
    focus_label: str,
) -> Cycle3LocalHuntResult | None:
    """
    Exécute le Chasseur de Rue local PyTorch en Cycle 3 :
      - Étages 1 & 2 : balaie Panoramax / Mapillary / KartaView sur tout le quartier Cycle 2 (jusqu'à 2,5 km),
        télécharge les vignettes en parallèle, lance VPR batch (EigenPlaces/ConvNeXt) puis vérifie le Top K
        avec DISK + LightGlue + MAGSAC RANSAC.
      - Étage 3 (si 0 photo street-level) : extrait des tronçons OSM compatibles, télécharge leurs orthophotos Esri
        et classe les meilleurs candidats en cross-view local.
    """
    if not is_local_vision_available():
        return None
    if ctx.is_time_budget_low(reserve_s=18.0):
        return None
    if not ctx.imagery_aggregator.active_providers and not ctx.tool_bundle.has_tools:
        return None

    t0 = time.monotonic()
    rem = ctx.remaining_seconds()
    if rem is None or rem >= 110.0:
        max_photos = 110
        top_k_lg = 12
        hunt_budget_s = 34.0
    elif rem >= 65.0:
        max_photos = 72
        top_k_lg = 8
        hunt_budget_s = 24.0
    else:
        max_photos = 42
        top_k_lg = 6
        hunt_budget_s = 15.0

    hunt_deadline = (
        min(time.monotonic() + hunt_budget_s, ctx.deadline_monotonic - 14.0)
        if ctx.deadline_monotonic is not None
        else time.monotonic() + hunt_budget_s
    )

    preferred_azimuth = (
        ctx.state.forensic_report.estimated_camera_heading_deg
        if ctx.state.forensic_report is not None
        else None
    )
    if preferred_azimuth is None and ctx.state.exif is not None:
        preferred_azimuth = ctx.state.exif.gps_img_direction_deg

    # Ajoute jusqu'à 3 points chauds OSM déjà trouvés dans la zone comme foyers de balayage prioritaires
    extra_hotspots: list[tuple[float, float]] = []
    for ovp in ctx.state.overpass_queries:
        for pt in ovp.extracted_points[:10]:
            plat, plng = pt.get("lat"), pt.get("lng")
            if isinstance(plat, (int, float)) and isinstance(plng, (int, float)):
                if haversine_m(focus_lat, focus_lng, float(plat), float(plng)) <= focus_radius_m:
                    extra_hotspots.append((float(plat), float(plng)))
            if len(extra_hotspots) >= 3:
                break

    ctx.emit(
        "agent_started",
        {
            "agent": "PyTorchLocalVision",
            "step": f"Chasseur de Rue PyTorch Cycle 3 ({focus_label})",
            "model": "PyTorch VPR + LightGlue (local CPU)",
            "message": (
                f"Balayage street-level large (±{int(min(2500.0, focus_radius_m))} m) puis tri VPR + "
                "appariement géométrique DISK/LightGlue/MAGSAC en local (0 quota API)."
            ),
        },
        agent="PyTorchLocalVision",
    )

    # ÉTAGES 1 & 2 : Balayage street-level multi-tuiles + VPR + LightGlue
    outcome = await ctx.imagery_aggregator.sweep_district_photos(
        focus_lat,
        focus_lng,
        radius_m=min(2500.0, max(250.0, focus_radius_m)),
        preferred_azimuth_deg=preferred_azimuth,
        extra_hotspots=extra_hotspots,
        max_photos=max_photos,
    )
    ctx.check_cancelled()

    if outcome.photos:
        vision_inputs: list[LocalVisionCandidateInput] = []
        photo_by_view_id: dict[str, tuple[StreetPhoto, str, bytes]] = {}
        sem = asyncio.Semaphore(16)

        async def _download_one(
            client: httpx.AsyncClient,
            photo: StreetPhoto,
        ) -> list[tuple[str, StreetPhoto, str, bytes]]:
            if time.monotonic() >= hunt_deadline - 6.0:
                return []
            async with sem:
                try:
                    resp = await client.get(photo.image_url)
                    if resp.status_code != 200 or len(resp.content) < 512:
                        return []
                    ctype = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
                    if not ctype.startswith("image/"):
                        return []
                    raw = resp.content
                    if photo.is_panorama_360:
                        views = extract_multi_angle_views(
                            raw,
                            pano_heading_deg=photo.compass_angle_deg,
                            preferred_azimuth_deg=preferred_azimuth,
                        )[:2]
                    else:
                        views = [("direct", raw)]
                    return [(f"{photo.id}::{tag}", photo, tag, vbytes) for tag, vbytes in views]
                except Exception:
                    return []

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(6.5, connect=3.5),
            follow_redirects=True,
            headers={"User-Agent": ctx.http_user_agent},
        ) as http_client:
            dl_batches = await asyncio.gather(*(_download_one(http_client, p) for p in outcome.photos))

        for batch in dl_batches:
            for vid, photo, tag, vbytes in batch:
                photo_by_view_id[vid] = (photo, tag, vbytes)
                vision_inputs.append(
                    LocalVisionCandidateInput(
                        item_id=vid,
                        jpeg_bytes=vbytes,
                        angle_tag=tag,
                    )
                )

        ctx.check_cancelled()
        if vision_inputs:
            exact_spot_extras = [
                ex.gemini_bytes
                for ex in ctx.additional_images
                if ex.item.proximity == "exact_spot"
            ]
            matches = await rank_street_candidates_local(
                ctx.gemini_image_bytes,
                vision_inputs,
                extra_query_images=exact_spot_extras,
                top_k_lightglue=top_k_lg,
                top_k_return=6,
                deadline_monotonic=hunt_deadline,
            )

            # Déduplique par photo.id (garde la meilleure vue d'un panorama 360°)
            hits: list[Cycle3LocalStreetHit] = []
            seen_photo_ids: set[str] = set()
            for m in matches:
                entry = photo_by_view_id.get(m.item_id)
                if entry is None:
                    continue
                photo, tag, vbytes = entry
                if photo.id in seen_photo_ids:
                    continue
                seen_photo_ids.add(photo.id)
                if ctx.session_store is not None:
                    photo.proxy_url = ctx.session_store.register_photo(
                        ctx.state.investigation_id,
                        photo.id,
                        vbytes,
                        media_type="image/jpeg",
                    )
                hits.append(
                    Cycle3LocalStreetHit(
                        photo=photo,
                        angle_tag=tag,
                        view_bytes=vbytes,
                        vpr_cosine=m.vpr_cosine,
                        raw_matches=m.raw_matches,
                        inliers=m.inliers,
                        inlier_ratio=m.inlier_ratio,
                        spatial_spread=m.spatial_spread,
                        composite_score=m.composite_score,
                        vpr_backend=m.vpr_backend,
                        matcher_backend=m.matcher_backend,
                    )
                )

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if hits:
                top = hits[0]
                ctx.emit(
                    "agent_started",
                    {
                        "agent": "PyTorchLocalVision",
                        "step": f"PyTorch Cycle 3 · {len(vision_inputs)} vues analysées ({elapsed_ms / 1000.0:.1f}s)",
                        "model": f"{top.vpr_backend} + {top.matcher_backend}",
                        "message": (
                            f"Top #1 : {top.photo.provider} ({top.photo.lat:.5f}, {top.photo.lng:.5f}) · "
                            f"score {top.composite_score}/100 · {top.inliers} inliers MAGSAC · VPR {top.vpr_cosine:.2f}"
                        ),
                    },
                    agent="PyTorchLocalVision",
                )
                return Cycle3LocalHuntResult(
                    mode="street_vpr_lightglue",
                    total_photos_discovered=len(outcome.photos),
                    total_views_scanned=len(vision_inputs),
                    providers_queried=outcome.providers_queried,
                    search_radius_m=outcome.radius_used_m,
                    elapsed_ms=elapsed_ms,
                    vpr_backend=top.vpr_backend,
                    matcher_backend=top.matcher_backend,
                    street_hits=hits,
                )

    # ÉTAGE 3 (0 couverture street-level) : Re-ranking Cross-View Sol <-> Orthophotos Esri sur tronçons OSM
    if ctx.tool_bundle.has_tools and time.monotonic() < hunt_deadline - 4.0:
        road_az = (
            ctx.state.forensic_report.road_azimuth_deg
            if ctx.state.forensic_report is not None
            else None
        )
        road_curve = (
            ctx.state.forensic_report.road_curve_ahead
            if ctx.state.forensic_report is not None
            else "unknown"
        )
        effective_az = road_az if road_az is not None else (preferred_azimuth if preferred_azimuth is not None else 0.0)
        osm_res = await search_osm_road_geometry(
            center_lat=focus_lat,
            center_lng=focus_lng,
            search_radius_m=min(2500.0, max(400.0, focus_radius_m)),
            road_azimuth_deg=effective_az,
            curve_direction=road_curve if road_curve in ("straight", "left", "right") else "any",
            user_agent=ctx.http_user_agent,
        )
        road_pts = (osm_res.get("extracted_points") or [])[:8]
        if road_pts:
            sem_a = asyncio.Semaphore(4)

            async def _fetch_aerial(
                client: httpx.AsyncClient,
                idx: int,
                pt: dict,
            ) -> LocalAerialCandidateInput | None:
                if time.monotonic() >= hunt_deadline - 2.0:
                    return None
                async with sem_a:
                    ortho, _z = await fetch_centered_aerial_orthophoto(
                        float(pt["lat"]),
                        float(pt["lng"]),
                        uncertainty_radius_m=150.0,
                        http_client=client,
                        road_azimuth_deg=road_az,
                    )
                    if not ortho:
                        return None
                    return LocalAerialCandidateInput(
                        item_id=str(pt.get("osm_id") or f"road_{idx}"),
                        lat=float(pt["lat"]),
                        lng=float(pt["lng"]),
                        ortho_bytes=ortho,
                        osm_geometry_score=int(pt.get("geometry_score") or 50),
                        road_bearing_deg=float(pt["bearing_deg"]) if pt.get("bearing_deg") is not None else None,
                        label=str(pt.get("label") or ""),
                    )

            async with httpx.AsyncClient(
                timeout=httpx.Timeout(7.0, connect=4.0),
                follow_redirects=True,
                headers={"User-Agent": ctx.http_user_agent},
            ) as http_client:
                fetched_aerial = await asyncio.gather(
                    *(_fetch_aerial(http_client, i, p) for i, p in enumerate(road_pts))
                )
            aerial_inputs = [a for a in fetched_aerial if a is not None]
            if aerial_inputs:
                aerial_hits = await rank_aerial_orthophotos_local(
                    ctx.gemini_image_bytes,
                    aerial_inputs,
                    expected_road_azimuth_deg=road_az,
                )
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                if aerial_hits:
                    ctx.emit(
                        "agent_started",
                        {
                            "agent": "PyTorchLocalVision",
                            "step": f"Cross-View Sol ↔ Satellite ({len(aerial_hits)} tronçons OSM)",
                            "model": "PyTorch VPR + Orientation Orthophoto (local CPU)",
                            "message": (
                                f"0 photo street-level dans la zone — re-ranking aérien local : "
                                f"Top #1 ({aerial_hits[0].lat:.5f}, {aerial_hits[0].lng:.5f}) · score {aerial_hits[0].composite_score}/85."
                            ),
                        },
                        agent="PyTorchLocalVision",
                    )
                    return Cycle3LocalHuntResult(
                        mode="aerial_crossview",
                        total_photos_discovered=0,
                        total_views_scanned=len(aerial_inputs),
                        providers_queried=[*outcome.providers_queried, "esri_aerial_local"],
                        search_radius_m=outcome.radius_used_m,
                        elapsed_ms=elapsed_ms,
                        aerial_hits=aerial_hits[:4],
                    )

    return Cycle3LocalHuntResult(
        mode="empty",
        total_photos_discovered=len(outcome.photos),
        total_views_scanned=0,
        providers_queried=outcome.providers_queried,
        search_radius_m=outcome.radius_used_m,
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )
