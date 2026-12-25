"""Cycle 3 Street Hunter powered by local PyTorch (MegaLoc VPR + XFeat/LighterGlue + ALIKED + MAGSAC + Cross-View OSM BEV)."""

from __future__ import annotations

import asyncio
import inspect
import io
import logging
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import httpx
from PIL import Image

from backend.providers.base import haversine_m
from backend.schemas.investigation import StreetPhoto
from backend.tools.aerial_verifier import fetch_centered_aerial_orthophoto
from backend.tools.crossview_osm import (
    CrossViewOsmMatch,
    match_ground_to_osm_bev,
)
from backend.tools.image_utils import crop_equirectangular_view, extract_multi_angle_views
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
    """Candidate street ranked and geometrically verified locally with PyTorch."""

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
    """Aggregated result from the local Cycle 3 Street Hunter (0 Gemini quota used)."""

    mode: Literal["street_vpr_lightglue", "aerial_crossview", "ground_osm_bev", "empty"]
    total_photos_discovered: int
    total_views_scanned: int
    providers_queried: list[str]
    search_radius_m: int
    elapsed_ms: int
    vpr_backend: str = ""
    matcher_backend: str = ""
    street_hits: list[Cycle3LocalStreetHit] = field(default_factory=list)
    aerial_hits: list[LocalAerialMatch] = field(default_factory=list)
    crossview_osm_hits: list[CrossViewOsmMatch] = field(default_factory=list)
    camera_calibration: dict[str, Any] | None = None

    def _format_crossview_osm_block(self) -> str:
        if not self.crossview_osm_hits:
            return ""
        lines = [
            "\n=== LOCAL GROUND-TO-OSM BEV CROSS-VIEW MATCHER (ZERO STREET VIEW / FALLBACK GEOMETRY) ===",
        ]
        if self.camera_calibration:
            cal = self.camera_calibration
            lines.append(
                f"Camera calibration ({cal.get('method', 'default')}, conf={float(cal.get('confidence', 0.0)):.2f}): "
                f"HFOV={float(cal.get('fov_h_deg', 0.0)):.1f}° · pitch={float(cal.get('pitch_deg', 0.0)):+.1f}° · "
                f"roll={float(cal.get('roll_deg', 0.0)):+.1f}° · horizon_y={float(cal.get('horizon_y_norm', 0.5)):.2f}."
            )
        lines.append(
            f"Top {min(5, len(self.crossview_osm_hits))} OSM road + building footprint poses ranked by local BEV projection:"
        )
        for idx, hit in enumerate(self.crossview_osm_hits[:5], start=1):
            lines.append(
                f"  #{idx} [{hit.backend} · id={hit.item_id}] ({hit.lat:.6f}, {hit.lng:.6f}) · "
                f"heading={hit.heading_deg:.0f}° · dist={hit.distance_from_center_m:.0f}m · "
                f"bev_score={hit.bev_score}/100 · road_align={hit.road_alignment:.2f} · "
                f"bldg_align={hit.building_alignment:.2f} · junction_match={hit.intersection_match} · {hit.label}"
            )
        lines.append(
            "Prioritize these BEV-compatible OSM poses as Cycle 3 candidates "
            "(set source='local_crossview' and confirm the exact street name via `geocode_place` / Overpass)."
        )
        return "\n".join(lines) + "\n"

    def format_prompt_block(self) -> str:
        """Format a concise factual block injected into Cycle 3 GeoHypothesizerAgent."""
        blocks: list[str] = []

        if self.street_hits and self.mode == "street_vpr_lightglue":
            lines = [
                "\n=== LOCAL PYTORCH CYCLE 3 STREET HUNTER (MEGALOC VPR + XFEAT/ALIKED LIGHTGLUE + MAGSAC — 0 API CALLS) ===",
                f"Coverage swept: {self.total_photos_discovered} photos ({self.total_views_scanned} views) within ±{self.search_radius_m} m "
                f"via {', '.join(self.providers_queried)} in {self.elapsed_ms / 1000.0:.1f}s ({self.vpr_backend} + {self.matcher_backend}).",
                "Top candidate streets ranked geometrically to pixel precision:",
            ]
            for idx, hit in enumerate(self.street_hits[:5], start=1):
                lines.append(
                    f"  #{idx} [{hit.photo.provider} · id={hit.photo.id} · view={hit.angle_tag}] "
                    f"coords=({hit.photo.lat:.6f}, {hit.photo.lng:.6f}) · dist={hit.photo.distance_m:.0f}m · "
                    f"score={hit.composite_score}/100 · MAGSAC_inliers={hit.inliers} (raw={hit.raw_matches}, "
                    f"spread={hit.spatial_spread:.2f}) · VPR={hit.vpr_cosine:.3f}"
                )
            top = self.street_hits[0]
            if top.inliers >= 25 or top.composite_score >= 76:
                lines.append(
                    "STRONG GEOMETRIC LOCK DETECTED: you MUST anchor Candidate #1 on the exact coordinates "
                    f"({top.photo.lat:.6f}, {top.photo.lng:.6f}) (radius ±20 m, source='local_vpr_lightglue') "
                    "and identify the exact street name via `geocode_place` / Overpass."
                )
            elif top.inliers >= 14 or top.composite_score >= 25:
                lines.append(
                    "HIGH-SIGNAL LOCAL GEOMETRIC HIT DETECTED: Candidate #1 "
                    f"({top.photo.lat:.6f}, {top.photo.lng:.6f}, {top.inliers} MAGSAC inliers, score={top.composite_score}/100) "
                    "strongly outperformed all other swept streets/hotspots. You MUST include this exact spot among your "
                    "top 2 candidates (source='local_vpr_lightglue', radius <= 80 m) so StreetImageryVerifierAgent visually confirms it!"
                )
            else:
                lines.append(
                    "Prioritize inspecting these VPR/LightGlue-ranked coordinates (cross-referencing with "
                    "Overpass shops/streets) to propose your top 3 exact-street candidates."
                )
            blocks.append("\n".join(lines) + "\n")

        if self.aerial_hits and self.mode in ("aerial_crossview", "ground_osm_bev"):
            lines = [
                "\n=== LOCAL CROSS-VIEW GROUND ↔ SATELLITE RE-RANKING (NO STREET-LEVEL COVERAGE IN DISTRICT) ===",
                f"{len(self.aerial_hits)} OSM road segments scored locally on HD Esri orthophotos in {self.elapsed_ms / 1000.0:.1f}s "
                "(OpenCV Orthophoto Axis + Palette, local CPU):",
            ]
            for idx, ah in enumerate(self.aerial_hits[:4], start=1):
                lines.append(
                    f"  #{idx} ({ah.lat:.6f}, {ah.lng:.6f}) · local_score={ah.composite_score}/85 · "
                    f"OSM={ah.osm_geometry_score}/100 · axis={ah.orientation_agreement:.2f} · "
                    f"palette_agreement={ah.visual_cosine:.3f} · {ah.label}"
                )
            lines.append(
                "Prioritize these compatible road segments (verified via OSM geometry + orthophoto) "
                "as Cycle 3 candidates (source='local_crossview')."
            )
            blocks.append("\n".join(lines) + "\n")

        if self.crossview_osm_hits:
            blocks.append(self._format_crossview_osm_block())

        return "".join(blocks)


def _emit_agent_started(ctx: AgentContext, agent_name: str, payload: dict[str, Any]) -> None:
    emit_fn = getattr(ctx, "emit", None)
    if callable(emit_fn):
        emit_fn("agent_started", payload, agent=agent_name)
    on_progress = getattr(ctx, "on_progress", None)
    if callable(on_progress):
        on_progress("agent_started", payload)


def _slice_street_photo_views(
    raw: bytes,
    *,
    is_panorama_360: bool,
    compass_angle_deg: float | None,
    preferred_azimuth_deg: float | None,
) -> list[tuple[str, bytes]]:
    """
    Extract 6 overlapping rectilinear views for any 360° panorama OR any wide panoramic street
    photo (`width >= height * 1.7`, even when `is_panorama_360` is False).
    """
    is_wide_pano = False
    try:
        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            is_wide_pano = h > 0 and (w >= h * 1.7)
    except Exception:
        is_wide_pano = False

    if not (is_panorama_360 or is_wide_pano) or not is_wide_pano:
        return [("direct", raw)]

    if "include_diagonals" in inspect.signature(extract_multi_angle_views).parameters:
        return extract_multi_angle_views(
            raw,
            pano_heading_deg=compass_angle_deg,
            preferred_azimuth_deg=preferred_azimuth_deg,
            include_diagonals=True,
        )

    # 6 overlapping 60°-spaced rectilinear views covering all cardinal and diagonal facades
    base_heading = compass_angle_deg if compass_angle_deg is not None else 0.0
    six_sectors: list[tuple[str, float]] = [
        ("road_ahead", base_heading % 360.0),
        ("diag_front_right", (base_heading + 60.0) % 360.0),
        ("diag_back_right", (base_heading + 120.0) % 360.0),
        ("road_behind", (base_heading + 180.0) % 360.0),
        ("diag_back_left", (base_heading - 120.0) % 360.0),
        ("diag_front_left", (base_heading - 60.0) % 360.0),
    ]
    if preferred_azimuth_deg is not None:
        pref_norm = preferred_azimuth_deg % 360.0
        angles: list[tuple[str, float]] = [("target_azimuth", pref_norm)]
        for tag, ang in six_sectors:
            diff = abs(((ang - pref_norm + 180.0) % 360.0) - 180.0)
            if diff >= 22.0:
                angles.append((tag, ang))
        angles = angles[:6]
    else:
        angles = six_sectors

    views: list[tuple[str, bytes]] = []
    for tag, angle in angles:
        crop = crop_equirectangular_view(
            raw,
            center_azimuth_deg=angle,
            pano_heading_deg=base_heading,
            fov_fraction=0.34,
            max_width=960,
        )
        views.append((tag, crop))
    return views


async def _query_sequence_step(
    aggregator: Any,
    lat: float,
    lng: float,
    *,
    preferred_azimuth_deg: float | None,
) -> list[StreetPhoto]:
    """Query nearby street imagery along a sequence walk offset using `search_around` if available."""
    try:
        search_around_fn = getattr(aggregator, "search_around", None)
        if callable(search_around_fn):
            sig = inspect.signature(search_around_fn)
            kwargs: dict[str, Any] = {}
            if "radius_m" in sig.parameters:
                kwargs["radius_m"] = 65
            if "preferred_azimuth_deg" in sig.parameters:
                kwargs["preferred_azimuth_deg"] = preferred_azimuth_deg
            if "max_results" in sig.parameters:
                kwargs["max_results"] = 4
            elif "limit" in sig.parameters:
                kwargs["limit"] = 4
            res = await asyncio.wait_for(search_around_fn(lat, lng, **kwargs), timeout=4.5)
            if hasattr(res, "photos"):
                return list(res.photos)
            if isinstance(res, list):
                return list(res)
            return []

        search_hotspots_fn = getattr(aggregator, "search_street_hotspots", None)
        if callable(search_hotspots_fn):
            outcome = await asyncio.wait_for(
                search_hotspots_fn(
                    [(lat, lng)],
                    reference_lat=lat,
                    reference_lng=lng,
                    preferred_azimuth_deg=preferred_azimuth_deg,
                    primary_radius_m=55,
                    fallback_radius_m=95,
                    max_per_hotspot=4,
                    max_total_photos=4,
                ),
                timeout=4.5,
            )
            return list(outcome.photos)

        outcome = await asyncio.wait_for(
            aggregator.search_best_photos(
                lat,
                lng,
                preferred_azimuth_deg=preferred_azimuth_deg,
                primary_radius_m=55,
                fallback_radius_m=90,
                max_results=4,
            ),
            timeout=4.5,
        )
        return list(outcome.photos)
    except Exception:
        return []


async def run_cycle3_local_street_hunt(
    *,
    ctx: AgentContext,
    focus_lat: float,
    focus_lng: float,
    focus_radius_m: float,
    focus_label: str,
) -> Cycle3LocalHuntResult | None:
    """
    Run the local PyTorch Street Hunter in Cycle 3:
      - Stages 1 & 2: sweep Panoramax / Mapillary / KartaView across the Cycle 2 district (up to 2.5 km),
        slice 6-view panoramas (including wide photos with w >= 1.7*h), run batch VPR + XFeat/ALIKED + MAGSAC,
        and perform a ±80 m / ±160 m sequence walk on promising VPR hits (>= 0.55) with < 28 inliers.
      - Stage 3 / Stage 3B (0 street photos OR weak street score < 45): run Phase 4A Ground-to-OSM BEV
        cross-view matching + OpenCV orthophoto axis/palette re-ranking on compatible OSM road segments.
    """
    if not is_local_vision_available() and not ctx.tool_bundle.has_tools:
        return None
    if ctx.is_time_budget_low(reserve_s=18.0):
        return None
    if not ctx.imagery_aggregator.active_providers and not ctx.tool_bundle.has_tools:
        return None

    t0 = time.monotonic()
    rem = ctx.remaining_seconds()
    if rem is None or rem >= 110.0:
        max_photos = 110
        top_k_lg = 20
        hunt_budget_s = 38.0
    elif rem >= 65.0:
        max_photos = 76
        top_k_lg = 14
        hunt_budget_s = 26.0
    else:
        max_photos = 45
        top_k_lg = 10
        hunt_budget_s = 16.0

    hunt_deadline = (
        min(time.monotonic() + hunt_budget_s, ctx.deadline_monotonic - 14.0)
        if ctx.deadline_monotonic is not None
        else time.monotonic() + hunt_budget_s
    )

    forensic = ctx.state.forensic_report
    preferred_azimuth = forensic.estimated_camera_heading_deg if forensic is not None else None
    if preferred_azimuth is None and ctx.state.exif is not None:
        preferred_azimuth = ctx.state.exif.gps_img_direction_deg
    road_az_hint = forensic.road_azimuth_deg if forensic is not None else None
    road_curve_hint = forensic.road_curve_ahead if forensic is not None else "unknown"
    effective_az = road_az_hint if road_az_hint is not None else preferred_azimuth

    # 1. Add up to 5 OSM hotspots already found in the area (shops / intersections) as priority focal points
    extra_hotspots: list[tuple[float, float]] = []
    for ovp in ctx.state.overpass_queries:
        for pt in ovp.extracted_points[:12]:
            plat, plng = pt.get("lat"), pt.get("lng")
            if isinstance(plat, (int, float)) and isinstance(plng, (int, float)):
                if haversine_m(focus_lat, focus_lng, float(plat), float(plng)) <= focus_radius_m:
                    cand_pt = (float(plat), float(plng))
                    if all(haversine_m(cand_pt[0], cand_pt[1], h[0], h[1]) > 90.0 for h in extra_hotspots):
                        extra_hotspots.append(cand_pt)
            if len(extra_hotspots) >= 5:
                break
        if len(extra_hotspots) >= 5:
            break

    # 2. OSM-guided sampling: extract up to 6 compatible road corridors (azimuth/curve) to target real streets
    street_waypoints: list[tuple[float, float]] = []
    prefetched_osm_road_pts: list[dict[str, Any]] = []
    if (
        ctx.tool_bundle.has_tools
        and focus_radius_m >= 450.0
        and effective_az is not None
        and (hunt_deadline - time.monotonic()) >= 18.0
    ):
        try:
            osm_wp = await asyncio.wait_for(
                search_osm_road_geometry(
                    center_lat=focus_lat,
                    center_lng=focus_lng,
                    search_radius_m=min(2200.0, focus_radius_m),
                    road_azimuth_deg=effective_az,
                    curve_direction=road_curve_hint if road_curve_hint in ("straight", "left", "right") else "any",
                    user_agent=ctx.http_user_agent,
                ),
                timeout=4.0,
            )
            prefetched_osm_road_pts = list((osm_wp.get("extracted_points") or [])[:12])
            for pt in prefetched_osm_road_pts:
                plat, plng = pt.get("lat"), pt.get("lng")
                if isinstance(plat, (int, float)) and isinstance(plng, (int, float)):
                    wp = (float(plat), float(plng))
                    if all(haversine_m(wp[0], wp[1], ex[0], ex[1]) > 140.0 for ex in street_waypoints):
                        street_waypoints.append(wp)
                if len(street_waypoints) >= 6:
                    break
        except Exception:
            street_waypoints = []

    _emit_agent_started(
        ctx,
        "PyTorchLocalVision",
        {
            "agent": "PyTorchLocalVision",
            "step": f"PyTorch Cycle 3 Street Hunter ({focus_label})",
            "model": "MegaLoc VPR + XFeat/ALIKED LightGlue (local CPU)",
            "message": (
                f"OSM-guided uniform street-level sweep (±{int(min(2500.0, focus_radius_m))} m"
                f"{f', {len(street_waypoints)} OSM corridors' if street_waypoints else ''}) followed by MegaLoc VPR ranking + "
                "local XFeat/LighterGlue/ALIKED + MAGSAC geometric matching (0 API quota)."
            ),
        },
    )

    # STAGES 1 & 2: Multi-tile uniform street-level sweep + MegaLoc VPR + XFeat/ALIKED LightGlue
    outcome = await ctx.imagery_aggregator.sweep_district_photos(
        focus_lat,
        focus_lng,
        radius_m=min(2500.0, max(250.0, focus_radius_m)),
        preferred_azimuth_deg=preferred_azimuth,
        extra_hotspots=extra_hotspots,
        street_waypoints=street_waypoints,
        max_photos=max_photos,
    )
    ctx.check_cancelled()

    async def _run_stage3b_crossview_osm(
        candidate_pts: list[dict[str, Any]] | None,
    ) -> tuple[dict[str, Any] | None, list[CrossViewOsmMatch]]:
        if not ctx.tool_bundle.has_tools or time.monotonic() >= hunt_deadline - 2.5:
            return None, []
        try:
            bev_timeout = max(3.5, min(11.0, hunt_deadline - time.monotonic() - 1.5))
            calib, bev_matches = await asyncio.wait_for(
                match_ground_to_osm_bev(
                    ctx.gemini_image_bytes,
                    center_lat=focus_lat,
                    center_lng=focus_lng,
                    search_radius_m=min(1500.0, max(350.0, focus_radius_m)),
                    exif=ctx.state.exif,
                    road_azimuth_deg=effective_az,
                    road_curve_ahead=road_curve_hint,
                    candidate_points=candidate_pts or None,
                    max_results=5,
                    user_agent=ctx.http_user_agent,
                ),
                timeout=bev_timeout,
            )
            cal_dict = calib.to_dict()
            if bev_matches:
                top_bev = bev_matches[0]
                _emit_agent_started(
                    ctx,
                    "CrossViewOSMMatcher",
                    {
                        "agent": "CrossViewOSMMatcher",
                        "step": f"Ground-to-OSM BEV Cross-View ({len(bev_matches)} poses)",
                        "model": f"{top_bev.backend} + {calib.method} (local CPU)",
                        "message": (
                            f"Top BEV pose: ({top_bev.lat:.5f}, {top_bev.lng:.5f}) heading {top_bev.heading_deg:.0f}° · "
                            f"bev_score={top_bev.bev_score}/100 · road={top_bev.road_alignment:.2f} · "
                            f"bldg={top_bev.building_alignment:.2f}."
                        ),
                    },
                )
            return cal_dict, bev_matches
        except Exception as exc:
            logger.debug("Stage 3B CrossView OSM BEV skipped: %s", exc)
            return None, []

    if outcome.photos and is_local_vision_available():
        photo_by_view_id: dict[str, tuple[StreetPhoto, str, bytes]] = {}
        sem = asyncio.Semaphore(16)

        async def _download_one(
            client: httpx.AsyncClient,
            photo: StreetPhoto,
            *,
            stop_margin_s: float = 7.5,
        ) -> list[tuple[str, StreetPhoto, str, bytes]]:
            if time.monotonic() >= hunt_deadline - stop_margin_s:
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
                    views = _slice_street_photo_views(
                        raw,
                        is_panorama_360=photo.is_panorama_360,
                        compass_angle_deg=photo.compass_angle_deg,
                        preferred_azimuth_deg=preferred_azimuth,
                    )
                    return [(f"{photo.id}::{tag}", photo, tag, vbytes) for tag, vbytes in views]
                except Exception:
                    return []

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(6.5, connect=3.5),
            follow_redirects=True,
            headers={"User-Agent": ctx.http_user_agent},
        ) as http_client:
            dl_batches = await asyncio.gather(*(_download_one(http_client, p) for p in outcome.photos))

            # Balanced angle round-robin selection to respect the MegaLoc CPU budget
            # without starving peripheral streets or XFeat/LighterGlue (>= 7.5s reserve)
            vpr_budget_s = max(6.0, hunt_deadline - time.monotonic() - 7.5)
            max_views_for_vpr = max(40, min(140, int(vpr_budget_s / 0.135)))
            non_empty_batches = [b for b in dl_batches if b]
            vision_inputs: list[LocalVisionCandidateInput] = []
            angle_round = 0
            while len(vision_inputs) < max_views_for_vpr:
                progressed = False
                for batch in non_empty_batches:
                    if angle_round < len(batch):
                        vid, photo, tag, vbytes = batch[angle_round]
                        photo_by_view_id[vid] = (photo, tag, vbytes)
                        vision_inputs.append(
                            LocalVisionCandidateInput(
                                item_id=vid,
                                jpeg_bytes=vbytes,
                                angle_tag=tag,
                            )
                        )
                        progressed = True
                        if len(vision_inputs) >= max_views_for_vpr:
                            break
                if not progressed:
                    break
                angle_round += 1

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

                # Deduplicate by photo.id (keep the best view from each panorama)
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

                total_photos_found = len(outcome.photos)
                total_views_used = len(vision_inputs)

                # STAGE 2B: Sequence walk (±80 m / ±160 m) along top promising VPR/geometric hits with < 28 inliers
                if (
                    hits
                    and hits[0].inliers < 28
                    and (hunt_deadline - time.monotonic()) >= 6.0
                ):
                    walk_seeds = [
                        h
                        for h in hits[:3]
                        if (h.vpr_cosine >= 0.55 or h.inliers >= 12 or h.composite_score >= 22)
                        and h.inliers < 28
                    ][:2]
                    if walk_seeds:
                        known_ids = {p.id for p in outcome.photos} | seen_photo_ids
                        probe_coords: list[tuple[float, float]] = []
                        for seed in walk_seeds:
                            walk_heading = (
                                seed.photo.compass_angle_deg
                                if seed.photo.compass_angle_deg is not None
                                else (effective_az if effective_az is not None else 0.0)
                            )
                            km_lat = 111320.0
                            km_lng = max(
                                12000.0,
                                111320.0 * math.cos(math.radians(max(-80.0, min(80.0, seed.photo.lat)))),
                            )
                            for step_m in (80.0, 160.0):
                                for bearing in (walk_heading % 360.0, (walk_heading + 180.0) % 360.0):
                                    rad = math.radians(bearing)
                                    plat = max(-89.5, min(89.5, seed.photo.lat + (math.cos(rad) * step_m) / km_lat))
                                    plng = ((seed.photo.lng + (math.sin(rad) * step_m) / km_lng + 540.0) % 360.0) - 180.0
                                    probe_coords.append((plat, plng))

                        step_batches = await asyncio.gather(
                            *(
                                _query_sequence_step(
                                    ctx.imagery_aggregator,
                                    plat,
                                    plng,
                                    preferred_azimuth_deg=preferred_azimuth,
                                )
                                for plat, plng in probe_coords
                            )
                        )
                        walk_photos: list[StreetPhoto] = []
                        for batch in step_batches:
                            for p in batch:
                                if p.id in known_ids:
                                    continue
                                known_ids.add(p.id)
                                p.distance_m = round(haversine_m(focus_lat, focus_lng, p.lat, p.lng), 1)
                                walk_photos.append(p)
                                if len(walk_photos) >= 16:
                                    break
                            if len(walk_photos) >= 16:
                                break

                        if walk_photos and (hunt_deadline - time.monotonic()) >= 4.0:
                            walk_dl = await asyncio.gather(
                                *(_download_one(http_client, p, stop_margin_s=3.5) for p in walk_photos)
                            )
                            walk_inputs: list[LocalVisionCandidateInput] = []
                            walk_view_map: dict[str, tuple[StreetPhoto, str, bytes]] = {}
                            for batch in walk_dl:
                                for vid, photo, tag, vbytes in batch:
                                    walk_view_map[vid] = (photo, tag, vbytes)
                                    walk_inputs.append(
                                        LocalVisionCandidateInput(
                                            item_id=vid,
                                            jpeg_bytes=vbytes,
                                            angle_tag=tag,
                                        )
                                    )
                                    if len(walk_inputs) >= 36:
                                        break
                                if len(walk_inputs) >= 36:
                                    break

                            if walk_inputs:
                                total_photos_found += len(walk_photos)
                                total_views_used += len(walk_inputs)
                                walk_matches = await rank_street_candidates_local(
                                    ctx.gemini_image_bytes,
                                    walk_inputs,
                                    extra_query_images=exact_spot_extras,
                                    top_k_lightglue=min(10, len(walk_inputs)),
                                    top_k_return=6,
                                    deadline_monotonic=hunt_deadline,
                                )
                                for wm in walk_matches:
                                    entry = walk_view_map.get(wm.item_id)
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
                                            angle_tag=f"walk_{tag}",
                                            view_bytes=vbytes,
                                            vpr_cosine=wm.vpr_cosine,
                                            raw_matches=wm.raw_matches,
                                            inliers=wm.inliers,
                                            inlier_ratio=wm.inlier_ratio,
                                            spatial_spread=wm.spatial_spread,
                                            composite_score=wm.composite_score,
                                            vpr_backend=wm.vpr_backend,
                                            matcher_backend=wm.matcher_backend,
                                        )
                                    )
                                hits.sort(
                                    key=lambda h: (h.composite_score, h.inliers, h.vpr_cosine),
                                    reverse=True,
                                )
                                hits = hits[:6]

                # STAGE 3B trigger on weak street hits (best composite_score < 45): supplement with Ground-to-OSM BEV
                crossview_hits: list[CrossViewOsmMatch] = []
                cam_calib: dict[str, Any] | None = None
                if hits and hits[0].composite_score < 45:
                    cam_calib, crossview_hits = await _run_stage3b_crossview_osm(prefetched_osm_road_pts)

                elapsed_ms = int((time.monotonic() - t0) * 1000)
                if hits:
                    top = hits[0]
                    _emit_agent_started(
                        ctx,
                        "PyTorchLocalVision",
                        {
                            "agent": "PyTorchLocalVision",
                            "step": f"PyTorch Cycle 3 · {total_views_used} views analyzed ({elapsed_ms / 1000.0:.1f}s)",
                            "model": f"{top.vpr_backend} + {top.matcher_backend}",
                            "message": (
                                f"Top #1: {top.photo.provider} ({top.photo.lat:.5f}, {top.photo.lng:.5f}) · "
                                f"score {top.composite_score}/100 · {top.inliers} MAGSAC inliers · VPR {top.vpr_cosine:.2f}"
                            ),
                        },
                    )
                    providers_list = list(outcome.providers_queried)
                    if crossview_hits:
                        providers_list.append("crossview_osm_bev")
                    return Cycle3LocalHuntResult(
                        mode="street_vpr_lightglue",
                        total_photos_discovered=total_photos_found,
                        total_views_scanned=total_views_used,
                        providers_queried=providers_list,
                        search_radius_m=outcome.radius_used_m,
                        elapsed_ms=elapsed_ms,
                        vpr_backend=top.vpr_backend,
                        matcher_backend=top.matcher_backend,
                        street_hits=hits,
                        crossview_osm_hits=crossview_hits,
                        camera_calibration=cam_calib,
                    )

    # STAGE 3 & 3B (0 street-level photos): OSM road segments + Ground-to-OSM BEV + OpenCV Esri Orthophoto Axis/Palette
    if ctx.tool_bundle.has_tools and time.monotonic() < hunt_deadline - 3.5:
        road_pts: list[dict[str, Any]] = list(prefetched_osm_road_pts[:8])
        if not road_pts:
            osm_res = await search_osm_road_geometry(
                center_lat=focus_lat,
                center_lng=focus_lng,
                search_radius_m=min(2500.0, max(400.0, focus_radius_m)),
                road_azimuth_deg=effective_az,
                curve_direction=road_curve_hint if road_curve_hint in ("straight", "left", "right") else "any",
                user_agent=ctx.http_user_agent,
            )
            road_pts = (osm_res.get("extracted_points") or [])[:8]

        # Run Stage 3B Ground-to-OSM BEV matcher on the focus zone (reusing fetched OSM road points)
        cam_calib, crossview_hits = await _run_stage3b_crossview_osm(road_pts)

        aerial_hits: list[LocalAerialMatch] = []
        aerial_views_scanned = 0
        if road_pts and is_local_vision_available() and time.monotonic() < hunt_deadline - 2.5:
            sem_a = asyncio.Semaphore(4)

            async def _fetch_aerial(
                client: httpx.AsyncClient,
                idx: int,
                pt: dict[str, Any],
            ) -> LocalAerialCandidateInput | None:
                if time.monotonic() >= hunt_deadline - 2.0:
                    return None
                async with sem_a:
                    # `draw_overlay=False`: raw orthophoto without white reticle so Sobel gradients are not polluted
                    ortho, _z = await fetch_centered_aerial_orthophoto(
                        float(pt["lat"]),
                        float(pt["lng"]),
                        uncertainty_radius_m=150.0,
                        http_client=client,
                        road_azimuth_deg=effective_az,
                        draw_overlay=False,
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
            aerial_views_scanned = len(aerial_inputs)
            if aerial_inputs:
                aerial_hits = await rank_aerial_orthophotos_local(
                    ctx.gemini_image_bytes,
                    aerial_inputs,
                    expected_road_azimuth_deg=effective_az,
                )

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        if aerial_hits:
            _emit_agent_started(
                ctx,
                "PyTorchLocalVision",
                {
                    "agent": "PyTorchLocalVision",
                    "step": f"Ground ↔ Satellite Cross-View ({len(aerial_hits)} OSM segments)",
                    "model": "OpenCV Orthophoto Axis + Palette (local CPU)",
                    "message": (
                        f"0 street-level photos in the area — local orthophoto axis/palette ranking: "
                        f"Top #1 ({aerial_hits[0].lat:.5f}, {aerial_hits[0].lng:.5f}) · score {aerial_hits[0].composite_score}/85."
                    ),
                },
            )

        if crossview_hits and (not aerial_hits or crossview_hits[0].bev_score >= aerial_hits[0].composite_score):
            providers_used = [*outcome.providers_queried, "crossview_osm_bev"]
            if aerial_hits:
                providers_used.append("esri_aerial_local")
            return Cycle3LocalHuntResult(
                mode="ground_osm_bev",
                total_photos_discovered=0,
                total_views_scanned=max(len(crossview_hits), aerial_views_scanned),
                providers_queried=providers_used,
                search_radius_m=outcome.radius_used_m,
                elapsed_ms=elapsed_ms,
                aerial_hits=aerial_hits[:4],
                crossview_osm_hits=crossview_hits,
                camera_calibration=cam_calib,
            )

        if aerial_hits:
            providers_used = [*outcome.providers_queried, "esri_aerial_local"]
            if crossview_hits:
                providers_used.append("crossview_osm_bev")
            return Cycle3LocalHuntResult(
                mode="aerial_crossview",
                total_photos_discovered=0,
                total_views_scanned=aerial_views_scanned,
                providers_queried=providers_used,
                search_radius_m=outcome.radius_used_m,
                elapsed_ms=elapsed_ms,
                aerial_hits=aerial_hits[:4],
                crossview_osm_hits=crossview_hits,
                camera_calibration=cam_calib,
            )

    return Cycle3LocalHuntResult(
        mode="empty",
        total_photos_discovered=len(outcome.photos),
        total_views_scanned=0,
        providers_queried=outcome.providers_queried,
        search_radius_m=outcome.radius_used_m,
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )


async def run_cycle3_hotspot_street_hunt(
    *,
    ctx: AgentContext,
    hotspots: list[tuple[float, float]],
    focus_lat: float,
    focus_lng: float,
    focus_radius_m: float,
    focus_label: str,
) -> Cycle3LocalHuntResult | None:
    """
    Post-tool Structural Hotspot Street Hunter (Periphery-Aware, 0 Gemini quota):
    Visually screens up to 22 spatially scattered structural OSM / QLever / Road-Geometry
    hotspots across the ENTIRE Cycle 2 focus zone (whether downtown OR 3–25 km in the periphery)
    using Panoramax / Mapillary / KartaView + local PyTorch MegaLoc VPR + XFeat/ALIKED LightGlue +
    MAGSAC, followed by a ±80 m / ±160 m sequence walk along the winning road heading so a spot
    discovered via an ahead-of-camera feature (e.g. speed bump, crossing, intersection) locks onto
    the exact camera-position street photo.
    """
    if not hotspots or not is_local_vision_available():
        return None
    if ctx.is_time_budget_low(reserve_s=15.0):
        return None
    if not ctx.imagery_aggregator.active_providers:
        return None

    t0 = time.monotonic()
    rem = ctx.remaining_seconds()
    hunt_budget_s = 42.0 if (rem is None or rem >= 95.0) else (28.0 if rem >= 55.0 else 18.0)
    hunt_deadline = (
        min(time.monotonic() + hunt_budget_s, ctx.deadline_monotonic - 12.0)
        if ctx.deadline_monotonic is not None
        else time.monotonic() + hunt_budget_s
    )

    forensic = ctx.state.forensic_report
    preferred_azimuth = forensic.estimated_camera_heading_deg if forensic is not None else None
    if preferred_azimuth is None and ctx.state.exif is not None:
        preferred_azimuth = ctx.state.exif.gps_img_direction_deg
    road_az_hint = forensic.road_azimuth_deg if forensic is not None else None
    effective_az = road_az_hint if road_az_hint is not None else preferred_azimuth

    target_hotspots = hotspots[:22]
    _emit_agent_started(
        ctx,
        "PyTorchLocalVision",
        {
            "agent": "PyTorchLocalVision",
            "step": f"PyTorch Hotspot Street Hunter ({len(target_hotspots)} OSM spots across {focus_label})",
            "model": "MegaLoc VPR + XFeat/ALIKED LightGlue (local CPU)",
            "message": (
                f"Screening {len(target_hotspots)} structural OSM hotspots across the full "
                f"±{int(round(focus_radius_m))} m focus zone (center + periphery) via street-level imagery "
                "+ local MegaLoc VPR + XFeat/ALIKED LightGlue + MAGSAC (0 API quota)."
            ),
        },
    )

    search_hotspots_fn = getattr(ctx.imagery_aggregator, "search_street_hotspots", None)
    if callable(search_hotspots_fn):
        outcome = await search_hotspots_fn(
            target_hotspots,
            reference_lat=focus_lat,
            reference_lng=focus_lng,
            preferred_azimuth_deg=preferred_azimuth,
            primary_radius_m=60,
            fallback_radius_m=120,
            max_per_hotspot=2,
            max_total_photos=42,
        )
    else:
        # Fallback for mocked aggregators in unit tests
        outcome = await ctx.imagery_aggregator.sweep_district_photos(
            focus_lat,
            focus_lng,
            radius_m=min(2500.0, max(250.0, focus_radius_m)),
            preferred_azimuth_deg=preferred_azimuth,
            extra_hotspots=target_hotspots[:8],
            max_photos=42,
        )
    ctx.check_cancelled()

    if not outcome.photos:
        return Cycle3LocalHuntResult(
            mode="empty",
            total_photos_discovered=0,
            total_views_scanned=0,
            providers_queried=outcome.providers_queried,
            search_radius_m=int(round(focus_radius_m)),
            elapsed_ms=int((time.monotonic() - t0) * 1000),
        )

    photo_by_view_id: dict[str, tuple[StreetPhoto, str, bytes]] = {}
    sem = asyncio.Semaphore(16)

    async def _download_one(
        client: httpx.AsyncClient,
        photo: StreetPhoto,
        *,
        stop_margin_s: float = 8.0,
    ) -> list[tuple[str, StreetPhoto, str, bytes]]:
        if time.monotonic() >= hunt_deadline - stop_margin_s:
            return []
        async with sem:
            try:
                resp = await client.get(photo.image_url)
                if resp.status_code != 200 or len(resp.content) < 512:
                    return []
                ctype = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
                if not ctype.startswith("image/"):
                    return []
                views = _slice_street_photo_views(
                    resp.content,
                    is_panorama_360=photo.is_panorama_360,
                    compass_angle_deg=photo.compass_angle_deg,
                    preferred_azimuth_deg=preferred_azimuth,
                )
                return [(f"{photo.id}::{tag}", photo, tag, vbytes) for tag, vbytes in views]
            except Exception:
                return []

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(6.5, connect=3.5),
        follow_redirects=True,
        headers={"User-Agent": ctx.http_user_agent},
    ) as http_client:
        dl_batches = await asyncio.gather(*(_download_one(http_client, p) for p in outcome.photos))

        vpr_budget_s = max(8.0, hunt_deadline - time.monotonic() - 8.5)
        max_views_for_vpr = max(48, min(180, int(vpr_budget_s / 0.135)))
        non_empty_batches = [b for b in dl_batches if b]
        vision_inputs: list[LocalVisionCandidateInput] = []
        angle_round = 0
        while len(vision_inputs) < max_views_for_vpr:
            progressed = False
            for batch in non_empty_batches:
                if angle_round < len(batch):
                    vid, photo, tag, vbytes = batch[angle_round]
                    photo_by_view_id[vid] = (photo, tag, vbytes)
                    vision_inputs.append(
                        LocalVisionCandidateInput(
                            item_id=vid,
                            jpeg_bytes=vbytes,
                            angle_tag=tag,
                        )
                    )
                    progressed = True
                    if len(vision_inputs) >= max_views_for_vpr:
                        break
            if not progressed:
                break
            angle_round += 1

        ctx.check_cancelled()
        if not vision_inputs:
            return Cycle3LocalHuntResult(
                mode="empty",
                total_photos_discovered=len(outcome.photos),
                total_views_scanned=0,
                providers_queried=outcome.providers_queried,
                search_radius_m=int(round(focus_radius_m)),
                elapsed_ms=int((time.monotonic() - t0) * 1000),
            )

        exact_spot_extras = [
            ex.gemini_bytes
            for ex in ctx.additional_images
            if ex.item.proximity == "exact_spot"
        ]
        matches = await rank_street_candidates_local(
            ctx.gemini_image_bytes,
            vision_inputs,
            extra_query_images=exact_spot_extras,
            top_k_lightglue=20,
            top_k_return=6,
            deadline_monotonic=hunt_deadline,
        )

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
                try:
                    photo.proxy_url = ctx.session_store.register_photo(
                        ctx.state.investigation_id,
                        photo.id,
                        vbytes,
                        media_type="image/jpeg",
                    )
                except Exception:
                    pass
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

        total_photos_found = len(outcome.photos)
        total_views_used = len(vision_inputs)

        # STAGE 2B: Sequence walk (±80 m / ±160 m along road heading) on top promising hotspot hits
        # so an ahead-of-camera OSM feature (speed bump, crossing, junction) walks back onto the exact camera spot!
        if hits and hits[0].inliers < 28 and (hunt_deadline - time.monotonic()) >= 6.0:
            walk_seeds = [
                h
                for h in hits[:3]
                if (h.vpr_cosine >= 0.55 or h.inliers >= 12 or h.composite_score >= 22)
                and h.inliers < 28
            ][:2]
            if walk_seeds:
                known_ids = {p.id for p in outcome.photos} | seen_photo_ids
                probe_coords: list[tuple[float, float]] = []
                for seed in walk_seeds:
                    walk_heading = (
                        seed.photo.compass_angle_deg
                        if seed.photo.compass_angle_deg is not None
                        else (effective_az if effective_az is not None else 0.0)
                    )
                    km_lat = 111320.0
                    km_lng = max(
                        12000.0,
                        111320.0 * math.cos(math.radians(max(-80.0, min(80.0, seed.photo.lat)))),
                    )
                    for step_m in (80.0, 140.0):
                        for bearing in (walk_heading % 360.0, (walk_heading + 180.0) % 360.0):
                            rad = math.radians(bearing)
                            plat = max(-89.5, min(89.5, seed.photo.lat + (math.cos(rad) * step_m) / km_lat))
                            plng = ((seed.photo.lng + (math.sin(rad) * step_m) / km_lng + 540.0) % 360.0) - 180.0
                            probe_coords.append((plat, plng))

                step_batches = await asyncio.gather(
                    *(
                        _query_sequence_step(
                            ctx.imagery_aggregator,
                            plat,
                            plng,
                            preferred_azimuth_deg=preferred_azimuth,
                        )
                        for plat, plng in probe_coords
                    )
                )
                walk_photos: list[StreetPhoto] = []
                for batch in step_batches:
                    for p in batch:
                        if p.id in known_ids:
                            continue
                        known_ids.add(p.id)
                        p.distance_m = round(haversine_m(focus_lat, focus_lng, p.lat, p.lng), 1)
                        walk_photos.append(p)
                        if len(walk_photos) >= 16:
                            break
                    if len(walk_photos) >= 16:
                        break

                if walk_photos and (hunt_deadline - time.monotonic()) >= 4.0:
                    walk_dl = await asyncio.gather(
                        *(_download_one(http_client, p, stop_margin_s=3.0) for p in walk_photos)
                    )
                    walk_inputs: list[LocalVisionCandidateInput] = []
                    walk_view_map: dict[str, tuple[StreetPhoto, str, bytes]] = {}
                    for batch in walk_dl:
                        for vid, photo, tag, vbytes in batch:
                            walk_view_map[vid] = (photo, tag, vbytes)
                            walk_inputs.append(
                                LocalVisionCandidateInput(
                                    item_id=vid,
                                    jpeg_bytes=vbytes,
                                    angle_tag=tag,
                                )
                            )
                            if len(walk_inputs) >= 42:
                                break
                        if len(walk_inputs) >= 42:
                            break

                    if walk_inputs:
                        total_photos_found += len(walk_photos)
                        total_views_used += len(walk_inputs)
                        walk_matches = await rank_street_candidates_local(
                            ctx.gemini_image_bytes,
                            walk_inputs,
                            extra_query_images=exact_spot_extras,
                            top_k_lightglue=min(12, len(walk_inputs)),
                            top_k_return=6,
                            deadline_monotonic=hunt_deadline,
                        )
                        for wm in walk_matches:
                            entry = walk_view_map.get(wm.item_id)
                            if entry is None:
                                continue
                            photo, tag, vbytes = entry
                            if photo.id in seen_photo_ids:
                                continue
                            seen_photo_ids.add(photo.id)
                            if ctx.session_store is not None:
                                try:
                                    photo.proxy_url = ctx.session_store.register_photo(
                                        ctx.state.investigation_id,
                                        photo.id,
                                        vbytes,
                                        media_type="image/jpeg",
                                    )
                                except Exception:
                                    pass
                            hits.append(
                                Cycle3LocalStreetHit(
                                    photo=photo,
                                    angle_tag=f"walk_{tag}",
                                    view_bytes=vbytes,
                                    vpr_cosine=wm.vpr_cosine,
                                    raw_matches=wm.raw_matches,
                                    inliers=wm.inliers,
                                    inlier_ratio=wm.inlier_ratio,
                                    spatial_spread=wm.spatial_spread,
                                    composite_score=wm.composite_score,
                                    vpr_backend=wm.vpr_backend,
                                    matcher_backend=wm.matcher_backend,
                                )
                            )
                        hits.sort(
                            key=lambda h: (h.composite_score, h.inliers, h.vpr_cosine),
                            reverse=True,
                        )
                        hits = hits[:6]

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        if hits:
            top = hits[0]
            _emit_agent_started(
                ctx,
                "PyTorchLocalVision",
                {
                    "agent": "PyTorchLocalVision",
                    "step": f"PyTorch Hotspot Hunt · {total_views_used} views across {len(target_hotspots)} OSM spots ({elapsed_ms / 1000.0:.1f}s)",
                    "model": f"{top.vpr_backend} + {top.matcher_backend}",
                    "message": (
                        f"Top #1 hotspot: {top.photo.provider} ({top.photo.lat:.5f}, {top.photo.lng:.5f}) · "
                        f"score {top.composite_score}/100 · {top.inliers} MAGSAC inliers · VPR {top.vpr_cosine:.2f}"
                    ),
                },
            )
            return Cycle3LocalHuntResult(
                mode="street_vpr_lightglue",
                total_photos_discovered=total_photos_found,
                total_views_scanned=total_views_used,
                providers_queried=list(outcome.providers_queried),
                search_radius_m=int(round(focus_radius_m)),
                elapsed_ms=elapsed_ms,
                vpr_backend=top.vpr_backend,
                matcher_backend=top.matcher_backend,
                street_hits=hits,
            )

    return Cycle3LocalHuntResult(
        mode="empty",
        total_photos_discovered=len(outcome.photos),
        total_views_scanned=0,
        providers_queried=outcome.providers_queried,
        search_radius_m=int(round(focus_radius_m)),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )
