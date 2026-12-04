"""Track 1: Pixel-centered Esri Zoom 17/18/19 satellite orthophoto stitching & Gemini aerial verification."""

from __future__ import annotations

import asyncio
import io
import logging
import math
from typing import TYPE_CHECKING, Any

import httpx
from google.genai import types
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from backend.schemas.investigation import GeoCandidate, StreetPhoto

if TYPE_CHECKING:
    from backend.agents.base import AgentContext

logger = logging.getLogger(__name__)

ESRI_WORLD_IMAGERY_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)

AERIAL_VERIFIER_SYSTEM_INSTRUCTION = (
    "You are a strict GEOINT ground-to-satellite top-down orthophoto verification specialist.\n"
    "Your ONLY task is to objectively test geometric and physical consistency between IMAGE #0 (ground photo) "
    "and IMAGE #1 (North-up HD satellite orthophoto centered on the candidate coordinates).\n"
    "Strict anti-hallucination rules:\n"
    "1. NEVER invent matching intersections, road curves, roof colors, buildings, or landmarks not clearly visible "
    "in the orthophoto.\n"
    "2. Verify road orientation (North is strictly at the top), road curvature direction (straight/left/right), "
    "lane/width geometry, intersection/roundabout presence, building footprints/setbacks, roof materials/colors, "
    "and surrounding vegetation/urban density.\n"
    "3. Any clear structural contradiction (wrong road orientation > 30°, opposite curve direction, missing junction/"
    "bridge/railway, incompatible building density or roof palette) MUST be listed in `mismatches` and penalized "
    "to a score <= 35.\n"
    "4. Top-down orthophotos alone CANNOT prove a street-level pixel lock: keep `aerial_match_score` strictly in [0, 85] "
    "(0-30 = incompatible, 31-49 = weak/contradictory, 50-68 = plausible but generic, 70-85 = strong multi-feature "
    "geometric match)."
)


class _RawAerialVerificationOutput(BaseModel):
    plausible_aerial_match: bool = False
    aerial_match_score: int = Field(default=0, ge=0, le=85)
    matches: list[str] = Field(default_factory=list)
    mismatches: list[str] = Field(default_factory=list)
    aerial_notes: str = ""


def latlng_to_world_pixels(lat: float, lng: float, zoom: int) -> tuple[float, float]:
    """Convert (lat, lng) to continuous Web Mercator pixel coordinates at the given `zoom` level."""
    clamped_lat = max(-85.0511, min(85.0511, float(lat)))
    norm_lng = ((float(lng) + 180.0) % 360.0) / 360.0
    lat_rad = math.radians(clamped_lat)
    norm_y = (1.0 - math.log(math.tan(lat_rad) + (1.0 / math.cos(lat_rad))) / math.pi) / 2.0
    scale = 256.0 * (2**zoom)
    return norm_lng * scale, norm_y * scale


def stitch_centered_orthophoto(
    tiles_by_xy: dict[tuple[int, int], bytes],
    *,
    lat: float,
    lng: float,
    zoom: int,
    crop_size: int = 560,
    road_azimuth_deg: float | None = None,
    draw_overlay: bool = True,
) -> bytes | None:
    """
    Stitch a mosaic of 256x256 tiles and crop a `crop_size x crop_size` square
    whose exact center (crop_size/2, crop_size/2) aligns to (lat, lng) at sub-pixel accuracy.
    """
    if not tiles_by_xy:
        return None

    wx, wy = latlng_to_world_pixels(lat, lng, zoom)
    half = crop_size // 2
    tx_min = int(math.floor((wx - half) / 256.0))
    tx_max = int(math.floor((wx + half) / 256.0))
    ty_min = int(math.floor((wy - half) / 256.0))
    ty_max = int(math.floor((wy + half) / 256.0))

    grid_w = (tx_max - tx_min + 1) * 256
    grid_h = (ty_max - ty_min + 1) * 256
    canvas = Image.new("RGB", (grid_w, grid_h), color=(14, 16, 20))

    pasted_any = False
    for (tx, ty), raw in tiles_by_xy.items():
        if not (tx_min <= tx <= tx_max and ty_min <= ty <= ty_max):
            continue
        try:
            with Image.open(io.BytesIO(raw)) as tile_img:
                canvas.paste(tile_img.convert("RGB"), ((tx - tx_min) * 256, (ty - ty_min) * 256))
                pasted_any = True
        except Exception:
            continue

    if not pasted_any:
        return None

    cx = wx - tx_min * 256.0
    cy = wy - ty_min * 256.0
    left = int(round(cx - half))
    top = int(round(cy - half))
    cropped = canvas.crop((left, top, left + crop_size, top + crop_size))

    if draw_overlay:
        # Add a non-occluding peripheral reticle (only for UI / Gemini display, never for Sobel CV)
        draw = ImageDraw.Draw(cropped)
        mid = half
        draw.ellipse((mid - 26, mid - 26, mid + 26, mid + 26), outline=(255, 255, 255), width=2)
        draw.line((mid - 36, mid, mid - 28, mid), fill=(255, 255, 255), width=2)
        draw.line((mid + 28, mid, mid + 36, mid), fill=(255, 255, 255), width=2)
        draw.line((mid, mid - 36, mid, mid - 28), fill=(255, 255, 255), width=2)
        draw.line((mid, mid + 28, mid, mid + 36), fill=(255, 255, 255), width=2)

        if road_azimuth_deg is not None:
            rad = math.radians(road_azimuth_deg)
            dx = int(round(math.sin(rad) * 48))
            dy = int(round(-math.cos(rad) * 48))
            draw.line((mid + dx // 2, mid + dy // 2, mid + dx, mid + dy), fill=(220, 240, 255), width=2)

        # North indicator in top-right corner
        draw.rectangle((crop_size - 48, 8, crop_size - 8, 34), fill=(0, 0, 0), outline=(200, 200, 210))
        draw.text((crop_size - 38, 14), "N ^", fill=(245, 245, 250))

    out = io.BytesIO()
    cropped.save(out, format="JPEG", quality=88)
    return out.getvalue()


async def fetch_centered_aerial_orthophoto(
    lat: float,
    lng: float,
    *,
    uncertainty_radius_m: float,
    http_client: httpx.AsyncClient,
    road_azimuth_deg: float | None = None,
    draw_overlay: bool = True,
) -> tuple[bytes | None, int]:
    """Download the required Esri World Imagery tiles in parallel and return (jpeg_bytes, zoom)."""
    if uncertainty_radius_m <= 90.0:
        zoom = 19
    elif uncertainty_radius_m <= 250.0:
        zoom = 18
    else:
        zoom = 17
    wx, wy = latlng_to_world_pixels(lat, lng, zoom)
    half = 280
    tx_min = int(math.floor((wx - half) / 256.0))
    tx_max = int(math.floor((wx + half) / 256.0))
    ty_min = int(math.floor((wy - half) / 256.0))
    ty_max = int(math.floor((wy + half) / 256.0))
    n_tiles = 2**zoom

    coords = [
        (tx, ty)
        for tx in range(tx_min, tx_max + 1)
        for ty in range(max(0, ty_min), min(n_tiles - 1, ty_max) + 1)
    ]

    async def _fetch_one(tx: int, ty: int) -> tuple[tuple[int, int], bytes | None]:
        wrapped_x = tx % n_tiles
        url = ESRI_WORLD_IMAGERY_TILE_URL.format(z=zoom, y=ty, x=wrapped_x)
        try:
            resp = await http_client.get(url)
            if resp.status_code == 200 and len(resp.content) > 400:
                return (tx, ty), resp.content
        except Exception:
            pass
        return (tx, ty), None

    fetched = await asyncio.gather(*(_fetch_one(tx, ty) for tx, ty in coords))
    tiles_map = {xy: data for xy, data in fetched if data is not None}
    stitched = stitch_centered_orthophoto(
        tiles_map,
        lat=lat,
        lng=lng,
        zoom=zoom,
        crop_size=560,
        road_azimuth_deg=road_azimuth_deg,
        draw_overlay=draw_overlay,
    )
    return stitched, zoom


async def verify_candidate_with_aerial_orthophoto(
    *,
    ctx: AgentContext,
    candidate: GeoCandidate,
    http_client: httpx.AsyncClient,
) -> tuple[StreetPhoto | None, int, list[str], list[str], str, str]:
    """
    When free street-level imagery is unavailable (rural areas / villages outside Panoramax coverage),
    compare the ground photo against an HD satellite orthophoto centered exactly on (candidate.lat, candidate.lng).
    Returns (aerial_photo, score_0_85, matches, mismatches, notes, model_used).
    """
    fr = ctx.state.forensic_report
    road_az = fr.road_azimuth_deg if fr else None
    road_curve = fr.road_curve_ahead if fr else "unknown"
    camera_heading = fr.estimated_camera_heading_deg if fr else None
    env_type = fr.environment_type if fr else "unknown"
    urban_scale = fr.urban_scale if fr else "unknown"

    ortho_bytes, zoom = await fetch_centered_aerial_orthophoto(
        candidate.lat,
        candidate.lng,
        uncertainty_radius_m=candidate.uncertainty_radius_m,
        http_client=http_client,
        road_azimuth_deg=road_az if road_az is not None else camera_heading,
    )
    if not ortho_bytes:
        return None, 0, [], [], "", ctx.state.active_reasoning_model

    photo_id = f"aerial_{candidate.id}"
    proxy_url = None
    if ctx.session_store is not None:
        proxy_url = ctx.session_store.register_photo(
            ctx.state.investigation_id,
            photo_id,
            ortho_bytes,
            media_type="image/jpeg",
        )

    aerial_photo = StreetPhoto(
        id=photo_id,
        provider="esri_aerial",
        image_url=ESRI_WORLD_IMAGERY_TILE_URL.format(z=zoom, y=0, x=0),
        proxy_url=proxy_url,
        viewer_url=f"https://www.google.com/maps/@{candidate.lat:.6f},{candidate.lng:.6f},{zoom}z/data=!3m1!1e3",
        lat=candidate.lat,
        lng=candidate.lng,
        distance_m=0.0,
        compass_angle_deg=road_az if road_az is not None else camera_heading,
        is_panorama_360=False,
        attribution=f"Esri World Imagery Orthophoto (Zoom {zoom})",
    )

    az_hint = (
        f"Estimated ground road orientation: ~{road_az:.0f}° (0°=North at the top of the orthophoto, 90°=East to the right)."
        if road_az is not None
        else (
            f"Estimated camera heading: ~{camera_heading:.0f}° (0°=North at the top of the orthophoto)."
            if camera_heading is not None
            else "North is strictly at the top of the orthophoto (N ^)."
        )
    )
    curve_hint = (
        f"Expected road curvature ahead: {road_curve}."
        if road_curve != "unknown"
        else "Road curvature ahead: unknown."
    )

    forensic_lines: list[str] = []
    if fr is not None:
        if fr.summary:
            forensic_lines.append(f"- Forensic summary: {fr.summary[:240]}")
        arch_clues = [
            c
            for c in fr.clues
            if c.category
            in ("architecture", "building_fixture", "road_marking", "topography", "vegetation", "landmark", "transit")
        ][:6]
        for c in arch_clues:
            forensic_lines.append(f"- [{c.category}] {c.label}: {c.description[:120]}")
    forensic_block = (
        "\nFORENSIC ROAD-CURVE & ARCHITECTURE CONTEXT:\n" + "\n".join(forensic_lines) + "\n"
        if forensic_lines
        else ""
    )

    prompt = (
        "GROUND ↔ HD SATELLITE ORTHOPHOTO CROSS-VERIFICATION:\n"
        "IMAGE #0 = Target photo taken at ground level.\n"
        f"IMAGE #1 = Satellite orthophoto (Zoom {zoom}) centered exactly on candidate '{candidate.name}' "
        f"({candidate.lat:.5f}, {candidate.lng:.5f}, uncertainty ±{candidate.uncertainty_radius_m:.0f} m, "
        f"expected environment: {env_type}, urban scale: {urban_scale}). {az_hint} {curve_hint}\n"
        f"{forensic_block}\n"
        "Objectively verify geometric compatibility from above:\n"
        "1. Road/street orientation and curvature at the center of the white circle.\n"
        "2. Roof colors, materials, and building footprint shapes/setbacks (terracotta tiles, slate, flat roofs, metal sheeting).\n"
        "3. Presence/absence of intersections, roundabouts, bridges, railways, coastline, or adjacent structures.\n"
        "4. Vegetation / agricultural / urban block density around the roadway.\n"
        "Score between 0 and 85 max (0-30 = incompatible / wrong location, 50-68 = compatible but generic, "
        "70-85 = strong geometric match across road + roofs + surroundings)."
    )

    contents: list[Any] = [
        types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg"),
        types.Part.from_bytes(data=ortho_bytes, mime_type="image/jpeg"),
        prompt,
    ]
    parsed, model_used = await ctx.gateway.generate_structured(
        contents=contents,
        response_schema=_RawAerialVerificationOutput,
        config=ctx.state.config,
        role="reasoning",
        system_instruction=AERIAL_VERIFIER_SYSTEM_INSTRUCTION,
        thinking_level=ctx.effective_thinking(ctx.state.config.thinking_level, minimum="low"),
        api_keys=ctx.api_keys,
        paid_api_key=ctx.paid_api_key,
        openrouter_api_keys=ctx.openrouter_api_keys,
        timeout_override_s=ctx.call_timeout_seconds(floor_s=15.0, ceiling_s=45.0),
        deadline_monotonic=ctx.sub_deadline(45.0, reserve_s=4.0, libre_max_s=60.0),
        on_model_switch=ctx.make_model_switch_callback("AerialVerifier"),
    )
    score = max(0, min(85, int(parsed.aerial_match_score)))
    matches = [m.strip() for m in parsed.matches if m.strip()]
    mismatches = [m.strip() for m in parsed.mismatches if m.strip()]
    notes = f"[Orthophoto Verification Zoom {zoom}] {parsed.aerial_notes.strip()}".strip()
    return aerial_photo, score, matches, mismatches, notes, model_used
