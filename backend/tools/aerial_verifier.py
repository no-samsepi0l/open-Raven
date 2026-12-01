"""Piste 1 : Assemblage d'orthophotos satellites Esri Zoom 18/19 centrées au pixel près & vérification aérienne Gemini."""

from __future__ import annotations

import asyncio
import io
import logging
import math
from typing import Any

import httpx
from google.genai import types
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext
from backend.schemas.investigation import GeoCandidate, StreetPhoto

logger = logging.getLogger(__name__)

ESRI_WORLD_IMAGERY_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)


class _RawAerialVerificationOutput(BaseModel):
    plausible_aerial_match: bool = False
    aerial_match_score: int = Field(default=0, ge=0, le=85)
    matches: list[str] = Field(default_factory=list)
    mismatches: list[str] = Field(default_factory=list)
    aerial_notes: str = ""


def latlng_to_world_pixels(lat: float, lng: float, zoom: int) -> tuple[float, float]:
    """Convertit (lat, lng) en coordonnées pixels Web Mercator continues au niveau `zoom`."""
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
) -> bytes | None:
    """
    Assemble une mosaïque de tuiles 256x256 et découpe un carré `crop_size x crop_size`
    dont le centre exact (crop_size/2, crop_size/2) correspond au sous-pixel près à (lat, lng).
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

    # Ajoute un réticule périphérique non-occultant (le centre reste 100 % dégagé) + repère Nord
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

    # Indicateur Nord en haut à droite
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
) -> tuple[bytes | None, int]:
    """Télécharge en parallèle les tuiles Esri World Imagery nécessaires et retourne (jpeg_bytes, zoom)."""
    zoom = 19 if uncertainty_radius_m <= 90.0 else 18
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
    )
    return stitched, zoom


async def verify_candidate_with_aerial_orthophoto(
    *,
    ctx: AgentContext,
    candidate: GeoCandidate,
    http_client: httpx.AsyncClient,
) -> tuple[StreetPhoto | None, int, list[str], list[str], str, str]:
    """
    Lorsque l'imagerie street-level libre est absente (zones rurales / villages hors Panoramax),
    compare la photo au sol avec l'orthophoto satellite HD centrée exactement sur (candidate.lat, candidate.lng).
    Retourne (aerial_photo, score_0_85, matches, mismatches, notes, model_used).
    """
    road_az = ctx.state.forensic_report.road_azimuth_deg if ctx.state.forensic_report else None
    env_type = ctx.state.forensic_report.environment_type if ctx.state.forensic_report else "unknown"

    ortho_bytes, zoom = await fetch_centered_aerial_orthophoto(
        candidate.lat,
        candidate.lng,
        uncertainty_radius_m=candidate.uncertainty_radius_m,
        http_client=http_client,
        road_azimuth_deg=road_az,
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
        viewer_url=f"https://www.google.com/maps/@{candidate.lat:.6f},{candidate.lng:.6f},19z/data=!3m1!1e3",
        lat=candidate.lat,
        lng=candidate.lng,
        distance_m=0.0,
        compass_angle_deg=road_az,
        is_panorama_360=False,
        attribution=f"Esri World Imagery Orthophoto (Zoom {zoom})",
    )

    az_hint = (
        f"Orientation estimée de la route au sol : ~{road_az:.0f}° (0°=Nord en haut de l'orthophoto, 90°=Est à droite)."
        if road_az is not None
        else "Le Nord est strictement en haut de l'orthophoto (N ^)."
    )
    prompt = (
        "VÉRIFICATION CROISÉE SOL ↔ SATELLITE ORTHOPHOTO HD :\n"
        "IMAGE #0 = Photo cible prise au niveau du sol.\n"
        f"IMAGE #1 = Orthophoto satellite centrée exactement sur le candidat '{candidate.name}' "
        f"({candidate.lat:.5f}, {candidate.lng:.5f}, milieu attendu: {env_type}). {az_hint}\n\n"
        "Vérifie objectivement la compatibilité géométrique vue du ciel :\n"
        "1. Orientation et courbure de la route/rue au centre du cercle blanc.\n"
        "2. Couleur et forme des toitures (tuiles terre cuite orangées, ardoise sombre, toit-terrasse plat, tôle).\n"
        "3. Présence/absence de carrefour, rond-point, pont, voie ferrée, littoral ou bâtiments adjacents.\n"
        "4. Densité végétale / agricole autour de la chaussée.\n"
        "Score entre 0 et 85 max (0-30 = incompatible / mauvais endroit, 50-68 = compatible mais générique, "
        "70-85 = forte concordance géométrique route + toitures + environnement)."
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
        role="fast",
        thinking_level="low",
        api_keys=ctx.api_keys,
        paid_api_key=ctx.paid_api_key,
        openrouter_api_keys=ctx.openrouter_api_keys,
        timeout_override_s=ctx.call_timeout_seconds(floor_s=15.0, ceiling_s=32.0),
        deadline_monotonic=ctx.sub_deadline(32.0, reserve_s=4.0, libre_max_s=40.0),
        on_model_switch=None,
    )
    score = max(0, min(85, int(parsed.aerial_match_score)))
    matches = [m.strip() for m in parsed.matches if m.strip()]
    mismatches = [m.strip() for m in parsed.mismatches if m.strip()]
    notes = f"[Vérification Orthophoto Zoom {zoom}] {parsed.aerial_notes.strip()}".strip()
    return aerial_photo, score, matches, mismatches, notes, model_used
