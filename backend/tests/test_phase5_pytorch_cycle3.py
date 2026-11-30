"""Tests Phase 5 : Moteur PyTorch local Cycle 3 (EigenPlaces VPR + DISK/LightGlue/MAGSAC + Cross-View + Sweep Quartier)."""

from __future__ import annotations

import io
import random

import httpx
import pytest
from PIL import Image, ImageDraw

from backend.core.config import Settings
from backend.main import create_app
from backend.providers.aggregator import StreetImageryAggregator
from backend.providers.base import StreetImageryProvider
from backend.schemas.investigation import StreetPhoto
from backend.tools.local_vision_vpr import (
    LocalAerialCandidateInput,
    LocalVisionCandidateInput,
    compute_vpr_geometric_score,
    get_local_vision_status,
    is_local_vision_available,
    rank_aerial_orthophotos_local,
    rank_street_candidates_local,
)


def _make_textured_street_scene(seed: int = 42, size: tuple[int, int] = (512, 384)) -> Image.Image:
    """Construit une façade architecturale riche en coins/arêtes (fenêtres, balcons, briques, marquages) pour DISK+LightGlue."""
    rng = random.Random(seed)
    w, h = size
    img = Image.new("RGB", (w, h), (155, 185, 220))
    draw = ImageDraw.Draw(img)

    # Chaussée en bas
    draw.rectangle((0, int(h * 0.68), w, h), fill=(58, 60, 66))
    for i in range(6):
        x0 = 30 + i * 82
        draw.polygon([(x0, int(h * 0.78)), (x0 + 38, int(h * 0.78)), (x0 + 26, int(h * 0.92)), (x0 - 12, int(h * 0.92))], fill=(232, 232, 238))

    # Immeubles à fenêtres contrastées + enseignes géométriques
    b_colors = [(186, 152, 122), (164, 134, 118), (195, 176, 148), (140, 124, 114)]
    for b_idx in range(4):
        bx0 = b_idx * (w // 4)
        bx1 = bx0 + (w // 4) - 4
        by0 = 36 + rng.randint(0, 38)
        by1 = int(h * 0.68)
        draw.rectangle((bx0, by0, bx1, by1), fill=b_colors[(b_idx + seed) % len(b_colors)], outline=(45, 38, 34), width=2)
        # Fenêtres + croisillons
        for row in range(by0 + 16, by1 - 44, 34):
            for col in range(bx0 + 12, bx1 - 24, 28):
                draw.rectangle((col, row, col + 18, row + 24), fill=(32, 42, 58), outline=(235, 228, 215), width=2)
                draw.line((col + 9, row, col + 9, row + 24), fill=(210, 205, 195), width=1)
                draw.line((col, row + 12, col + 18, row + 12), fill=(210, 205, 195), width=1)
        # Enseigne unique en rez-de-chaussée
        draw.rectangle((bx0 + 8, by1 - 32, bx1 - 8, by1 - 8), fill=(35 + b_idx * 35, 50, 110 - b_idx * 15), outline=(245, 245, 245), width=2)
        for k in range(5):
            px = bx0 + 14 + k * 18
            draw.ellipse((px, by1 - 26, px + 9, by1 - 14), fill=(245, 225, 120))

    # Détails haute fréquence (lampadaires, câbles, dalles)
    for x_p in range(45, w, 125):
        draw.line((x_p, 24, x_p, int(h * 0.72)), fill=(28, 30, 34), width=3)
        draw.rectangle((x_p - 10, 20, x_p + 10, 30), fill=(240, 240, 220), outline=(40, 40, 40))

    return img


def _make_decoy_forest_scene(seed: int = 99, size: tuple[int, int] = (512, 384)) -> Image.Image:
    """Scène radicalement différente (forêt/colline courbée) servant de leurre négatif."""
    rng = random.Random(seed)
    w, h = size
    img = Image.new("RGB", (w, h), (195, 210, 218))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, int(h * 0.45), w, h), fill=(42, 82, 44))
    for _ in range(90):
        cx = rng.randint(0, w)
        cy = rng.randint(int(h * 0.28), int(h * 0.85))
        r = rng.randint(14, 38)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(28 + rng.randint(0, 45), 65 + rng.randint(0, 65), 30 + rng.randint(0, 25)))
    return img


def _to_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_local_vpr_and_lightglue_separates_same_street_from_decoys() -> None:
    """Vérifie en conditions réelles PyTorch (EigenPlaces VPR + DISK/LightGlue + MAGSAC) la séparation rue exacte vs leurres."""
    assert is_local_vision_available() is True

    query_img = _make_textured_street_scene(seed=11)
    # Simule une photo prise quelques mètres plus loin sur la MÊME rue (léger recadrage + légère translation)
    same_street_crop = query_img.crop((34, 22, 478, 362)).resize((512, 384), Image.Resampling.BILINEAR)
    decoy_1 = _make_decoy_forest_scene(seed=77)
    decoy_2 = _make_decoy_forest_scene(seed=123)

    candidates = [
        LocalVisionCandidateInput(item_id="decoy_forest_1", jpeg_bytes=_to_jpeg(decoy_1)),
        LocalVisionCandidateInput(item_id="same_street_exact", jpeg_bytes=_to_jpeg(same_street_crop)),
        LocalVisionCandidateInput(item_id="decoy_forest_2", jpeg_bytes=_to_jpeg(decoy_2)),
    ]

    matches = await rank_street_candidates_local(
        _to_jpeg(query_img),
        candidates,
        top_k_lightglue=3,
        top_k_return=3,
    )
    assert len(matches) == 3
    top = matches[0]
    assert top.item_id == "same_street_exact"
    assert top.inliers >= 28, f"Trop peu d'inliers MAGSAC sur la même rue : {top.inliers}"
    assert top.composite_score >= 80, f"Score composite trop bas sur la même rue : {top.composite_score}"

    for decoy in matches[1:]:
        assert decoy.composite_score < 70, f"Faux positif sur un leurre ({decoy.item_id}) : score={decoy.composite_score}"


@pytest.mark.asyncio
async def test_local_crossview_aerial_ranking_prefers_aligned_road_orthophoto() -> None:
    """Vérifie le Stage 3 Cross-View (sans Street View) : une route Nord-Sud alignée bat une route Est-Ouest."""
    query_img = _make_textured_street_scene(seed=21)

    # Orthophoto A : route verticale Nord-Sud (azimut 0°) bien marquée au centre
    ortho_ns = Image.new("RGB", (320, 320), (62, 92, 54))
    d_ns = ImageDraw.Draw(ortho_ns)
    d_ns.rectangle((144, 0, 176, 320), fill=(115, 118, 124))
    d_ns.line((160, 0, 160, 320), fill=(245, 245, 245), width=2)

    # Orthophoto B : route horizontale Est-Ouest (azimut 90°) perpendiculaire à l'attendu
    ortho_ew = Image.new("RGB", (320, 320), (62, 92, 54))
    d_ew = ImageDraw.Draw(ortho_ew)
    d_ew.rectangle((0, 144, 320, 176), fill=(115, 118, 124))
    d_ew.line((0, 160, 320, 160), fill=(245, 245, 245), width=2)

    ranked = await rank_aerial_orthophotos_local(
        _to_jpeg(query_img),
        [
            LocalAerialCandidateInput(
                item_id="road_ew_wrong",
                lat=45.5,
                lng=6.5,
                ortho_bytes=_to_jpeg(ortho_ew),
                osm_geometry_score=48,
                road_bearing_deg=90.0,
                label="Axe Est-Ouest",
            ),
            LocalAerialCandidateInput(
                item_id="road_ns_right",
                lat=45.51,
                lng=6.51,
                ortho_bytes=_to_jpeg(ortho_ns),
                osm_geometry_score=86,
                road_bearing_deg=0.0,
                label="Axe Nord-Sud",
            ),
        ],
        expected_road_azimuth_deg=0.0,
    )
    assert len(ranked) == 2
    assert ranked[0].item_id == "road_ns_right"
    assert ranked[0].orientation_agreement > ranked[1].orientation_agreement
    assert ranked[0].composite_score > ranked[1].composite_score


@pytest.mark.asyncio
async def test_district_sweep_thins_duplicate_sequence_frames_and_keeps_distinct_streets() -> None:
    """Vérifie le balayage multi-tuiles Cycle 3 : déduplique les frames espacées de <16 m et garde les rues distinctes."""

    class _FakeStreetProvider(StreetImageryProvider):
        name = "panoramax"

        def is_available(self) -> bool:
            return True

        async def search_nearby(self, lat, lng, radius_m, *, preferred_azimuth_deg=None, limit=6):
            return [
                # 3 frames quasi collées (< 5 m) sur le même trottoir -> ne doit en garder qu'1 !
                StreetPhoto(id="p1", provider="panoramax", image_url="https://ex/1.jpg", lat=48.85660, lng=2.35220, distance_m=5.0, compass_angle_deg=90.0),
                StreetPhoto(id="p2", provider="panoramax", image_url="https://ex/2.jpg", lat=48.85662, lng=2.35221, distance_m=7.0, compass_angle_deg=92.0),
                StreetPhoto(id="p3", provider="panoramax", image_url="https://ex/3.jpg", lat=48.85663, lng=2.35222, distance_m=8.0, compass_angle_deg=88.0),
                # Même endroit mais azimut opposé (+180°) -> doit être CONSERVÉE !
                StreetPhoto(id="p4", provider="panoramax", image_url="https://ex/4.jpg", lat=48.85661, lng=2.35220, distance_m=6.0, compass_angle_deg=270.0),
                # Autre rue à ~250 m -> doit être CONSERVÉE !
                StreetPhoto(id="p5", provider="panoramax", image_url="https://ex/5.jpg", lat=48.85880, lng=2.35220, distance_m=245.0, compass_angle_deg=90.0),
            ]

    agg = StreetImageryAggregator(providers=[_FakeStreetProvider()])
    outcome = await agg.sweep_district_photos(48.85660, 2.35220, radius_m=900.0, preferred_azimuth_deg=90.0)
    ids = {p.id for p in outcome.photos}
    assert "p4" in ids
    assert "p5" in ids
    # Parmi p1/p2/p3 (tous < 5 m au même azimut ~90°), un seul survivant doit rester
    assert len(ids & {"p1", "p2", "p3"}) == 1


@pytest.mark.asyncio
async def test_local_pytorch_provider_status_and_score_gating() -> None:
    """Vérifie l'exposition du statut PyTorch dans /api/providers/status et le garde-fou anti-faux-verrou."""
    # Sans VPR cohérent (0.10) ou sans inliers suffisants, le score reste plafonné <= 72
    assert compute_vpr_geometric_score(vpr_cosine=0.10, inliers=35, inlier_ratio=0.7, spatial_spread=0.2) <= 72
    assert compute_vpr_geometric_score(vpr_cosine=0.85, inliers=80, inlier_ratio=0.85, spatial_spread=0.4) >= 92

    st = get_local_vision_status()
    assert st["available"] is True

    app = create_app(settings=Settings(GEMINI_API_KEY="test-key"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/providers/status")
        assert resp.status_code == 200
        providers = resp.json()["providers"]
        pytorch_item = next((p for p in providers if p["id"] == "local_pytorch_vpr"), None)
        assert pytorch_item is not None
        assert pytorch_item["status"] == "ready"
        assert pytorch_item["configured"] is True


@pytest.mark.asyncio
async def test_local_vpr_and_lightglue_matches_via_exact_spot_extra_photo() -> None:
    """Vérifie qu'une photo supplémentaire 'exact_spot' permet au moteur PyTorch VPR + LightGlue de verrouiller la rue même si Photo #1 regarde ailleurs."""
    assert is_local_vision_available() is True

    # Photo #1 regarde un autre côté (leurre forêt/parc), tandis que Photo #2 (exact_spot) montre la façade de la rue
    primary_other_angle = _make_decoy_forest_scene(seed=201)
    extra_exact_spot = _make_textured_street_scene(seed=55)
    same_street_crop = extra_exact_spot.crop((30, 20, 482, 364)).resize((512, 384), Image.Resampling.BILINEAR)
    decoy_street = _make_decoy_forest_scene(seed=303)

    candidates = [
        LocalVisionCandidateInput(item_id="decoy_unrelated", jpeg_bytes=_to_jpeg(decoy_street)),
        LocalVisionCandidateInput(item_id="matched_via_extra_photo", jpeg_bytes=_to_jpeg(same_street_crop)),
    ]

    ranked = await rank_street_candidates_local(
        _to_jpeg(primary_other_angle),
        candidates,
        extra_query_images=[_to_jpeg(extra_exact_spot)],
        top_k_lightglue=2,
    )
    assert len(ranked) == 2
    assert ranked[0].item_id == "matched_via_extra_photo"
    assert ranked[0].inliers >= 28
    assert ranked[0].composite_score >= 80
    assert ranked[0].composite_score > ranked[1].composite_score + 20

