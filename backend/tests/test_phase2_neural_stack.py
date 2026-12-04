"""Phase 2 tests: neural prior (PLONK + GeoCLIP), MegaLoc + XFeat/ALIKED, local RapidOCR, and uniform OSM sampling."""

from __future__ import annotations

import io
import math
from datetime import datetime, timezone

import pytest
from PIL import Image, ImageDraw, ImageFont, ImageOps

from backend.api.routes import _format_markdown_report
from backend.prompts.hypothesizer_prompt import build_hypothesizer_user_prompt
from backend.providers.aggregator import StreetImageryAggregator
from backend.providers.base import StreetImageryProvider, haversine_m
from backend.schemas.investigation import (
    ExifMetadata,
    ForensicReport,
    InvestigationState,
    NeuralGeoCluster,
    StreetPhoto,
)
from backend.schemas.models import ResolvedModelConfig
from backend.tools.local_ocr import (
    extract_ocr_from_image_bytes,
    extract_ocr_on_crops_async,
    is_local_ocr_available,
)
from backend.tools.local_vision_vpr import (
    LocalVisionCandidateInput,
    compute_vpr_geometric_score,
    is_local_vision_available,
    rank_street_candidates_local,
)
from backend.tools.neural_geo_prior import (
    _WeightedGeoSample,
    cluster_geo_samples,
    is_neural_geo_prior_available,
    predict_neural_geo_prior,
)


def _to_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=94)
    return buf.getvalue()


def _make_sign_image(text: str, *, mirror: bool = False) -> Image.Image:
    """Generate a crisp high-resolution sign image (optionally mirrored to simulate a shop-window reflection)."""
    img = Image.new("RGB", (640, 180), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle((14, 14, 626, 166), outline=(25, 35, 65), width=4)
    font = None
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(font_path, 48)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default(size=44)
    draw.text((38, 60), text, fill=(15, 20, 35), font=font)
    if mirror:
        img = ImageOps.mirror(img)
    return img


def test_neural_geo_prior_spherical_clustering_antimeridian_and_multimodal() -> None:
    """Verify S² spherical centroid around the antimeridian (±180°) and multimodal clustering."""
    # 1. Antimeridian (Fiji / Taveuni: +179.7° and -179.8° must merge near ±180°, never at 0°!)
    antimeridian_samples = [
        _WeightedGeoSample(lat=-16.80, lng=179.75, weight=0.25, source="PLONK_OSV_5M"),
        _WeightedGeoSample(lat=-16.82, lng=179.92, weight=0.25, source="PLONK_OSV_5M"),
        _WeightedGeoSample(lat=-16.79, lng=-179.85, weight=0.25, source="GeoCLIP"),
        _WeightedGeoSample(lat=-16.81, lng=-179.70, weight=0.25, source="GeoCLIP"),
        # Invalid values to ignore cleanly
        _WeightedGeoSample(lat=float("nan"), lng=0.0, weight=0.5, source="PLONK_OSV_5M"),
        _WeightedGeoSample(lat=95.0, lng=10.0, weight=0.5, source="PLONK_OSV_5M"),
    ]
    anti_clusters = cluster_geo_samples(antimeridian_samples, cluster_radius_km=180.0, top_k=3)
    assert len(anti_clusters) == 1
    assert abs(anti_clusters[0].lng) > 179.0
    assert -17.5 <= anti_clusters[0].lat <= -16.0
    assert anti_clusters[0].consensus_models == ["GeoCLIP", "PLONK_OSV_5M"]

    # 2. Multimodal distribution (Salzburg 65% + Lyon 35% separated by > 650 km)
    multimodal = [
        *[_WeightedGeoSample(lat=47.80 + i * 0.02, lng=13.04 + i * 0.02, weight=0.10, source="PLONK_OSV_5M") for i in range(4)],
        *[_WeightedGeoSample(lat=47.81 + i * 0.01, lng=13.05, weight=0.125, source="GeoCLIP") for i in range(2)],
        *[_WeightedGeoSample(lat=45.76 + i * 0.02, lng=4.83 + i * 0.02, weight=0.116, source="PLONK_OSV_5M") for i in range(3)],
    ]
    clusters = cluster_geo_samples(multimodal, cluster_radius_km=180.0, top_k=5)
    assert len(clusters) == 2
    assert clusters[0].rank == 1
    assert abs(clusters[0].lat - 47.82) < 0.25
    assert clusters[0].probability_mass > clusters[1].probability_mass
    assert clusters[0].consensus_models == ["GeoCLIP", "PLONK_OSV_5M"]
    assert abs(clusters[1].lat - 45.78) < 0.25


def test_neural_geo_prior_prompt_injection_and_markdown_export() -> None:
    """Verify injection of the neural prior into the Hypothesizer prompt (pre-Venn) and Markdown report."""
    clusters = [
        NeuralGeoCluster(
            rank=1,
            label="Salzburg, Austria",
            lat=47.8095,
            lng=13.0550,
            radius_km=48.0,
            probability_mass=0.71,
            sample_count=28,
            consensus_models=["GeoCLIP", "PLONK_OSV_5M"],
        ),
    ]
    forensic = ForensicReport(
        summary="Alpine street with wooden chalets.",
        neural_geo_clusters=clusters,
        neural_geo_backends=["PLONK_OSV_5M", "GeoCLIP"],
        model_used="gemini-3.5-flash-lite",
    )
    exif = ExifMetadata(
        has_exif=False,
        width=1280,
        height=960,
        raw_width=1280,
        raw_height=960,
        orientation_applied=False,
        aspect_ratio=1.33,
        format="JPEG",
    )
    prompt = build_hypothesizer_user_prompt(
        exif=exif,
        forensic=forensic,
        cycle=1,
        max_candidates=3,
        previous_critiques=[],
        stage="region_city",
    )
    assert "MACRO REGIONAL PIXEL PRIOR" in prompt
    assert "Salzburg, Austria" in prompt
    assert "PLONK_OSV_5M + GeoCLIP" in prompt

    state = InvestigationState(
        investigation_id="inv_test_neural",
        created_at=datetime.now(timezone.utc),
        filename="alps.jpg",
        image_url="/api/investigations/inv_test_neural/image",
        config=ResolvedModelConfig(
            reasoning_model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            fast_model="gemini-3.5-flash-lite",
            thinking_level="medium",
            max_cycles=3,
            max_candidates=3,
        ),
        active_reasoning_model="gemini-4-hydrogen",
        forensic_report=forensic,
    )
    md = _format_markdown_report(state)
    assert "## Local Neural Geospatial Prior (Cycle 1)" in md
    assert "Salzburg, Austria" in md


@pytest.mark.asyncio
async def test_neural_geo_prior_live_offline_and_env_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify clean env-var disabling (without cache poisoning) + offline inference when installed."""
    monkeypatch.setenv("OPEN_RAVEN_DISABLE_HUB", "1")
    assert is_neural_geo_prior_available() is False
    clusters_off, backends_off, _ms = await predict_neural_geo_prior(
        _to_jpeg(Image.new("RGB", (256, 256), (120, 150, 180))),
        reverse_geocode=False,
    )
    assert clusters_off == []
    assert backends_off == []

    monkeypatch.delenv("OPEN_RAVEN_DISABLE_HUB", raising=False)
    if not is_neural_geo_prior_available():
        pytest.skip("Optional PLONK/GeoCLIP dependencies are not installed in this CI environment")

    clusters, backends, elapsed_ms = await predict_neural_geo_prior(
        _to_jpeg(Image.new("RGB", (320, 240), (140, 175, 210))),
        reverse_geocode=False,
        top_clusters=3,
    )
    assert elapsed_ms >= 0
    assert len(backends) >= 1
    assert len(clusters) >= 1
    for c in clusters:
        assert -90.0 <= c.lat <= 90.0
        assert -180.0 <= c.lng <= 180.0
        assert c.radius_km > 0.0
        assert math.isfinite(c.probability_mass)


@pytest.mark.asyncio
async def test_local_rapidocr_reads_sign_and_mirrored_reflection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify RapidOCR PP-OCRv6 on standard signage, mirrored window reflections, bbox crops, and env guard."""
    monkeypatch.setenv("OPEN_RAVEN_DISABLE_OCR", "1")
    assert is_local_ocr_available() is False
    assert extract_ocr_from_image_bytes(_to_jpeg(_make_sign_image("TEST 123"))) == []
    monkeypatch.delenv("OPEN_RAVEN_DISABLE_OCR", raising=False)

    if not is_local_ocr_available():
        pytest.skip("Optional RapidOCR dependency is not installed in this CI environment")

    # 1. Clean standard sign
    sign_bytes = _to_jpeg(_make_sign_image("AVENUE FOCH 18", mirror=False))
    hits = extract_ocr_from_image_bytes(sign_bytes, try_mirror=False, min_score=0.50)
    joined = " ".join(h["text"].upper() for h in hits)
    assert "FOCH" in joined or "AVENUE" in joined, f"RapidOCR failed to read sign: {hits}"
    assert hits[0]["box_0_1000"] is not None
    assert len(hits[0]["box_0_1000"]) == 4

    # 2. Horizontally flipped window reflection -> try_mirror=True must un-mirror it!
    mirror_bytes = _to_jpeg(_make_sign_image("BOULANGERIE", mirror=True))
    m_hits = extract_ocr_from_image_bytes(mirror_bytes, try_mirror=True, min_score=0.50)
    m_joined = " ".join(h["text"].upper() for h in m_hits)
    assert "BOULANGERIE" in m_joined, f"Mirrored RapidOCR failed to read reflection: {m_hits}"
    assert any(h["mirrored"] is True for h in m_hits)

    # 3. Reading via bbox crop [ymin, xmin, ymax, xmax] on full image with is_mirror=True
    canvas = Image.new("RGB", (1000, 600), (80, 90, 100))
    canvas.paste(_make_sign_image("PHARMACIE", mirror=True).resize((460, 130)), (260, 220))
    crop_hits = await extract_ocr_on_crops_async(
        _to_jpeg(canvas),
        [("Shop-window reflection", 340, 240, 620, 740, True)],
        min_score=0.50,
    )
    c_joined = " ".join(h["text"].upper() for h in crop_hits)
    assert "PHARMACIE" in c_joined, f"Mirrored RapidOCR crop missed text: {crop_hits}"


@pytest.mark.asyncio
async def test_district_sweep_uniform_stratified_coverage_and_osm_waypoints() -> None:
    """
    Verify that `sweep_district_photos` NEVER lets 120 center photos starve
    outer streets (900..1500 m) or targeted OSM road waypoints.
    """
    center_lat, center_lng = 48.8566, 2.3522
    km_lat = 111320.0
    km_lng = 111320.0 * math.cos(math.radians(center_lat))

    # 120 dense photos within the central 250 m (spaced ~25 m apart -> not deduplicated at 16 m)
    center_photos: list[StreetPhoto] = []
    for gx in range(-5, 6):
        for gy in range(-5, 6):
            if len(center_photos) >= 120:
                break
            plat = center_lat + (gy * 25.0) / km_lat
            plng = center_lng + (gx * 25.0) / km_lng
            center_photos.append(
                StreetPhoto(
                    id=f"center_{gx}_{gy}",
                    provider="panoramax",
                    image_url=f"https://ex/c_{gx}_{gy}.jpg",
                    lat=plat,
                    lng=plng,
                    distance_m=0.0,
                    compass_angle_deg=90.0,
                )
            )

    # 8 peripheral photos at ~1200 m all around + 4 photos on an OSM road waypoint 1050 m East
    outer_photos: list[StreetPhoto] = []
    for k in range(8):
        ang = math.radians(k * 45.0)
        plat = center_lat + (math.cos(ang) * 1200.0) / km_lat
        plng = center_lng + (math.sin(ang) * 1200.0) / km_lng
        outer_photos.append(
            StreetPhoto(
                id=f"outer_{k}",
                provider="panoramax",
                image_url=f"https://ex/o_{k}.jpg",
                lat=plat,
                lng=plng,
                distance_m=0.0,
                compass_angle_deg=90.0,
            )
        )

    wp_lat = center_lat + 150.0 / km_lat
    wp_lng = center_lng + 1050.0 / km_lng
    waypoint_photos = [
        StreetPhoto(
            id=f"osm_wp_{i}",
            provider="panoramax",
            image_url=f"https://ex/wp_{i}.jpg",
            lat=wp_lat + (i * 22.0) / km_lat,
            lng=wp_lng,
            distance_m=0.0,
            compass_angle_deg=90.0,
        )
        for i in range(4)
    ]

    all_world = [*center_photos, *outer_photos, *waypoint_photos]
    queried_tiles: list[tuple[float, float, int]] = []

    class _GridStreetProvider(StreetImageryProvider):
        name = "panoramax"

        def is_available(self) -> bool:
            return True

        async def search_nearby(self, lat, lng, radius_m, *, preferred_azimuth_deg=None, limit=30):
            queried_tiles.append((lat, lng, radius_m))
            hits = [p for p in all_world if haversine_m(lat, lng, p.lat, p.lng) <= radius_m]
            return hits[:limit]

    agg = StreetImageryAggregator(providers=[_GridStreetProvider()])
    outcome = await agg.sweep_district_photos(
        center_lat,
        center_lng,
        radius_m=1800.0,
        preferred_azimuth_deg=90.0,
        street_waypoints=[(wp_lat, wp_lng)],
        max_photos=40,
        per_tile_limit=60,
    )

    assert len(outcome.photos) == 40
    # For radius_m = 1800 m (> 1550 m), the staggered double ring + waypoint must generate >= 13 tiles
    assert len(queried_tiles) >= 13

    selected_ids = {p.id for p in outcome.photos}
    outer_selected = [p for p in outcome.photos if p.distance_m >= 950.0]
    wp_selected = [pid for pid in selected_ids if pid.startswith("osm_wp_")]

    # Proves there is NO longer peripheral starvation and the OSM waypoint is prioritized!
    assert len(outer_selected) >= 6, f"Outer streets starved by center: {len(outer_selected)}"
    assert len(wp_selected) >= 1, "OSM road waypoint missing from stratified selection"


@pytest.mark.asyncio
async def test_vpr_offline_env_non_poisoning_and_cross_season_score_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that OPEN_RAVEN_DISABLE_HUB=1 does not poison the engine and respects score bounds."""
    # CVPRW 2025 score safeguards:
    # - Cross-season consensus (22..27 clean inliers + VPR >= 0.62) capped <= 79 (never auto-locks at 80!)
    cs_score = compute_vpr_geometric_score(vpr_cosine=0.72, inliers=24, inlier_ratio=0.75, spatial_spread=0.22)
    assert 73 <= cs_score <= 79
    # - Few inliers or low inlier ratio stays <= 72
    assert compute_vpr_geometric_score(vpr_cosine=0.88, inliers=15, inlier_ratio=0.50, spatial_spread=0.25) <= 72

    if not is_local_vision_available():
        pytest.skip("PyTorch is not installed in this CI environment")

    img = _to_jpeg(Image.new("RGB", (256, 256), (110, 130, 150)))
    monkeypatch.setenv("OPEN_RAVEN_DISABLE_HUB", "1")
    off_res = await rank_street_candidates_local(
        img,
        [LocalVisionCandidateInput(item_id="c1", jpeg_bytes=img)],
        top_k_lightglue=1,
        top_k_return=1,
    )
    assert len(off_res) == 1
    assert off_res[0].vpr_backend == "spatial_hog_hsv_offline"
    assert off_res[0].matcher_backend == "opencv_sift_magsac"

    # After removing the env var, MegaLoc + XFeat/LighterGlue must respond normally!
    monkeypatch.delenv("OPEN_RAVEN_DISABLE_HUB", raising=False)
    on_res = await rank_street_candidates_local(
        img,
        [LocalVisionCandidateInput(item_id="c1", jpeg_bytes=img)],
        top_k_lightglue=1,
        top_k_return=1,
    )
    assert len(on_res) == 1
    assert on_res[0].vpr_backend in ("megaloc_dinov2_salad_8448", "eigenplaces_resnet50_512", "convnext_tiny_gem_768")
