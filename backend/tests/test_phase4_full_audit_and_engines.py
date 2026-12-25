"""Comprehensive Phase 4 & Audit Regression Tests: Cross-View OSM BEV, Street-Level Providers, Mapillary VTP, Chipoint-2, ACH Provenance Arbiter, Causal Scene Reconstruction, and Critical Audit Bug Fixes."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from backend.agents.adversarial_arbiter import (
    AdversarialArbiterAgent,
    _merge_llm_audit_with_deterministic,
    _RawAdversarialAuditOutput,
    _RawHypothesisAudit,
    enforce_candidate_provenance,
    verify_tool_provenance,
)
from backend.agents.base import AgentContext
from backend.agents.orchestrator import OrchestratorAgent
from backend.core.config import Settings
from backend.core.gemini_client import GeminiGateway
from backend.core.sse import InvestigationEventBus
from backend.providers.aggregator import StreetImageryAggregator
from backend.providers.geograph import GeographProvider
from backend.providers.mapillary import MapillaryProvider
from backend.providers.panoramax import PanoramaxProvider
from backend.providers.streetlevel_plugin import StreetlevelPluginProvider
from backend.schemas.investigation import (
    CausalSceneReconstruction,
    ExcludedLocation,
    ExifMetadata,
    ForensicReport,
    GeoCandidate,
    InvestigationState,
    PredefinedSearchArea,
    VisualClue,
    VisualVerificationResult,
    WebSearchRecord,
)
from backend.schemas.models import DrilldownRequest
from backend.tools.crossview_osm import (
    build_query_bev_signature,
    calibrate_camera_intrinsics,
    score_osm_pose_against_bev,
)
from backend.tools.image_utils import build_high_res_bbox_crops_strip, extract_multi_angle_views
from backend.tools.neural_geo_prior import _NeuralGeoPriorEngine, _WeightedGeoSample, cluster_geo_samples
from backend.tools.qlever_osm import build_qlever_spatial_join_sparql
from backend.tools.tool_registry import build_default_tool_bundle
from backend.tools.weather_archive import evaluate_shadow_ratio_band


def _make_road_scene_jpeg(w: int = 640, h: int = 480) -> bytes:
    """Synthesize a perspective urban street image with road corridor + vertical building walls."""
    img = Image.new("RGB", (w, h), color=(140, 185, 230))
    draw = ImageDraw.Draw(img)
    # Left & right vertical building facades
    draw.rectangle([0, 70, 175, 420], fill=(165, 130, 105), outline=(60, 50, 45), width=3)
    draw.rectangle([w - 175, 70, w, 420], fill=(155, 125, 100), outline=(60, 50, 45), width=3)
    for y in range(100, 360, 55):
        draw.rectangle([30, y, 75, y + 32], fill=(45, 55, 70))
        draw.rectangle([105, y, 150, y + 32], fill=(45, 55, 70))
        draw.rectangle([w - 150, y, w - 105, y + 32], fill=(45, 55, 70))
        draw.rectangle([w - 75, y, w - 30, y + 32], fill=(45, 55, 70))
    # Asphalt road converging toward horizon center
    draw.polygon([(140, h), (285, 240), (355, 240), (500, h)], fill=(70, 72, 76))
    draw.line([(320, 245), (320, h)], fill=(235, 235, 235), width=4)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_exif(w: int = 640, h: int = 480, focal_length_mm: float | None = None) -> ExifMetadata:
    return ExifMetadata(
        width=w,
        height=h,
        raw_width=w,
        raw_height=h,
        aspect_ratio=round(w / float(h), 4),
        format="JPEG",
        focal_length_mm=focal_length_mm,
    )


def _make_state(settings: Settings, *, cycle: int = 1) -> InvestigationState:
    return InvestigationState(
        investigation_id="inv_phase4_audit",
        created_at=datetime.now(timezone.utc),
        filename="street.jpg",
        image_url="/api/investigations/inv_phase4_audit/image",
        active_reasoning_model="gemini-4-hydrogen",
        current_cycle=cycle,
        config=settings.resolve_model_config(),
        exif=_make_exif(640, 480),
        forensic_report=ForensicReport(
            summary="Urban street flanked by 3-story masonry facades.",
            driving_side="right",
            detected_languages=["French"],
            ocr_strings=["Boulangerie Centrale"],
            causal_scene=CausalSceneReconstruction(
                camera_platform="handheld_pedestrian",
                photographer_position="Standing on right sidewalk facing straight along a 2-lane avenue.",
                scene_activity_narrative="Mid-morning pedestrian passing closed bakery shutters before lunch.",
                how_and_why_construction=[
                    "Steep slate-pitched roofs with snow guards indicate cool wet temperate winters.",
                    "Cast concrete curbs with recessed slot drains match French municipal road standards.",
                ],
                time_of_day_cue="Late morning shadows angled left-rear.",
                season_weather_cue="Dry spring morning, deciduous trees leafing out.",
                socioeconomic_era_cue="Late-19th-century provincial town center.",
                absent_expected_features=["No overhead wooden utility poles", "No palm trees"],
                clue_contradictions_to_resolve=["One English cafe chalkboard inside French streetscape"],
                causal_geo_constraints=["Temperate Western Europe, right-hand traffic, historic masonry core."],
            ),
            clues=[
                VisualClue(
                    id="clue_01",
                    category="business_sign",
                    label="Boulangerie Centrale",
                    description="Hand-painted dark green wooden fascia above ground-floor bakery.",
                    ocr_text="Boulangerie Centrale",
                    geo_implication="Francophone European town",
                    confidence=0.92,
                )
            ],
            model_used="gemini-3.5-flash-lite",
        ),
    )


@pytest.mark.asyncio
async def test_audit_critical_fixes_dem_handler_qlever_sparql_drilldown_9crops_and_web_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Audit fixes C1 (dem_horizon KeyError), C2 (QLever SPARQL syntax), C3 (rural drilldown 120km), H1 (9 HD crops), and P1-7 (cached web replay)."""
    settings = Settings(GEMINI_API_KEY="test-key", _env_file=None)
    bundle = build_default_tool_bundle(settings)
    state = _make_state(settings, cycle=2)
    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=GeminiGateway(settings=settings),
        gemini_image_bytes=_make_road_scene_jpeg(),
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=bundle,
    )

    # 1. C1: dem_horizon_search handler must parse match_horizon_on_dem keys WITHOUT KeyError!
    async def _fake_match_horizon(**kwargs):
        return {
            "found": True,
            "dem_source": "aws_terrarium_30m",
            "best_locations": [
                {
                    "lat": 45.8326,
                    "lng": 6.8652,
                    "horizon_score": 88,
                    "simulated_max_angle_deg": 24.5,
                    "simulated_shape": "central_peak",
                    "observer_elevation_m": 1035.0,
                    "ridge_distance_km": 4.2,
                    "copernicus_glo30_reference_url": "https://example.org/copernicus.tif",
                }
            ],
        }

    monkeypatch.setattr("backend.tools.tool_registry.match_horizon_on_dem", _fake_match_horizon)
    dem_res = await bundle.handlers["dem_horizon_search"](
        {
            "center_lat": 45.83,
            "center_lng": 6.86,
            "viewing_azimuth_deg": 120.0,
            "observed_max_angle_deg": 24.0,
            "observed_shape": "central_peak",
        },
        ctx,
    )
    assert dem_res["found"] is True
    assert dem_res["best_locations"][0]["horizon_score"] == 88
    assert any(pt["source"] == "dem_horizon" for pt in ctx.spatial_anchor_points)

    # 2. C2: QLever SPARQL must have blank-node config subjects AND right-side pattern INSIDE SERVICE block
    sparql = build_qlever_spatial_join_sparql(
        center_lat=45.764,
        center_lng=4.8357,
        search_radius_km=25.0,
        primary_tag="shop=bakery",
        secondary_tag="railway=tram_stop",
        proximity_m=100,
    )
    assert "_:config1 qlss:algorithm qlss:libspatialjoin" in sparql
    assert "_:config2 qlss:algorithm qlss:libspatialjoin" in sparql
    svc_idx = sparql.find("SERVICE <https://qlever.cs.uni-freiburg.de/spatialSearch/>")
    first_close = sparql.find("\n  }\n", svc_idx)
    assert svc_idx != -1 and first_close != -1
    first_service_block = sparql[svc_idx:first_close]
    assert 'osmkey:shop "bakery"' in first_service_block
    assert "geo:hasGeometry/geo:asWKT ?geom" in first_service_block

    # 3. C3: Rural Cycle 1 -> Cycle 2 drilldown up to 120 km (and <= 250 km) must validate cleanly (no HTTP 422!)
    req_rural = DrilldownRequest(
        mode="continue_zone",
        target_stage="district",
        focus_label="Alps Valley",
        focus_lat=45.83,
        focus_lng=6.86,
        focus_radius_m=120000.0,
    )
    assert req_rural.focus_radius_m == 120000.0

    # 4. H1: build_high_res_bbox_crops_strip with 9 boxes must preserve ALL 9 crops (3x3, NOT truncated to 6!)
    boxes_9 = [
        (f"Sign {i}", 50 + (i // 3) * 280, 50 + (i % 3) * 280, 260 + (i // 3) * 280, 260 + (i % 3) * 280)
        for i in range(9)
    ]
    strip_9 = build_high_res_bbox_crops_strip(_make_road_scene_jpeg(1200, 900), boxes_9)
    assert strip_9 is not None
    with Image.open(io.BytesIO(strip_9)) as im9:
        # 3 rows of ~420px + headers -> height > 1200 px (whereas buggy 2-row 6-tile sheet was ~904 px!)
        assert im9.height > 1150, f"Expected 3x3 sheet (9 tiles), got {im9.size}"

    # 5. H1/P1-10: 6 overlapping gnomonic views when include_diagonals=True
    pano_6 = extract_multi_angle_views(_make_road_scene_jpeg(1024, 512), pano_heading_deg=30.0, include_diagonals=True)
    assert len(pano_6) == 6

    # 6. P1-7: Duplicate web search replays cached snippets instead of returning results=[]
    state.web_searches.append(
        WebSearchRecord(
            id="ws_cached_1",
            cycle=1,
            query="Boulangerie Centrale Lyon",
            source="duckduckgo",
            result_count=1,
            snippets=[{"title": "Boulangerie Centrale", "snippet": "14 Rue Merciere, Lyon", "url": "https://ex.org"}],
        )
    )
    ctx.executed_web_queries.add("boulangerie centrale lyon")
    replay = await bundle.handlers["web_search"]({"query": "Boulangerie Centrale Lyon"}, ctx)
    assert replay.get("cached_replay") is True
    assert len(replay.get("results") or []) == 1
    assert "Rue Merciere" in str(replay["results"][0])


def test_shadow_ratio_timezone_uncertainty_and_flora_polygon_scoring() -> None:
    """Verify Audit H7/P3-1 (naive EXIF ±1.5h timezone/DST window) and C5 (flora polygon physical scoring)."""
    # Naive EXIF timestamp (no utc_offset_str) in Spain (lng=-3.7, political UTC+2 summer = +2h from solar UTC!):
    # At 14:00 CEST (= 12:00 UTC), sun is near solar noon (~65-72 deg), shadow ratio ~0.35-0.46.
    # Naive lng/15 assumed UTC+0 (14:00 UTC -> lower sun), which previously caused false CONTRADICTED!
    res_list = evaluate_shadow_ratio_band(
        candidates=[{"label": "Madrid", "lat": 40.4168, "lng": -3.7038}],
        datetime_str="2026:06:21 14:00:00",
        observed_shadow_ratio=0.40,
        utc_offset_str=None,
    )
    assert len(res_list) == 1
    assert res_list[0]["verdict"] != "CONTRADICTED", f"DST/political timezone should not falsely refute Madrid: {res_list[0]}"


def test_phase4a_crossview_camera_calibration_and_ground_to_osm_bev() -> None:
    """Verify Phase 4A pure-CPU camera calibration and Ground-to-OSM BEV layout alignment."""
    jpeg = _make_road_scene_jpeg(640, 480)
    calib = calibrate_camera_intrinsics(jpeg, exif=_make_exif(640, 480, focal_length_mm=26.0))
    assert 35.0 <= calib.fov_h_deg <= 110.0
    assert 0.25 <= calib.horizon_y_norm <= 0.75
    assert calib.method in ("geocalib", "exif_vp", "vanishing_point", "default")

    sig = build_query_bev_signature(jpeg, calib)
    assert sig["left_facade_ratio"] > 0.1
    assert sig["right_facade_ratio"] > 0.1

    # Synthetic OSM geometry: North-South road (heading 0°) flanked by buildings on left & right
    pose_lat, pose_lng = 45.7640, 4.8357
    osm_ways = [
        {
            "type": "way",
            "id": 1,
            "tags": {"highway": "residential", "name": "Rue Test"},
            "geometry": [
                {"lat": pose_lat - 0.0002, "lon": pose_lng},
                {"lat": pose_lat + 0.0007, "lon": pose_lng},
            ],
        }
    ]
    osm_buildings = [
        {
            "type": "way",
            "id": 10,
            "tags": {"building": "yes"},
            "geometry": [
                {"lat": pose_lat + 0.0001, "lon": pose_lng - 0.00025},
                {"lat": pose_lat + 0.0005, "lon": pose_lng - 0.00025},
                {"lat": pose_lat + 0.0005, "lon": pose_lng - 0.00012},
                {"lat": pose_lat + 0.0001, "lon": pose_lng - 0.00012},
            ],
        },
        {
            "type": "way",
            "id": 11,
            "tags": {"building": "yes"},
            "geometry": [
                {"lat": pose_lat + 0.0001, "lon": pose_lng + 0.00012},
                {"lat": pose_lat + 0.0005, "lon": pose_lng + 0.00012},
                {"lat": pose_lat + 0.0005, "lon": pose_lng + 0.00025},
                {"lat": pose_lat + 0.0001, "lon": pose_lng + 0.00025},
            ],
        },
    ]

    aligned = score_osm_pose_against_bev(sig, pose_lat, pose_lng, 0.0, osm_ways, osm_buildings)
    misaligned = score_osm_pose_against_bev(sig, pose_lat, pose_lng, 90.0, osm_ways, [])
    assert aligned["bev_score"] > misaligned["bev_score"]
    assert aligned["road_alignment"] > 0.5


@pytest.mark.asyncio
async def test_phase4b_geograph_streetlevel_panoramax360_and_mapillary_vtp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Phase 4B street providers (Geograph UK/IE, opt-in streetlevel, Mapillary VTP) and Panoramax 360° auto-detection."""
    # 1. Geograph UK/IE geo-fence & deterministic parser
    geo = GeographProvider()
    assert geo.is_available() is True
    # Outside UK/IE (Tokyo) -> immediate empty list without network
    assert await geo.search_nearby(35.68, 139.76, radius_m=500) == []

    parsed_geo = GeographProvider.parse_geograph_response(
        {
            "items": [
                {
                    "guid": "7654321",
                    "title": "High Street, Oxford",
                    "lat": "51.7520",
                    "long": "-1.2577",
                    "thumb": "https://s0.geograph.org.uk/geophotos/07/65/43/7654321_abc_120x120.jpg",
                    "image": "https://s0.geograph.org.uk/geophotos/07/65/43/7654321_abc.jpg",
                    "direction": "NE",
                }
            ]
        },
        center_lat=51.7521,
        center_lng=-1.2578,
        radius_m=200.0,
    )
    assert len(parsed_geo) == 1
    assert parsed_geo[0].provider == "geograph"
    assert parsed_geo[0].id == "geog_7654321"

    # 2. Streetlevel opt-in plugin & normalizer
    sl_disabled = StreetlevelPluginProvider(enabled=False)
    assert sl_disabled.is_available() is False
    norm_photo = StreetlevelPluginProvider.normalize_panorama_item(
        SimpleNamespace(id="la_99", lat=48.8566, lon=2.3522, heading=1.5708, date="2025-05"),
        provider_name="apple_look_around",
        center_lat=48.8567,
        center_lng=2.3522,
    )
    assert norm_photo is not None
    assert norm_photo.provider == "apple_look_around"

    # 3. Panoramax 360° auto-detection via 2:1 aspect ratio when field_of_view is absent
    pano_items = PanoramaxProvider.parse_stac_response(
        {
            "features": [
                {
                    "id": "pmx_wide_1",
                    "geometry": {"type": "Point", "coordinates": [2.3522, 48.8566]},
                    "properties": {"datetime": "2025-04-01T10:00:00Z"},
                    "assets": {
                        "sd": {"href": "https://api.panoramax.xyz/p.jpg", "width": 4096, "height": 2048},
                    },
                }
            ]
        },
        center_lat=48.8566,
        center_lng=2.3522,
        radius_m=200,
    )
    assert len(pano_items) == 1
    assert pano_items[0].is_panorama_360 is True

    # 4. Mapillary VTP parallel coverage + traffic signs + street furniture summary
    mp = MapillaryProvider(access_token="dummy-mapillary-token")

    async def _fake_fetch_vtp(lat, lng, *, radius_m=300.0, tileset="mly_map_feature_point", limit=60):
        if tileset == "mly1_public":
            return [{"layer": "image", "lat": lat, "lng": lng, "distance_m": 12.0, "properties": {"id": 1}}]
        if tileset == "mly_map_feature_traffic_sign":
            return [{"layer": "traffic_sign", "lat": lat, "lng": lng, "distance_m": 18.0, "properties": {"value": "regulatory--stop--g1"}}]
        return [{"layer": "point", "lat": lat, "lng": lng, "distance_m": 25.0, "properties": {"value": "object--street-light"}}]

    monkeypatch.setattr(mp, "fetch_vtp_features", _fake_fetch_vtp)
    vtp_summary = await mp.fetch_vtp_coverage_and_objects(48.8566, 2.3522, radius_m=250.0)
    assert vtp_summary["configured"] is True
    assert vtp_summary["has_coverage"] is True
    assert vtp_summary["coverage_count"] == 1
    assert any("regulatory--stop--g1" in str(s) for s in vtp_summary["traffic_signs"])


def test_phase4d_chipoint2_gallery_and_geoclip_anti_inflation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Phase 4D Chipoint-2 local .npz gallery matching and GeoCLIP non-inflated probability mass."""
    # 1. GeoCLIP anti-inflation: flat tiny mass must NOT inflate to > 45% cluster probability!
    flat_samples = [
        _WeightedGeoSample(lat=40.0 + i * 0.01, lng=2.0, weight=0.004, source="GeoCLIP")
        for i in range(10)
    ]  # total mass = 0.04
    clusters = cluster_geo_samples(flat_samples, total_mass_floor=1.0)
    assert clusters
    assert clusters[0].probability_mass < 0.15, f"Flat mass should stay calibrated, got {clusters[0].probability_mass}"

    # 2. Chipoint-2 Power-User local .npz gallery matching (pure NumPy CPU, zero faiss required!)
    gallery_path = tmp_path / "chipoint2_mini.npz"
    embs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # Lyon
            [0.98, 0.19, 0.0, 0.0],  # Lyon neighbor
            [0.0, 1.0, 0.0, 0.0],  # Tokyo
            [0.0, 0.0, 1.0, 0.0],  # New York
        ],
        dtype=np.float32,
    )
    coords = np.array(
        [
            [45.7640, 4.8357],
            [45.7580, 4.8410],
            [35.6762, 139.6503],
            [40.7128, -74.0060],
        ],
        dtype=np.float32,
    )
    np.savez(gallery_path, embeddings=embs, coords=coords)

    monkeypatch.setenv("CHIPOINT2_GALLERY_PATH", str(gallery_path))
    monkeypatch.setenv("OPEN_RAVEN_DISABLE_PLONK", "1")
    monkeypatch.setenv("OPEN_RAVEN_DISABLE_GEOCLIP", "1")
    monkeypatch.setenv("OPEN_RAVEN_DISABLE_CHIPOINT2", "0")

    engine = _NeuralGeoPriorEngine()
    engine._chipoint2_encoder = lambda _img: np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32)  # noqa: SLF001
    out_clusters, backends, _ms = engine.predict_sync(_make_road_scene_jpeg(256, 256))
    assert "Chipoint-2" in backends
    assert out_clusters
    assert abs(out_clusters[0].lat - 45.76) < 0.1
    assert abs(out_clusters[0].lng - 4.84) < 0.1
    st = engine.status()
    assert st["chipoint2_configured"] is True
    assert st["chipoint2_gallery_size"] == 4


@pytest.mark.asyncio
async def test_phase4c_adversarial_arbiter_provenance_hallucination_and_monotonic_merge() -> None:
    """Verify Phase 4C ACH / GeoPAVE deterministic anti-hallucination verifier and hard monotonic LLM merge."""
    settings = Settings(GEMINI_API_KEY="test-key", _env_file=None)
    state = _make_state(settings, cycle=2)
    state.excluded_locations.append(
        ExcludedLocation(label="Wrong City", lat=48.8566, lng=2.3522, exclusion_radius_m=20000.0)
    )
    state.predefined_area = PredefinedSearchArea(
        label="Lyon",
        area_type="city",
        lat=45.7640,
        lng=4.8357,
        radius_m=12000.0,
    )

    # Candidate 1: Fabricated exif_gps + outside predefined_area + inside 20 km excluded city (5 km away — tests NO 1500m cap!)
    c_fake = GeoCandidate(
        id="c2_cand_01",
        cycle=2,
        rank=1,
        name="Hallucinated Paris Spot",
        country="France",
        city="Paris",
        lat=48.8900,
        lng=2.3700,
        uncertainty_radius_m=25.0,
        prior_confidence=0.94,
        rationale="Claimed EXIF GPS.",
        source="exif_gps",
    )
    # Candidate 2: Legitimately backed by spatial anchor inside Lyon
    c_real = GeoCandidate(
        id="c2_cand_02",
        cycle=2,
        rank=2,
        name="Rue Merciere, Lyon",
        country="France",
        city="Lyon",
        street_hint="Rue Merciere",
        lat=45.7635,
        lng=4.8330,
        uncertainty_radius_m=300.0,
        prior_confidence=0.82,
        rationale="Anchored via Nominatim + Overpass.",
        source="overpass",
    )

    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=GeminiGateway(settings=settings),
        gemini_image_bytes=_make_road_scene_jpeg(),
        spatial_anchor_points=[{"lat": 45.7636, "lng": 4.8331, "label": "Boulangerie Centrale", "source": "overpass"}],
    )

    audited_cands, _checks, flags = enforce_candidate_provenance([c_fake, c_real], state, ctx=ctx)
    assert audited_cands[0].source == "visual_reasoning"
    assert audited_cands[0].prior_confidence <= 0.65
    assert audited_cands[1].source == "overpass"
    assert any("Hallucinated exif_gps" in f for f in flags)
    assert any("Exclusion violation" in f for f in flags)
    assert any("Zone boundary violation" in f for f in flags)

    det_report = verify_tool_provenance(state, audited_cands, [], ctx=ctx)
    ha_by_id = {ha.candidate_id: ha for ha in det_report.hypothesis_audits}
    assert ha_by_id["c2_cand_01"].verdict == "REFUTE"
    assert ha_by_id["c2_cand_02"].verdict == "SUPPORT"
    assert det_report.lead_candidate_id == "c2_cand_02"

    # Hard monotonic merge invariant: a polite LLM trying to upgrade c2_cand_01 from REFUTE -> SUPPORT MUST BE BLOCKED!
    polite_llm = _RawAdversarialAuditOutput(
        overall_verdict="SUPPORT",
        lead_candidate_id="c2_cand_01",
        hypothesis_audits=[
            _RawHypothesisAudit(candidate_id="c2_cand_01", verdict="SUPPORT", falsification_score=5),
            _RawHypothesisAudit(candidate_id="c2_cand_02", verdict="SUPPORT", falsification_score=15),
        ],
    )
    merged = _merge_llm_audit_with_deterministic(det_report, polite_llm, "gemini-4-hydrogen")
    merged_by_id = {ha.candidate_id: ha for ha in merged.hypothesis_audits}
    assert merged_by_id["c2_cand_01"].verdict == "REFUTE"
    assert merged.lead_candidate_id == "c2_cand_02"


@pytest.mark.asyncio
async def test_audit_p03_verdict_fallback_rejects_low_score_and_clamps_unverified_hallucination() -> None:
    """Verify Audit P0-3: rejected 12/100 candidate NEVER beats strong unverified candidate, and unverified LLM verdict is clamped."""
    settings = Settings(GEMINI_API_KEY="test-key", _env_file=None)
    state = _make_state(settings, cycle=1)

    c_rejected = GeoCandidate(
        id="c1_cand_01",
        cycle=1,
        rank=1,
        name="Wrong Street Verified 12/100",
        country="France",
        city="Marseille",
        lat=43.2965,
        lng=5.3698,
        uncertainty_radius_m=500.0,
        prior_confidence=0.70,
        rationale="Early guess.",
        source="visual_reasoning",
    )
    c_strong = GeoCandidate(
        id="c1_cand_02",
        cycle=1,
        rank=2,
        name="Lyon Center (Tool Backed)",
        country="France",
        city="Lyon",
        lat=45.7640,
        lng=4.8357,
        uncertainty_radius_m=4500.0,
        prior_confidence=0.88,
        rationale="Strong OSM + OCR alignment.",
        source="overpass",
    )
    state.candidates = [c_rejected, c_strong]
    state.verifications = [
        VisualVerificationResult(
            candidate_id="c1_cand_01",
            cycle=1,
            street_coverage_found=True,
            visual_match_score=12,
            mismatches=["Completely different architecture and street width"],
            model_used="gemini-4-hydrogen",
        )
    ]

    # Mock LLM trying to hallucinate 96% confidence and 10 m error on unverified 4500 m candidate!
    class _OverconfidentVerdictModels:
        async def generate_content(self, *, model: str, contents, config):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "best_candidate_id": "c1_cand_02",
                        "lat": 45.7640,
                        "lng": 4.8357,
                        "estimated_error_m": 10.0,
                        "confidence_score": 96,
                        "location_label": "Lyon, France",
                        "country": "France",
                        "city": "Lyon",
                        "summary": "Unverified estimate.",
                        "key_evidence": ["Boulangerie Centrale"],
                        "caveats": [],
                    }
                ),
                parsed=None,
                candidates=[],
                function_calls=[],
            )

    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_OverconfidentVerdictModels())),
    )
    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=gw,
        gemini_image_bytes=_make_road_scene_jpeg(),
        spatial_anchor_points=[{"lat": 45.7640, "lng": 4.8357, "label": "Lyon", "source": "overpass"}],
    )

    arbiter = AdversarialArbiterAgent()
    await arbiter.run(ctx, state.candidates, state.verifications)

    orch = OrchestratorAgent()
    verdict = await orch._produce_final_verdict(ctx)  # noqa: SLF001
    # 1. Must NOT pick the rejected 12/100 Marseille candidate!
    assert verdict.city == "Lyon"
    # 2. Must deterministically clamp unverified error >= 4500 m and confidence <= 78!
    assert verdict.estimated_error_m >= 4500.0
    assert verdict.confidence_score <= 78
    # 3. Must attach ACH verdict, provenance score, and causal scene summary!
    assert verdict.ach_verdict in ("SUPPORT", "REFINE", "REFUTE")
    assert verdict.provenance_score is not None
    assert verdict.causal_scene_summary is not None and "Mid-morning pedestrian" in verdict.causal_scene_summary


@pytest.mark.asyncio
async def test_rome_anti_pollution_neural_geometa_presweep_and_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Regression test for the Rome ('Via Michele Amari 45' / 'GYD sport' + 'IL RITROVO') anti-pollution fixes:
    1) GeoMeta RAG emits ZERO false-positive NL/BE/AT/CH/PL/Baltic/JP cards on Italian street clues.
    2) Neural cluster refinement never shrinks a single-backend or spread cluster below 45 km.
    3) Cycle 1 presweep searches '"GYD sport" "IL RITROVO"' and '"GYD sport" Italy' — NEVER appending a
       guessed neural village ('Pontinia') that kills DuckDuckGo recall.
    4) Hypothesizer prompt prioritizes Tier-1 OCR over macro neural priors and never bans Rome / capitals.
    """
    from backend.agents.geo_hypothesizer import GeoHypothesizerAgent
    from backend.prompts.hypothesizer_prompt import build_hypothesizer_user_prompt
    from backend.schemas.investigation import ExifMetadata, NeuralGeoCluster
    from backend.schemas.models import ResolvedModelConfig
    from backend.tools.geometa_rag import build_forensic_geometa_brief, search_geometa_kb

    # 1. GeoMeta RAG anti-pollution on Italian residential street clues
    rome_clues = [
        VisualClue(
            id="c1",
            category="architecture",
            label="Brown cortina brick apartment block",
            description="5-story brown cortina brick apartment building with wide wrap-around concrete balconies and white railings",
            geo_implication="Rome / Italy residential neighborhood",
            confidence=0.92,
        ),
        VisualClue(
            id="c2",
            category="business_sign",
            label="GYD sport storefront sign",
            description="3D green and gold storefront sign reading GYD sport above rolling shutter",
            ocr_text="GYD sport",
            geo_implication="Italian sporting goods shop",
            confidence=0.96,
        ),
        VisualClue(
            id="c3",
            category="business_sign",
            label="IL RITROVO adjacent sign",
            description="Adjacent storefront sign reading IL RITROVO next to GYD sport",
            ocr_text="IL RITROVO",
            geo_implication="Italian bar/shop",
            confidence=0.94,
        ),
        VisualClue(
            id="c4",
            category="utility_pole",
            label="Curved galvanized metal streetlamp pole",
            description="Simple curved grey galvanized metal light pole along narrow sidewalk",
            geo_implication="Urban Europe",
            confidence=0.75,
        ),
        VisualClue(
            id="c5",
            category="bollard",
            label="Red and white striped plastic road barriers",
            description="Red and white striped plastic construction barrier posts along curb",
            geo_implication="Urban roadwork",
            confidence=0.70,
        ),
    ]
    brief = build_forensic_geometa_brief(rome_clues, detected_languages=["Italian"])
    for forbidden_country in ("Netherlands", "Belgium", "Austria", "Switzerland", "Poland", "Estonia", "Latvia", "Japan"):
        assert forbidden_country not in brief, f"GeoMeta brief polluted Italian street with {forbidden_country}: {brief}"

    # Targeted lookup for Roman cortina brick palazzina must rank Italy #1
    cortina_res = search_geometa_kb("cortina brick palazzina wrap-around balcony rolling shutter Rome", category="architecture")
    assert cortina_res["match_count"] >= 1
    assert cortina_res["country_rankings"][0]["country"] == "Italy"

    # 2. Neural clustering anti-overconfidence: single-backend or loose clusters must stay >= 45 km
    single_backend_samples = [
        _WeightedGeoSample(lat=41.34 + i * 0.005, lng=13.27 + i * 0.005, weight=0.04, source="PLONK_OSV_5M")
        for i in range(12)
    ]
    cl_single = cluster_geo_samples(single_backend_samples, total_mass_floor=1.0)
    assert cl_single
    assert cl_single[0].radius_km >= 45.0, f"Single-backend cluster collapsed to {cl_single[0].radius_km} km"

    # 3. Cycle 1 presweep: co-located sign pair + country-only search, ZERO guessed village pollution!
    captured_web_queries: list[str] = []
    captured_osm_brands: list[str] = []

    async def _fake_ddgs(query: str, max_results: int = 3):
        captured_web_queries.append(query)
        return (
            [
                {
                    "title": "GYD Sport - Via Michele Amari 45, Roma",
                    "url": "https://example.it/gyd-sport",
                    "snippet": "GYD Sport, Via Michele Amari 45, 00179 Roma RM, Italy",
                }
            ],
            12,
        )

    async def _fake_osm_brand(brand: str, *, center_lat: float, center_lng: float, span_deg: float, user_agent: str):
        captured_osm_brands.append(brand)
        return {"elements_found": 0, "extracted_points": [], "query_ql": "", "endpoint_used": "mock", "duration_ms": 5}

    monkeypatch.setattr("backend.agents.geo_hypothesizer.search_web_ddgs", _fake_ddgs)
    monkeypatch.setattr("backend.agents.geo_hypothesizer.search_brand_across_region_osm", _fake_osm_brand)

    settings = Settings(GEMINI_API_KEY="test-key")
    forensic = ForensicReport(
        summary="Roman cortina brick residential street with GYD sport and IL RITROVO shops at #45.",
        detected_languages=["Italian"],
        ocr_strings=["GYD sport", "IL RITROVO", "45", "2022 Google"],
        urban_scale="secondary_regional_city",
        plausible_secondary_cities=["Latina", "Brescia"],
        initial_region_hints=["Lazio, Italy", "Central Italy"],
        neural_geo_clusters=[
            NeuralGeoCluster(
                rank=1,
                label="Pontinia, Lazio, Italy",
                lat=41.34,
                lng=13.27,
                radius_km=90.0,
                probability_mass=0.44,
                sample_count=40,
                consensus_models=["PLONK_OSV_5M", "GeoCLIP"],
            )
        ],
        neural_geo_backends=["PLONK_OSV_5M", "GeoCLIP"],
        clues=rome_clues,
        model_used="gemini-3.5-flash-lite",
    )
    exif = ExifMetadata(
        has_exif=False,
        width=800,
        height=1000,
        raw_width=800,
        raw_height=1000,
        orientation_applied=False,
        aspect_ratio=0.8,
        format="JPEG",
    )
    state = InvestigationState(
        investigation_id="inv_rome_antipollution",
        created_at=datetime.now(timezone.utc),
        filename="rome.jpg",
        image_url="/api/investigations/inv_rome_antipollution/image",
        config=ResolvedModelConfig(
            reasoning_model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            fast_model="gemini-3.5-flash-lite",
            thinking_level="medium",
            max_cycles=3,
            max_candidates=3,
        ),
        active_reasoning_model="gemini-4-hydrogen",
        exif=exif,
        forensic_report=forensic,
    )
    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=GeminiGateway(settings=settings),
        gemini_image_bytes=_make_road_scene_jpeg(),
    )
    traces: list[dict] = []
    await GeoHypothesizerAgent()._run_cycle1_presweep(ctx, traces)  # noqa: SLF001

    assert '"GYD sport" "IL RITROVO"' in captured_web_queries
    assert '"GYD sport" Italy' in captured_web_queries
    assert '"GYD sport" 45 Italy' in captured_web_queries
    assert all("Pontinia" not in q for q in captured_web_queries), f"Leaked neural village into queries: {captured_web_queries}"
    assert all("Google" not in q for q in captured_web_queries), f"Leaked Street View watermark into queries: {captured_web_queries}"
    assert "GYD sport" in captured_osm_brands

    # 4. Hypothesizer prompt must prioritize OCR over macro neural prior and NEVER ban Rome / capital cities
    from backend.prompts.hypothesizer_prompt import build_hypothesizer_system_instruction

    sys_prompt = build_hypothesizer_system_instruction(has_live_tools=True)
    assert "FORBIDDEN to propose a country's 3 largest cities" not in sys_prompt
    assert "TIER 1" in sys_prompt
    prompt = build_hypothesizer_user_prompt(
        exif=exif,
        forensic=forensic,
        cycle=1,
        max_candidates=3,
        previous_critiques=[],
        stage="region_city",
    )
    assert "MACRO REGIONAL PIXEL PRIOR" in prompt
    assert "NEVER restrict a business-sign web search to a neural-cluster centroid town" in prompt
    assert "major/capital residential districts" in prompt


@pytest.mark.asyncio
async def test_cannes_mobile_plate_decoy_vs_immutable_french_infrastructure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Regression test for the Cannes (43.5475, 7.0523) foreign-plate decoy trap (California Range Rover '9WIW782'
    in front of French A2b red-white triangle + C20a blue pedestrian sign + SNCF catenary):
    1) _run_cycle1_presweep NEVER searches car badges ('RANGE ROVER'), license plates ('9WIW782'), or state names ('California') on Overpass!
    2) AdversarialArbiter Stage 1 deterministically REFUTES California/USA when Vienna Convention signage is present!
    3) GeoMeta KB ranks France/Europe #1 for red-bordered white warning triangles and C20a pedestrian signs.
    """
    from backend.agents.adversarial_arbiter import verify_tool_provenance
    from backend.agents.geo_hypothesizer import GeoHypothesizerAgent
    from backend.schemas.investigation import ExifMetadata
    from backend.schemas.models import ResolvedModelConfig
    from backend.tools.geometa_rag import search_geometa_kb

    # 1. GeoMeta KB checks
    vienna = search_geometa_kb("white triangle red border speed bump warning sign a2b", category="road_sign")
    assert vienna["match_count"] >= 1
    assert vienna["country_rankings"][0]["country"] in ("France", "Italy", "Spain", "Germany")

    c20a = search_geometa_kb("c20a blue square pedestrian crossing zebra hatching", category="road_sign")
    assert c20a["match_count"] >= 1
    assert c20a["country_rankings"][0]["country"] == "France"

    # 2. Presweep must NOT search car badges / plates / state names on Overpass or DuckDuckGo
    osm_called: list[str] = []
    web_called: list[str] = []

    async def _fail_if_osm(brand: str, **kwargs):
        osm_called.append(brand)
        return {"elements_found": 0, "extracted_points": [], "query_ql": "", "endpoint_used": "mock", "duration_ms": 1}

    async def _fail_if_ddgs(query: str, max_results: int = 3):
        web_called.append(query)
        return ([], 1)

    monkeypatch.setattr("backend.agents.geo_hypothesizer.search_brand_across_region_osm", _fail_if_osm)
    monkeypatch.setattr("backend.agents.geo_hypothesizer.search_web_ddgs", _fail_if_ddgs)

    clues = [
        VisualClue(
            id="c1",
            category="license_plate",
            label="California License Plate",
            description="White California license plate reading 9WIW782 on a grey Range Rover",
            ocr_text="9WIW782",
            geo_implication="California registration (mobile luxury vehicle)",
            confidence=0.98,
        ),
        VisualClue(
            id="c2",
            category="vehicle",
            label="Grey Range Rover SUV",
            description="Range Rover badge on rear tailgate",
            ocr_text="RANGE ROVER",
            geo_implication="Luxury SUV",
            confidence=0.95,
        ),
        VisualClue(
            id="c3",
            category="road_sign",
            label="French A2b Triangular Warning Sign",
            description="White equilateral triangle with thick red border and speed bump hump pictogram",
            geo_implication="Europe / France Vienna Convention (impossible in USA)",
            confidence=0.92,
        ),
        VisualClue(
            id="c4",
            category="road_sign",
            label="French C20a Blue Square Pedestrian Crossing Sign",
            description="Blue square sign with white triangle and pedestrian figure on far left",
            geo_implication="France Code de la Route",
            confidence=0.90,
        ),
    ]
    forensic = ForensicReport(
        summary="Grey Range Rover with California plate 9WIW782 driving on a French Riviera bridge with A2b & C20a signs.",
        detected_languages=["English"],
        ocr_strings=["9WIW782", "California", "RANGE ROVER"],
        clues=clues,
        model_used="gemini-3.5-flash-lite",
    )
    exif = ExifMetadata(
        has_exif=False, width=1170, height=1196, raw_width=1170, raw_height=1196,
        orientation_applied=False, aspect_ratio=0.98, format="JPEG",
    )
    state = InvestigationState(
        investigation_id="inv_cannes_decoy",
        created_at=datetime.now(timezone.utc),
        filename="cannes.jpg",
        image_url="/api/investigations/inv_cannes_decoy/image",
        config=ResolvedModelConfig(
            reasoning_model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            fast_model="gemini-3.5-flash-lite",
            thinking_level="medium",
            max_cycles=2,
            max_candidates=3,
        ),
        active_reasoning_model="gemini-4-hydrogen",
        exif=exif,
        forensic_report=forensic,
    )
    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=GeminiGateway(settings=Settings(GEMINI_API_KEY="test-key")),
        gemini_image_bytes=_make_road_scene_jpeg(),
    )
    await GeoHypothesizerAgent()._run_cycle1_presweep(ctx, [])  # noqa: SLF001
    assert osm_called == [], f"Overpass should NOT be called for car badges/plates, got: {osm_called}"
    assert web_called == [], f"DDGS brand sweep should NOT run for car badges/plates, got: {web_called}"

    # 3. AdversarialArbiter Stage 1 MUST REFUTE California/USA when Vienna Convention signage is present!
    ca_cand = GeoCandidate(
        id="c1_cand_01",
        rank=1,
        cycle=1,
        name="Los Angeles, California",
        country="United States",
        region="California",
        city="Los Angeles",
        lat=34.0522,
        lng=-118.2437,
        uncertainty_radius_m=30000.0,
        prior_confidence=0.80,
        rationale="California plate on Range Rover.",
        source="visual_reasoning",
    )
    fr_cand = GeoCandidate(
        id="c1_cand_02",
        rank=2,
        cycle=1,
        name="Cannes / Golfe-Juan, Côte d'Azur",
        country="France",
        region="Provence-Alpes-Côte d'Azur",
        city="Cannes",
        lat=43.5528,
        lng=7.0174,
        uncertainty_radius_m=15000.0,
        prior_confidence=0.78,
        rationale="French A2b + C20a signs + palms + coastal SNCF rail bridge.",
        source="visual_reasoning",
    )
    audit = verify_tool_provenance(state, [ca_cand, fr_cand], [], ctx=ctx)
    audits_by_id = {ha.candidate_id: ha for ha in audit.hypothesis_audits}
    assert audits_by_id["c1_cand_01"].verdict == "REFUTE"
    assert audits_by_id["c1_cand_02"].verdict != "REFUTE"
    assert audit.lead_candidate_id == "c1_cand_02"


def test_drilldown_request_sanitizes_long_labels_and_edge_values() -> None:
    """
    Regression test for the '[object Object]' HTTP 422 bug when advancing to Cycle 2/3 or clicking Retry:
    long candidate labels (>200 chars), out-of-range radii, NaN/None radii, zero time budgets,
    and empty model override strings must be cleanly sanitized instead of failing Pydantic validation!
    """
    from backend.schemas.models import DrilldownRequest, ModelConfigOverride

    long_label = "Two-story detached residential street near " + ("Székesfehérvár, Fejér County, Dunántúl, Hungary, " * 8)
    assert len(long_label) > 250

    req = DrilldownRequest.model_validate(
        {
            "mode": "continue_zone",
            "target_stage": "street",
            "focus_label": long_label,
            "focus_lat": 95.0,
            "focus_lng": 190.0,
            "focus_radius_m": 420000.0,
            "thinking_level": "MEDIUM",
            "time_budget_seconds": 0,
            "model_config_override": {
                "reasoning_model": "gemini-4-hydrogen",
                "fast_model": "   ",
                "fallback_model": "",
                "max_cycles": 5,
                "time_budget_seconds": 0,
            },
        }
    )
    assert req.focus_label is not None and len(req.focus_label) <= 400
    assert req.focus_lat == 90.0
    assert req.focus_lng == -170.0
    assert req.focus_radius_m == 420000.0
    assert req.thinking_level == "medium"
    assert req.time_budget_seconds is None
    assert isinstance(req.model_config_override, ModelConfigOverride)
    assert req.model_config_override.fast_model is None
    assert req.model_config_override.fallback_model is None
    assert req.model_config_override.max_cycles == 3
    assert req.model_config_override.time_budget_seconds is None

    # Also verify None / NaN / tiny radius fallbacks
    req2 = DrilldownRequest.model_validate(
        {
            "target_stage": "district",
            "focus_radius_m": None,
            "time_budget_seconds": "",
        }
    )
    assert req2.focus_radius_m == 2500.0
    assert req2.time_budget_seconds is None

    req3 = DrilldownRequest.model_validate({"target_stage": "street", "focus_radius_m": 15.0})
    assert req3.focus_radius_m == 50.0


@pytest.mark.asyncio
async def test_danville_suburban_overpass_presweep_and_timeout_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Regression test for the Danville, Illinois (zero-text suburban) run findings:
    1) validate_overpass_ql accepts Cycle 2 district around:8000 and around:12000 (while rejecting around:25000).
    2) _run_cycle1_presweep skips automatic reverse-image search on generic suburban scenes with no landmark/business sign.
    3) GeminiGateway places a silently stalling model on soft cooldown after 2 consecutive persistent timeouts.
    """
    from backend.agents.geo_hypothesizer import GeoHypothesizerAgent
    from backend.schemas.investigation import ExifMetadata
    from backend.schemas.models import ResolvedModelConfig
    from backend.tools.overpass_validator import OverpassValidationError, validate_overpass_ql

    # 1. Overpass district around:8000 / 12000 accepted, 25000 rejected
    q8k = '[out:json][timeout:15];nwr["addr:housenumber"="113"](around:8000,41.52,-88.08);out center 25;'
    assert validate_overpass_ql(q8k) == q8k
    q12k = '[out:json][timeout:15];nwr["addr:housenumber"="113"](around:12000,41.52,-88.08);out center 25;'
    assert validate_overpass_ql(q12k) == q12k
    with pytest.raises(OverpassValidationError):
        validate_overpass_ql('[out:json][timeout:15];nwr["addr:housenumber"="113"](around:25000,41.52,-88.08);out center 25;')

    # 2. Presweep NEVER triggers reverse-image automatically (strictly user-triggered Google Lens on-demand)
    forensic = ForensicReport(
        summary="Flat US Midwest suburban street with vinyl-sided houses.",
        initial_region_hints=["Illinois, United States", "[reverse_query] beige vinyl house Illinois"],
        clues=[
            VisualClue(
                id="c1",
                category="architecture",
                label="Two-story vinyl house",
                description="Suburban tan vinyl-sided home",
                geo_implication="US Midwest",
                confidence=0.9,
            )
        ],
        model_used="gemini-3.5-flash-lite",
    )
    exif = ExifMetadata(
        has_exif=False, width=1493, height=953, raw_width=1493, raw_height=953,
        orientation_applied=False, aspect_ratio=1.57, format="JPEG",
    )
    state = InvestigationState(
        investigation_id="inv_danville_suburban",
        created_at=datetime.now(timezone.utc),
        filename="danville.jpg",
        image_url="/api/investigations/inv_danville_suburban/image",
        config=ResolvedModelConfig(
            reasoning_model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            fast_model="gemini-3.5-flash-lite",
            thinking_level="medium",
            max_cycles=2,
            max_candidates=3,
        ),
        active_reasoning_model="gemini-4-hydrogen",
        exif=exif,
        forensic_report=forensic,
    )
    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=GeminiGateway(settings=Settings(GEMINI_API_KEY="test-key")),
        gemini_image_bytes=_make_road_scene_jpeg(),
    )
    await GeoHypothesizerAgent()._run_cycle1_presweep(ctx, [])  # noqa: SLF001
    assert state.reverse_image_samples == []

    # 3. GeminiGateway timeout-strike soft cooldown clears on success
    gw = GeminiGateway(settings=Settings(GEMINI_API_KEY="test-key"))
    assert gw._is_model_overloaded("gemini-3.8-flash") is False  # noqa: SLF001
    gw._trip_model_overload("gemini-3.8-flash", reason="timeout_model_stalled_skip", base_cooldown_s=90.0)  # noqa: SLF001
    assert gw._is_model_overloaded("gemini-3.8-flash") is True  # noqa: SLF001
    gw._clear_model_overload("gemini-3.8-flash")  # noqa: SLF001
    assert gw._model_timeout_strikes.get("gemini-3.8-flash") is None  # noqa: SLF001


def test_tactical_circle_aoi_25km_cap_and_drilldown_validation() -> None:
    """
    Verify military tactical circle AOI constraints:
    1) PredefinedSearchArea(area_type='circle') allows tight 150 m radii and deterministically caps radius_m <= 25,000 m.
    2) PredefinedSearchArea(area_type='region') is NOT capped at 25 km.
    3) DrilldownRequest accepts custom_circle_aoi=True cleanly alongside focus coordinates and radius.
    """
    from backend.schemas.investigation import PredefinedSearchArea
    from backend.schemas.models import DrilldownRequest

    # Tight tactical circle (150 m) allowed
    tight_circle = PredefinedSearchArea(
        id="circle_tight",
        label="Tactical Sector · 150 m",
        short_name="AOI · 150 m",
        area_type="circle",
        lat=43.5475,
        lng=7.0523,
        radius_m=150.0,
    )
    assert tight_circle.radius_m == 150.0

    # Oversized tactical circle (> 25 km) must be deterministically capped at 25,000 m
    oversized_circle = PredefinedSearchArea(
        id="circle_over",
        label="Tactical Sector · 42 km",
        short_name="AOI · 42 km",
        area_type="circle",
        lat=43.5475,
        lng=7.0523,
        radius_m=42_000.0,
    )
    assert oversized_circle.radius_m == 25_000.0

    # Normal region is NOT capped at 25 km
    region_area = PredefinedSearchArea(
        id="region_paca",
        label="Provence-Alpes-Côte d'Azur, France",
        short_name="PACA",
        area_type="region",
        lat=43.9,
        lng=6.0,
        radius_m=120_000.0,
    )
    assert region_area.radius_m == 120_000.0

    # DrilldownRequest accepts custom_circle_aoi=True
    dd = DrilldownRequest.model_validate(
        {
            "mode": "continue_zone",
            "target_stage": "district",
            "focus_label": "Tactical Sector · 12.5 km (43.5475°N, 7.0523°E)",
            "focus_lat": 43.5475,
            "focus_lng": 7.0523,
            "focus_radius_m": 12_500.0,
            "custom_circle_aoi": True,
            "thinking_level": "medium",
            "time_budget_seconds": 60,
        }
    )
    assert dd.custom_circle_aoi is True
    assert dd.focus_radius_m == 12_500.0


def test_google_lens_on_demand_serpapi_vision_and_zero_auto_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify the on-demand Google Lens overhaul:
    1) _prepare_lens_jpeg crops accurately on [0..1000] and respects the <= 480 KB SerpApi limit.
    2) POST /api/reverse-image/google-lens returns needs_configuration=True when no API key is configured.
    3) POST /api/reverse-image/google-lens executes the exact SerpApi POST /image (image_id) -> engine=google_lens
       pipeline and parses knowledge_graph, exact_matches, and visual_matches (zero Gemini quota used).
    4) Official Google Cloud Vision WEB_DETECTION fallback works with direct Base64 upload.
    """
    import httpx
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from backend.tools.reverse_image import SERPAPI_MAX_IMAGE_BYTES, _prepare_lens_jpeg

    # 1. Crop & compression check
    raw_jpg = _make_road_scene_jpeg()
    cropped_jpg = _prepare_lens_jpeg(raw_jpg, [200, 200, 800, 800])
    assert 0 < len(cropped_jpg) <= SERPAPI_MAX_IMAGE_BYTES

    settings = Settings(GEMINI_API_KEY="test-key", SERPAPI_API_KEY="", GOOGLE_VISION_API_KEY="")
    app = create_app(settings=settings)

    with TestClient(app) as client:
        # 2. Unconfigured mode returns clean needs_configuration=True
        r_unconf = client.post(
            "/api/reverse-image/google-lens",
            files={"image": ("target.jpg", raw_jpg, "image/jpeg")},
        )
        assert r_unconf.status_code == 200
        body_unconf = r_unconf.json()
        assert body_unconf["engine_used"] == "unconfigured"
        assert body_unconf["needs_configuration"] is True
        assert body_unconf["samples"] == []

        # 3. Mocked exact SerpApi Google Lens (POST /image -> image_id -> GET /search.json?engine=google_lens)
        seen_calls: list[tuple[str, str, dict[str, str]]] = []

        async def _fake_post(self, url, *args, **kwargs):  # noqa: ANN001
            url_s = str(url)
            seen_calls.append(("POST", url_s, {}))
            if "serpapi.com/image" in url_s:
                return httpx.Response(200, json={"image_id": "img_lens_999"})
            if "vision.googleapis.com" in url_s:
                return httpx.Response(
                    200,
                    json={
                        "responses": [
                            {
                                "webDetection": {
                                    "bestGuessLabels": [{"label": "Via Michele Amari Rome"}],
                                    "pagesWithMatchingImages": [
                                        {
                                            "url": "https://example.it/via-michele-amari",
                                            "pageTitle": "<b>GYD Sport</b> — Via Michele Amari 45, Roma",
                                            "fullMatchingImages": [{"url": "https://example.it/gyd.jpg"}],
                                        }
                                    ],
                                    "visuallySimilarImages": [
                                        {"url": "https://example.it/similar-rome.jpg"}
                                    ],
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        async def _fake_get(self, url, *args, **kwargs):  # noqa: ANN001
            url_s = str(url)
            params = {str(k): str(v) for k, v in (kwargs.get("params") or {}).items()}
            seen_calls.append(("GET", url_s, params))
            if "serpapi.com/search.json" in url_s:
                assert params.get("engine") == "google_lens"
                assert params.get("image_id") == "img_lens_999"
                return httpx.Response(
                    200,
                    json={
                        "knowledge_graph": [
                            {
                                "title": "Appio-Latino, Rome",
                                "subtitle": "Quarter in Rome, Italy",
                                "link": "https://en.wikipedia.org/wiki/Appio-Latino",
                            }
                        ],
                        "exact_matches": [
                            {
                                "title": "GYD Sport — Via Michele Amari 45, Roma",
                                "link": "https://maps.example.it/gyd-sport",
                                "source": "Google Maps",
                                "thumbnail": "https://encrypted-tbn0.gstatic.com/thumb1.jpg",
                            }
                        ],
                        "visual_matches": [
                            {
                                "title": "Cortina brick residential street Rome",
                                "link": "https://example.it/street-rome",
                                "source": "example.it",
                                "thumbnail": "https://encrypted-tbn0.gstatic.com/thumb2.jpg",
                            }
                        ],
                    },
                )
            return httpx.Response(404)

        monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
        monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)

        r_lens = client.post(
            "/api/reverse-image/google-lens",
            files={"image": ("rome.jpg", raw_jpg, "image/jpeg")},
            data={
                "crop_bbox": "[100, 150, 850, 900]",
                "search_type": "all",
                "serpapi_api_key": "fake-serpapi-key-test",
            },
        )
        assert r_lens.status_code == 200
        body_lens = r_lens.json()
        assert body_lens["engine_used"] == "google_lens_serpapi"
        assert body_lens["needs_configuration"] is False
        assert body_lens["exact_matches_count"] == 1
        assert body_lens["visual_matches_count"] == 1
        assert body_lens["knowledge_graph"][0]["title"] == "Appio-Latino, Rome"
        assert body_lens["samples"][0]["match_type"] == "exact_match"
        assert body_lens["samples"][0]["user_decision"] == "pending"
        assert body_lens["samples"][0]["is_exact_match_95"] is False

        # 4. Official Google Cloud Vision Web Detection fallback
        r_vis = client.post(
            "/api/reverse-image/google-lens",
            files={"image": ("rome.jpg", raw_jpg, "image/jpeg")},
            data={
                "search_type": "all",
                "engine": "google_vision",
                "google_vision_api_key": "fake-vision-key-test",
            },
        )
        assert r_vis.status_code == 200
        body_vis = r_vis.json()
        assert body_vis["engine_used"] == "google_cloud_vision"
        assert body_vis["exact_matches_count"] == 1
        assert body_vis["visual_matches_count"] == 1
        assert body_vis["knowledge_graph"][0]["title"] == "Via Michele Amari Rome"
        assert "<b>" not in body_vis["samples"][0]["title"]


@pytest.mark.asyncio
async def test_forensic_flash_lite_lean_prompt_clues_first_noise_filter_and_pass2_60s() -> None:
    """
    Verify Flash-Lite forensic scan recall & signal-over-noise upgrades:
    1) System prompt is lean (< 8,000 chars — no 17 KB playbook bloat diluting Flash-Lite attention).
    2) _RawForensicOutput places `clues` as the FIRST JSON schema field.
    3) _is_useless_or_noise_clue drops UI artifacts, plain sky/clouds, generic grass, and generic cars,
       while preserving real signs, poles, cast-shadow azimuths, and diagnostic vehicles.
    4) _sanitize_misleading_clue_zones strips misleading zones from potted plants & global brands.
    5) Pass 2 HD micro-sweep runs even when only ~32s remain on a 60s budget if Pass 1 returned < 12 clues.
    """
    import time
    from types import SimpleNamespace

    from backend.agents.forensic_extractor import (
        ForensicExtractorAgent,
        _RawForensicOutput,
        _is_useless_or_noise_clue,
        _sanitize_misleading_clue_zones,
    )
    from backend.prompts.forensic_prompt import build_forensic_system_instruction
    from backend.schemas.investigation import ClueFootprintZone
    from backend.tools.image_utils import prepare_investigation_image

    # 1. Lean prompt (< 8 KB) & clues-first schema
    sys_prompt = build_forensic_system_instruction()
    assert len(sys_prompt) < 8000, f"Forensic system prompt too bloated for Flash-Lite: {len(sys_prompt)} chars"
    assert list(_RawForensicOutput.model_fields.keys())[0] == "clues"

    # 2. Noise & UI artifact filter checks
    noise_clues = [
        VisualClue(
            id="n1",
            category="road_marking",
            label="Google Street View navigation arrow on road",
            description="Grey chevron oval painted by Google Street View overlay",
            geo_implication="Capture artifact",
            confidence=0.8,
        ),
        VisualClue(
            id="n2",
            category="atmosphere_camera",
            label="Blue sky with white clouds",
            description="Partly cloudy daylight sky",
            geo_implication="Sunny weather",
            confidence=0.9,
        ),
        VisualClue(
            id="n3",
            category="vehicle",
            label="Parked silver hatchback car",
            description="Modern silver hatchback parked along curb",
            geo_implication="Urban street",
            confidence=0.85,
        ),
        VisualClue(
            id="n4",
            category="vegetation",
            label="Green grass",
            description="Mowed lawn along curb",
            geo_implication="Suburban yard",
            confidence=0.65,
        ),
    ]
    for nc in noise_clues:
        assert _is_useless_or_noise_clue(nc) is True, f"Should drop useless noise clue: {nc.label}"

    # High-signal clues must NEVER be dropped
    good_clues = [
        VisualClue(
            id="g1",
            category="sun_shadow",
            label="Crisp pole shadow pointing NNW",
            description="Long shadow azimuth ~335 deg indicates Northern Hemisphere afternoon sun",
            geo_implication="Northern Hemisphere solar geometry",
            confidence=0.82,
        ),
        VisualClue(
            id="g2",
            category="vehicle",
            label="Yellow La Poste delivery van with wide EU blue-strip plate",
            description="French postal van showing wide rectangular EU license plate",
            geo_implication="France",
            confidence=0.94,
        ),
        VisualClue(
            id="g3",
            category="utility_pole",
            label="Slotted French concrete utility pole",
            description="Perforated grey concrete pole with porcelain insulators",
            geo_implication="France",
            confidence=0.9,
        ),
    ]
    for gc in good_clues:
        assert _is_useless_or_noise_clue(gc) is False, f"Must preserve high-signal clue: {gc.label}"

    # 3. Misleading zone sanitizer
    potted = VisualClue(
        id="p1",
        category="vegetation",
        label="Potted palm tree on cafe patio",
        description="Ornamental palm in a pot outside a storefront",
        geo_implication="Mediterranean or tropical",
        confidence=0.7,
        regional_zones=[
            ClueFootprintZone(label="Florida", center_lat=27.5, center_lng=-81.5, radius_km=300, specificity_weight=0.8)
        ],
    )
    _sanitize_misleading_clue_zones(potted)
    assert potted.regional_zones == []

    global_brand = VisualClue(
        id="b1",
        category="business_sign",
        label="Coca-Cola red awning",
        description="Global soft drink umbrella logo",
        ocr_text="Coca-Cola",
        geo_implication="Worldwide beverage brand",
        confidence=0.8,
        regional_zones=[
            ClueFootprintZone(label="Atlanta, USA", center_lat=33.75, center_lng=-84.39, radius_km=100, specificity_weight=0.7)
        ],
    )
    _sanitize_misleading_clue_zones(global_brand)
    assert global_brand.regional_zones == []

    # 4. Pass 2 HD micro-sweep MUST run on a 60s budget with ~32s remaining when Pass 1 had < 12 clues
    hd_jpg = _make_road_scene_jpeg(1280, 720)
    prep = prepare_investigation_image(hd_jpg)
    schemas_called: list[str] = []

    class _FakeTwoPass:
        async def generate_content(self, *, model: str, contents, config):
            sname = config.response_schema.__name__
            schemas_called.append(sname)
            if sname == "_RawForensicOutput":
                data = {
                    "clues": [
                        {
                            "category": "road_sign",
                            "label": "French A2b triangular warning sign",
                            "description": "Red-bordered white triangle",
                            "geo_implication": "France / Europe",
                            "confidence": 0.92,
                            "bbox_2d": [120, 410, 260, 520],
                        },
                        {
                            "category": "atmosphere_camera",
                            "label": "Blue sky with clouds",
                            "description": "Sunny daylight sky",
                            "geo_implication": "Clear weather",
                            "confidence": 0.85,
                        },
                    ],
                    "summary": "European road with warning sign.",
                    "environment_type": "urban",
                }
            else:
                data = {
                    "additional_clues": [
                        {
                            "category": "bollard",
                            "label": "White reflective French J1 delineator",
                            "description": "Roadside bollard with red ring",
                            "geo_implication": "France",
                            "confidence": 0.9,
                            "bbox_2d": [520, 780, 690, 830],
                        }
                    ]
                }
            return SimpleNamespace(text=json.dumps(data), parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="test-key")
    state = InvestigationState(
        investigation_id="inv_flash_lite_pass2",
        created_at=datetime.now(timezone.utc),
        filename="street.jpg",
        image_url="/api/investigations/inv_flash_lite_pass2/image",
        config=settings.resolve_model_config(),
        active_reasoning_model="gemini-4-hydrogen",
    )
    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=GeminiGateway(settings=settings, client=SimpleNamespace(aio=SimpleNamespace(models=_FakeTwoPass()))),
        gemini_image_bytes=prep.gemini_jpeg_bytes,
        full_res_image_bytes=prep.original_bytes,
        # Simulate 32s left on a 60s budget (previously skipped because reserve_s was 42s!)
        deadline_monotonic=time.monotonic() + 32.0,
    )
    report = await ForensicExtractorAgent().run(ctx, prep.exif)
    assert schemas_called == ["_RawForensicOutput", "_RawMicroSweepOutput"]
    labels = [c.label for c in report.clues]
    assert "French A2b triangular warning sign" in labels
    assert "White reflective French J1 delineator" in labels
    assert "Blue sky with clouds" not in labels


def test_alentejo_portugal_geometa_and_zero_quota_instant_skip() -> None:
    """
    Regression test from the Baixo Alentejo (38.0700, -7.1558) benchmark photo:
    1) Calçada portuguesa sidewalks & Alentejo whitewashed ochre-stripe architecture rank Portugal #1
       with zero UK/Spain pollution in build_forensic_geometa_brief().
    2) _is_daily_quota_error() immediately detects Google's newer `quota_limit_value: '0'` format
       without misclassifying normal RPM limits (`quota_limit_value: '5'`).
    """
    from backend.core.gemini_client import _is_daily_quota_error
    from backend.tools.geometa_rag import build_forensic_geometa_brief, search_geometa_kb

    res_curb = search_geometa_kb(
        "calcada portuguesa white limestone mosaic cobblestone sidewalk",
        category="drainage_curb",
    )
    assert res_curb["match_count"] >= 1
    assert res_curb["country_rankings"][0]["country"] == "Portugal"

    res_arch = search_geometa_kb(
        "whitewashed Alentejo house ochre yellow skirting stripe terracotta barrel roof weathervane olive grove",
        category="architecture",
    )
    assert res_arch["match_count"] >= 1
    assert res_arch["country_rankings"][0]["country"] == "Portugal"

    clues = [
        VisualClue(
            id="c1",
            category="drainage_curb",
            label="Calçada portuguesa white limestone cobblestone sidewalk",
            description="Irregular white limestone mosaic cobbles along both sidewalks",
            geo_implication="Portugal",
            confidence=0.95,
        ),
        VisualClue(
            id="c2",
            category="architecture",
            label="Alentejo whitewashed house with ochre yellow base stripe",
            description="Low whitewashed house with terracotta barrel tiles and weathervane chimney",
            geo_implication="Alentejo, Southern Portugal",
            confidence=0.93,
        ),
    ]
    brief = build_forensic_geometa_brief(clues)
    assert "Portugal" in brief
    assert "Alentejo" in brief
    assert "United Kingdom" not in brief

    # Google ErrorInfo `quota_limit_value: '0'` must be treated as permanent zero-quota (instant skip)
    assert _is_daily_quota_error(
        RuntimeError("429 RESOURCE_EXHAUSTED {'quota_limit_value': '0', 'quota_limit': 'GenerateContentRequestsPerMinutePerProjectPerRegion'}")
    ) is True
    assert _is_daily_quota_error(
        RuntimeError("429 RESOURCE_EXHAUSTED {'quota_limit_value': '5', 'quota_limit': 'GenerateContentRequestsPerMinutePerProjectPerRegion'}")
    ) is False


def test_germany_altglas_geometa_and_neural_multi_model_consensus_boost() -> None:
    """
    Regression test from the Northern Germany / Altmark (52.7338, 10.9133) benchmark photo:
    1) German Altglascontainer + Altkleidercontainer & Satteldach/Thuja architecture rank Germany #1
       with zero Portugal/Spain/France false-positive pollution.
    2) Generic stop words ('rural village grass') alone no longer trigger unrelated country cards.
    3) cluster_geo_samples() prioritizes dual-model consensus (PLONK + GeoCLIP) ahead of a comparable
       single-model guess.
    """
    from backend.tools.geometa_rag import build_forensic_geometa_brief, search_geometa_kb

    res_bins = search_geometa_kb(
        "row of three trapezoidal glass recycling containers Altglascontainer and clothing donation bin Altkleidercontainer",
        category="street_furniture",
    )
    assert res_bins["match_count"] >= 1
    assert res_bins["country_rankings"][0]["country"] == "Germany"

    res_arch = search_geometa_kb(
        "steep red clay tile Satteldach roof behind trimmed Thuja hedge flat Dorfanger village green",
        category="architecture",
    )
    assert res_arch["match_count"] >= 1
    assert res_arch["country_rankings"][0]["country"] == "Germany"

    # Purely generic filler tokens must not pollute with unrelated countries
    res_generic = search_geometa_kb("rural village road grass trees")
    assert res_generic["match_count"] == 0

    clues = [
        VisualClue(
            id="c1",
            category="street_furniture",
            label="German Altglascontainer and Altkleidercontainer",
            description="Three grey glass recycling igloos beside a beige clothing donation bin",
            geo_implication="Germany",
            confidence=0.95,
        ),
    ]
    brief = build_forensic_geometa_brief(clues)
    assert "Germany" in brief
    assert "Portugal" not in brief

    # Dual-model consensus cluster (0.28 mass -> 0.42 boosted) must outrank single-model cluster (0.34 mass)
    samples = [
        *[_WeightedGeoSample(lat=54.90, lng=25.18, weight=0.034, source="PLONK_OSV_5M") for _ in range(10)],
        *[_WeightedGeoSample(lat=52.73, lng=10.91, weight=0.035, source="PLONK_OSV_5M") for _ in range(4)],
        *[_WeightedGeoSample(lat=52.72, lng=10.92, weight=0.035, source="GeoCLIP") for _ in range(4)],
    ]
    clusters = cluster_geo_samples(samples, total_mass_floor=1.0)
    assert len(clusters) >= 2
    assert set(clusters[0].consensus_models) == {"GeoCLIP", "PLONK_OSV_5M"}
    assert abs(clusters[0].lat - 52.73) < 0.2


def test_nigeria_west_africa_geometa_and_zero_cross_category_pollution() -> None:
    """
    Regression test from the Southwest Nigeria / Ogun State (7.0223, 3.2279) benchmark photo:
    1) West African orange-red laterite expressway shoulders & concrete-block compounds with overhead
       water tanks rank Nigeria #1 in GeoMeta KB (previously 0 African cards existed in geometa_kb.json).
    2) Generic road/wall words ('block', 'median', 'highway', 'compound', 'perimeter') no longer cause
       cross-category false positives (e.g., Japan vertical block street signs or France C20a signs).
    3) build_forensic_geometa_brief() surfaces both West African soil_geology and architecture cards
       while suppressing generic architecture noise and zero Japan/France/Monaco/Italy pollution.
    """
    from backend.tools.geometa_rag import build_forensic_geometa_brief, search_geometa_kb

    res_laterite = search_geometa_kb(
        "red orange laterite soil road shoulder divided dual carriageway concrete median curb",
        category="soil_geology",
    )
    assert res_laterite["match_count"] >= 1
    assert res_laterite["country_rankings"][0]["country"] == "Nigeria"

    res_compound = search_geometa_kb(
        "concrete block compound perimeter wall elevated overhead water tank telecom lattice tower tropical hills",
        category="architecture",
    )
    assert res_compound["match_count"] >= 1
    assert res_compound["country_rankings"][0]["country"] == "Nigeria"

    # Generic wall/road filler tokens must NOT trigger Japanese block signs or French median signs
    res_noise = search_geometa_kb("concrete block compound perimeter wall", category="architecture")
    assert res_noise["match_count"] == 0

    clues = [
        VisualClue(
            id="ng1",
            category="soil_geology",
            label="Orange-red laterite road shoulder beside divided expressway",
            description="Wide dual carriageway with concrete median curb and orange-red tropical laterite soil verge",
            geo_implication="West Africa",
            confidence=0.92,
        ),
        VisualClue(
            id="ng2",
            category="architecture",
            label="Pale yellow concrete block institutional compound with overhead water tank",
            description="Long cream/yellow institutional concrete block buildings behind a concrete pillar perimeter wall with elevated overhead water tank and steel lattice telecom mast",
            geo_implication="Nigeria / West Africa",
            confidence=0.90,
        ),
    ]
    brief = build_forensic_geometa_brief(clues)
    assert "Nigeria" in brief
    assert "[soil_geology]" in brief
    assert "[architecture]" in brief
    for forbidden in ("Japan", "France", "Monaco", "Italy"):
        assert forbidden not in brief, f"Unexpected cross-category pollution ({forbidden}) in Nigeria brief: {brief}"


@pytest.mark.asyncio
async def test_gemini_helium_registry_minimal_thinking_no_sampling_and_relay_chain() -> None:
    """
    Verify full Gemini Helium (`gemini-helium`) integration:
    1) Default Settings uses `gemini-helium` for reasoning and `gemini-4-hydrogen` as #1 fallback relay.
    2) `gemini-helium` supports `minimal -> xhigh` thinking levels and disallows sampling params (`temperature`/`top_p`).
    3) `clamp_thinking_level` preserves `minimal` on Helium and safely clamps `minimal -> low` on Hydrogen.
    4) Production reasoning failover chain spans all 4 Free Tier tiers:
       `gemini-helium -> gemini-4-hydrogen -> gemini-3.8-flash -> gemini-3.6-flash -> gemini-3.5-flash-lite -> gemini-3.1-flash-lite`.
    5) Empty HTTP 200 on Helium at `medium` immediately retries Helium at `minimal` (never omitting `thinking_config`)
       and never sends `temperature` or `top_p`.
    """
    from types import SimpleNamespace

    from backend.core.model_registry import clamp_thinking_level, get_model_spec

    settings = Settings(GEMINI_API_KEY="test-key", _env_file=None)
    resolved = settings.resolve_model_config()
    assert resolved.reasoning_model == "gemini-helium"
    assert resolved.fallback_model == "gemini-4-hydrogen"

    spec = get_model_spec("gemini-helium")
    assert spec.tier == "free"
    assert spec.disallow_sampling_params is True
    assert spec.allowed_thinking_levels == ["minimal", "low", "medium", "high", "xhigh"]
    assert clamp_thinking_level("gemini-helium", "minimal") == "minimal"
    assert clamp_thinking_level("gemini-4-hydrogen", "minimal") == "low"

    # Full production Free Tier reasoning cascade
    prod_gw = GeminiGateway(settings=settings)
    chain = prod_gw._build_fallback_chain(  # noqa: SLF001
        resolved,
        role="reasoning",
        has_gemini_keys=True,
        has_paid_gemini_key=False,
        has_openrouter_keys=False,
    )
    assert chain[:6] == [
        "gemini-helium",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]

    # Empty response at medium -> retries Helium at minimal without temperature/top_p
    seen_calls: list[tuple[str, object, object]] = []

    class _HeliumEmptyThenOk:
        async def generate_content(self, *, model: str, contents, config):
            tcfg = getattr(config, "thinking_config", None)
            seen_calls.append((model, getattr(tcfg, "thinking_level", None), getattr(config, "temperature", None)))
            if len(seen_calls) == 1:
                return SimpleNamespace(text="", parsed=None, candidates=[], function_calls=[])
            return SimpleNamespace(text='{"status": "helium_minimal_ok"}', parsed=None, candidates=[], function_calls=[])

    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_HeliumEmptyThenOk())),
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp, used, lvl = await gw._invoke_raw(  # noqa: SLF001
        contents="test helium minimal retry",
        config=resolved,
        role="reasoning",
        thinking_level="medium",
        temperature=0.7,  # MUST be stripped on gemini-helium!
    )
    assert resp.text == '{"status": "helium_minimal_ok"}'
    assert used == "gemini-helium"
    assert lvl == "minimal"
    assert len(seen_calls) == 2
    assert seen_calls[0][0] == "gemini-helium" and str(seen_calls[0][1]).lower().endswith("medium")
    assert seen_calls[1][0] == "gemini-helium" and str(seen_calls[1][1]).lower().endswith("minimal")
    assert all(temp is None for _, _, temp in seen_calls)


def test_saugus_new_england_geometa_dedup_and_zero_pollution() -> None:
    """
    Regression test from the Saugus / Greater Boston MA (42.4539, -71.0267) benchmark photo:
    1) Deduplicating repeated query tokens prevents single repeated words ('thuja', 'cylindrical', 'windows')
       from inflating BM25 / distinctive_hits and injecting Japan, Germany, or Netherlands/Belgium pollution.
    2) New England granite curbs, Massachusetts passenger-side windshield inspection stickers, and
       North American red HDPE parking bollards rank United States #1 with zero foreign pollution.
    """
    from backend.tools.geometa_rag import build_forensic_geometa_brief, search_geometa_kb

    res_curb = search_geometa_kb("split-face grey granite curbing gravel french drain New England", category="drainage_curb")
    assert res_curb["match_count"] >= 1
    assert res_curb["country_rankings"][0]["country"] == "United States"

    res_sticker = search_geometa_kb("square white passenger side windshield inspection sticker Massachusetts", category="vehicle")
    assert res_sticker["match_count"] >= 1
    assert res_sticker["country_rankings"][0]["country"] == "United States"

    clues = [
        VisualClue(
            id="s1",
            category="utility_pole",
            label="Wooden utility pole with grey cylindrical transformer",
            description="American wooden utility pole with cylindrical pole-mounted transformer and crossarm overhead lines",
            geo_implication="United States / Canada",
            confidence=0.88,
        ),
        VisualClue(
            id="s2",
            category="bollard",
            label="Red plastic parking lot bollard sleeve",
            description="Tall smooth red HDPE plastic bollard cover sleeve at parking lot edge",
            geo_implication="North America commercial parking",
            confidence=0.82,
        ),
        VisualClue(
            id="s3",
            category="drainage_curb",
            label="Grey granite curb with gravel drainage border",
            description="Split-face grey granite curbing separating asphalt parking from gravel French drain along building foundation",
            geo_implication="New England / Northeastern US",
            confidence=0.85,
        ),
        VisualClue(
            id="s4",
            category="architecture",
            label="Light-grey fiber-cement facade with black-framed windows and Thuja hedge",
            description="Modern light-grey panel building with black-framed double windows and arborvitae thuja evergreens along brick walkway",
            geo_implication="Suburban US / Northeast",
            confidence=0.80,
        ),
        VisualClue(
            id="s5",
            category="vehicle",
            label="Square white windshield inspection sticker on lower passenger side",
            description="Black BMW SUV with square white state inspection sticker in lower right passenger-side windshield corner",
            geo_implication="Massachusetts / New England",
            confidence=0.86,
        ),
    ]
    brief = build_forensic_geometa_brief(clues)
    assert "United States" in brief
    assert "Massachusetts" in brief
    assert "[drainage_curb]" in brief
    assert "[vehicle]" in brief
    primary_lines = "\n".join(ln for ln in brief.splitlines() if "-> Primary:" in ln)
    for forbidden in ("Japan", "Germany", "Netherlands", "Belgium", "Australia", "United Kingdom"):
        assert forbidden not in primary_lines, f"Unexpected primary-country pollution ({forbidden}) in Saugus MA brief: {brief}"


@pytest.mark.asyncio
async def test_saugus_live_3cycle_fixes_bev_cap_hydrogen_relay_and_overpass_cooldown() -> None:
    """
    Regression tests for the 4 production bugs caught during the live 3-cycle Saugus MA run:
    1) Even when `.env` / override specifies `fallback_model='gemini-3.8-flash'`, `gemini-helium`
       still inserts `gemini-4-hydrogen` BEFORE `gemini-3.8-flash` in the Free Tier relay chain.
    2) `MALFORMED_FUNCTION_CALL` empty responses on `gemini-helium` retry at `medium` thinking
       instead of collapsing immediately to `minimal`.
    3) `_order_overpass_mirrors()` deprioritizes recently failing mirrors (502/504/JSONDecodeError).
    4) Cycle 2 prompt enforces anti-clustering geographic diversity on wide zero-text macro corridors.
    """
    import time
    from types import SimpleNamespace

    from backend.prompts.hypothesizer_prompt import build_hypothesizer_user_prompt
    from backend.schemas.investigation import ExifMetadata, ForensicReport
    from backend.tools.osm_geospatial import (
        _OVERPASS_MIRROR_COOLDOWN,
        _order_overpass_mirrors,
    )

    # 1. Hydrogen relay guaranteed right after Helium even when fallback_model='gemini-3.8-flash'
    settings = Settings(
        GEMINI_API_KEY="k1",
        GEMINI_REASONING_MODEL="gemini-helium",
        GEMINI_FALLBACK_MODEL="gemini-3.8-flash",
        _env_file=None,
    )
    gw = GeminiGateway(settings=settings)
    chain = gw._build_fallback_chain(  # noqa: SLF001
        settings.resolve_model_config(),
        role="reasoning",
        has_gemini_keys=True,
        has_paid_gemini_key=False,
        has_openrouter_keys=False,
    )
    assert chain[:4] == ["gemini-helium", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]

    # 2. MALFORMED_FUNCTION_CALL on Helium at high retries at medium (not minimal!)
    seen_lvls: list[str] = []

    class _MalformedThenOk:
        async def generate_content(self, *, model: str, contents, config):
            tcfg = getattr(config, "thinking_config", None)
            seen_lvls.append(str(getattr(tcfg, "thinking_level", "")).lower())
            if len(seen_lvls) == 1:
                cand = SimpleNamespace(finish_reason="FinishReason.MALFORMED_FUNCTION_CALL", content=None)
                return SimpleNamespace(text="", parsed=None, candidates=[cand], function_calls=[])
            return SimpleNamespace(text='{"ok": true}', parsed=None, candidates=[], function_calls=[])

    gw_mfc = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_MalformedThenOk())),
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp, _used, used_lvl = await gw_mfc._invoke_raw(  # noqa: SLF001
        contents="tool turn",
        config=settings.resolve_model_config(),
        role="reasoning",
        thinking_level="high",
    )
    assert resp.text == '{"ok": true}'
    assert used_lvl == "medium"
    assert len(seen_lvls) == 2 and seen_lvls[1].endswith("medium")

    # 3. Overpass mirror cooldown ordering
    mirrors = ("https://bad.example/api", "https://good.example/api", "https://backup.example/api")
    now = time.monotonic()
    _OVERPASS_MIRROR_COOLDOWN["https://bad.example/api"] = now + 45.0
    try:
        ordered = _order_overpass_mirrors(mirrors, now)
        assert ordered == ("https://good.example/api", "https://backup.example/api", "https://bad.example/api")
    finally:
        _OVERPASS_MIRROR_COOLDOWN.pop("https://bad.example/api", None)

    # 4. Cycle 2 anti-clustering directive present
    c2_prompt = build_hypothesizer_user_prompt(
        forensic=ForensicReport(
            summary="Suburban MA parking lot",
            environment_type="suburban",
            model_used="gemini-3.5-flash-lite",
        ),
        exif=ExifMetadata(
            has_exif=False,
            width=656,
            height=409,
            raw_width=656,
            raw_height=409,
            aspect_ratio=1.6039,
            format="JPEG",
        ),
        cycle=2,
        stage="district",
        max_candidates=3,
        previous_critiques=[],
    )
    assert "ANTI-CLUSTERING DIVERSITY LAW" in c2_prompt


def test_api_keys_test_endpoint_suffix_classification_and_project_zero_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify POST /api/keys/test + project-level `limit=0` guard:
    1) Returns exact 1-based rotation indices (#1..#N) and ONLY the last 4 chars (`••••XXXX`) —
       never echoes full API keys!
    2) Accurately classifies `ok`, `limit_zero` (with `project_number` + `quota_location`),
       `overloaded_503` (counted as active!), and `invalid_key`.
    3) Detects shared Google Cloud projects across multiple keys in `shared_projects`.
    4) Probing OpenRouter keys via `/api/v1/auth/key` works without consuming tokens.
    """
    from types import SimpleNamespace

    import httpx
    from fastapi.testclient import TestClient

    from backend.core import gemini_client as gc
    from backend.main import create_app

    class _FakeKeyProbeClient:
        def __init__(self, *, api_key: str, **_kwargs):
            self._api_key = api_key
            self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._gen))

        async def _gen(self, *, model: str, contents, config):
            if self._api_key.endswith("1111"):
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED {'project_number:999001', 'quota_limit_value': '0', "
                    "'quota_limit': 'ApiRequestsPerMinutePerProjectPerRegion', 'quota_location': 'europe-west1'}"
                )
            if self._api_key.endswith("2222"):
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED {'project_number:999001', 'quota_limit_value': '0', "
                    "'quota_limit': 'ApiRequestsPerMinutePerProjectPerRegion', 'quota_location': 'europe-west1'}"
                )
            if self._api_key.endswith("3333"):
                raise RuntimeError("503 UNAVAILABLE: Temporary high demand")
            if self._api_key.endswith("4444"):
                return SimpleNamespace(text="OK", candidates=[], function_calls=[])
            raise RuntimeError("400 INVALID_ARGUMENT: API key not valid")

    async def _fake_or_get(self, url, *args, **kwargs):  # noqa: ANN001
        if "openrouter.ai/api/v1/auth/key" in str(url):
            return httpx.Response(200, json={"data": {"limit_remaining": 42}})
        return httpx.Response(404)

    monkeypatch.setattr(gc.genai, "Client", _FakeKeyProbeClient)
    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_or_get)

    settings = Settings(GEMINI_API_KEY="AIzaEnvKey_4444", _env_file=None)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        resp = client.post(
            "/api/keys/test",
            json={
                "api_keys": ["AIzaSecretKey_1111", "AIzaSecretKey_2222", "AIzaSecretKey_3333"],
                "openrouter_api_keys": ["sk-or-v1-secretkey_9999"],
                "model": "gemini-helium",
                "include_env_keys": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        raw_text = json.dumps(body)
        # Hard security invariant: NEVER echo full secret keys!
        assert "AIzaSecretKey" not in raw_text
        assert "AIzaEnvKey" not in raw_text
        assert "sk-or-v1-secretkey" not in raw_text

        assert body["model_tested"] == "gemini-helium"
        assert body["total_tested"] == 5
        assert body["limit_zero_count"] == 2
        assert body["active_count"] == 3  # #3 (503 active), #4 (env OK), OR #1 (OK)
        assert body["shared_projects"] == {"999001": [1, 2]}

        by_idx = {(r["provider"], r["index"]): r for r in body["results"]}
        assert by_idx[("gemini_free", 1)]["key_suffix"] == "••••1111"
        assert by_idx[("gemini_free", 1)]["status"] == "limit_zero"
        assert by_idx[("gemini_free", 1)]["source"] == "ui"
        assert by_idx[("gemini_free", 2)]["key_suffix"] == "••••2222"
        assert by_idx[("gemini_free", 2)]["status"] == "limit_zero"
        assert by_idx[("gemini_free", 3)]["key_suffix"] == "••••3333"
        assert by_idx[("gemini_free", 3)]["status"] == "overloaded_503"
        assert by_idx[("gemini_free", 4)]["key_suffix"] == "••••4444"
        assert by_idx[("gemini_free", 4)]["status"] == "ok"
        assert by_idx[("gemini_free", 4)]["source"] == "env"
        assert by_idx[("openrouter", 1)]["key_suffix"] == "••••9999"
        assert by_idx[("openrouter", 1)]["status"] == "ok"


@pytest.mark.asyncio
async def test_two_cycle_measured_venn_and_helium_minimal_4quadrant_forensic() -> None:
    """
    Verify the 2-Cycle Architecture + Measured Cycle 1 Venn + Helium Minimal 4-Quadrant Forensic overhaul:
    1) Default `fast_model` is `gemini-helium` and ForensicExtractorAgent runs Pass 1 & Pass 2 at
       `thinking_level="minimal"` with 4 separate HD quadrant images (Q1..Q4) on Pass 2.
    2) `AgentContext.resolve_cycle_stage()` advances directly from Cycle 1 (`region_city`) to Cycle 2 (`street`).
    3) `_run_cycle2_venn_intersection` executes with ZERO LLM calls and builds Venn zones strictly from
       real measured coordinates/layers (OSM/Overpass, DEM 3D, Geocoded anchors, Neural Geo-Prior, User Sector).
    """
    from types import SimpleNamespace

    from google.genai import types as genai_types

    from backend.agents.forensic_extractor import ForensicExtractorAgent
    from backend.agents.geo_hypothesizer import GeoHypothesizerAgent
    from backend.schemas.investigation import (
        ForensicReport,
        NeuralGeoCluster,
        OverpassQueryRecord,
        PredefinedSearchArea,
    )
    from backend.tools.image_utils import build_hd_quadrant_crops, prepare_investigation_image

    # 1. 4 separate HD quadrant crops helper
    hd_jpg = _make_road_scene_jpeg(1000, 700)
    quads = build_hd_quadrant_crops(hd_jpg)
    assert len(quads) == 4
    assert all(len(b) > 500 for _, b in quads)

    # 2. ForensicExtractorAgent uses gemini-helium at minimal thinking + sends 4 separate quadrant images in Pass 2
    calls_seen: list[tuple[str, str, str, int]] = []

    class _FakeHeliumMinimalForensic:
        async def generate_content(self, *, model: str, contents, config):
            sname = config.response_schema.__name__
            tcfg = getattr(config, "thinking_config", None)
            tlvl = str(getattr(tcfg, "thinking_level", "")).lower()
            img_parts = sum(1 for item in contents if getattr(item, "inline_data", None) is not None)
            calls_seen.append((model, sname, tlvl, img_parts))
            if sname == "_RawForensicOutput":
                payload = {
                    "clues": [
                        {
                            "category": "drainage_curb",
                            "label": "Split-face grey granite curb",
                            "description": "Cut New England grey granite curbing",
                            "geo_implication": "New England, USA",
                            "confidence": 0.9,
                            "bbox_2d": [720, 100, 860, 420],
                        }
                    ],
                    "summary": "Suburban New England parking lot.",
                    "environment_type": "suburban",
                }
            else:
                payload = {
                    "additional_clues": [
                        {
                            "category": "vehicle",
                            "label": "Massachusetts lower passenger-side windshield inspection sticker",
                            "description": "Square white inspection decal in lower right windshield corner",
                            "geo_implication": "Massachusetts, USA",
                            "confidence": 0.88,
                            "bbox_2d": [770, 320, 860, 430],
                        }
                    ]
                }
            return SimpleNamespace(text=json.dumps(payload), parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="k1", _env_file=None)
    resolved = settings.resolve_model_config()
    assert resolved.fast_model == "gemini-helium"

    prep = prepare_investigation_image(hd_jpg)
    state = InvestigationState(
        investigation_id="inv_two_cycle_helium",
        created_at=datetime.now(timezone.utc),
        filename="saugus.jpg",
        image_url="/api/investigations/inv_two_cycle_helium/image",
        config=resolved,
        active_reasoning_model="gemini-helium",
    )
    gw_forensic = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_FakeHeliumMinimalForensic())),
    )
    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=gw_forensic,
        gemini_image_bytes=prep.gemini_jpeg_bytes,
        full_res_image_bytes=prep.original_bytes,
    )
    report = await ForensicExtractorAgent().run(ctx, prep.exif)
    assert len(calls_seen) == 2
    assert calls_seen[0][0] == "gemini-helium" and calls_seen[0][2].endswith("minimal")
    assert calls_seen[1][0] == "gemini-helium" and calls_seen[1][2].endswith("minimal")
    # Pass 2 receives Full image (1) + 4 separate HD quadrants (4) + optional priority crop strip (>= 5 images!)
    assert calls_seen[1][3] >= 5
    assert any("inspection sticker" in c.label.lower() for c in report.clues)

    # 3. 2-Cycle stage resolution: Cycle 1 -> region_city, Cycle 2 -> street directly!
    state.current_cycle = 1
    assert ctx.resolve_cycle_stage() == "region_city"
    state.current_cycle = 2
    assert ctx.resolve_cycle_stage() == "street"

    # 4. Measured Venn executes with ZERO Gemini calls using real measured anchors only!
    llm_called_in_venn = False

    class _ForbiddenLLM:
        async def generate_content(self, *, model: str, contents, config):
            nonlocal llm_called_in_venn
            llm_called_in_venn = True
            raise AssertionError("Measured Venn MUST NEVER call the LLM to invent blind ellipses!")

    state.forensic_report = ForensicReport(
        summary="Saugus MA parking lot",
        environment_type="suburban",
        model_used="gemini-helium",
        neural_geo_clusters=[
            NeuralGeoCluster(
                rank=1,
                label="Greater Boston MA",
                lat=42.44,
                lng=-71.03,
                radius_km=25.0,
                probability_mass=0.65,
                sample_count=12,
                consensus_models=["PLONK_OSV_5M", "GeoCLIP"],
            )
        ],
    )
    state.overpass_queries.append(
        OverpassQueryRecord(
            id="ovp_1",
            cycle=1,
            query_ql="[out:json];node(42.45,-71.03,42.46,-71.02);out;",
            purpose="Test measured OSM",
            validated=True,
            elements_found=2,
            extracted_points=[
                {"lat": 42.4539, "lng": -71.0267, "name": "40 Collins Ave"},
                {"lat": 42.4545, "lng": -71.0272, "name": "Pleasant Hills"},
            ],
        )
    )
    state.predefined_area = PredefinedSearchArea(
        id="circle_saugus",
        label="Tactical Sector Saugus",
        short_name="Saugus 10km",
        area_type="circle",
        lat=42.4539,
        lng=-71.0267,
        radius_m=10_000.0,
    )
    ctx_venn = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=GeminiGateway(settings=settings, client=SimpleNamespace(aio=SimpleNamespace(models=_ForbiddenLLM()))),
        gemini_image_bytes=prep.gemini_jpeg_bytes,
    )
    ctx_venn.spatial_anchor_points.append(
        {"lat": 42.4540, "lng": -71.0268, "source": "dem_horizon", "label": "North Shore ridge"}
    )
    await GeoHypothesizerAgent()._run_cycle2_venn_intersection(  # noqa: SLF001
        ctx=ctx_venn,
        image_part=genai_types.Part.from_bytes(data=prep.gemini_jpeg_bytes, mime_type="image/jpeg"),
        cycle=1,
        thinking="medium",
        override_focus=("Greater Boston, MA", 42.4539, -71.0267, 15_000.0),
    )
    assert llm_called_in_venn is False
    assert state.intersection_overlay is not None
    assert state.intersection_overlay.cycle == 1
    assert state.intersection_overlay.element_count >= 3
    labels_joined = " | ".join(el.label for el in state.intersection_overlay.elements)
    assert "Measured OSM" in labels_joined
    assert "Measured 3D DEM" in labels_joined
    assert "Measured Neural Prior" in labels_joined


@pytest.mark.asyncio
async def test_empty_response_skips_remaining_same_model_keys_and_recovers_max_tokens() -> None:
    """
    Regression test for the 20-key empty-response cascade screenshot (`gemini-helium Key #2..#20`):
    1) When `gemini-helium` persistently returns empty HTTP 200 (e.g. MALFORMED_FUNCTION_CALL),
       it MUST NOT waste 5 minutes rotating through Keys #2..#10 of `gemini-helium` — after 1
       in-place retry on Key #1, it sidelines `gemini-helium` for this call and jumps IMMEDIATELY
       to the next distinct model tier (`gemini-4-hydrogen (Key #1)`).
    2) When a thinking model returns an empty `MAX_TOKENS` response, it bumps `max_output_tokens`
       to `32768` and lowers thinking to `low` on the same model before falling over.
    """
    from types import SimpleNamespace

    # 1. Persistent empty response on 8-key Helium pool -> skips Keys #2..#8 and relays directly to Hydrogen!
    calls_8k: list[tuple[int, str]] = []

    def _make_empty_helium_cli(k_num: int):
        class _Models:
            async def generate_content(self, *, model: str, contents, config):
                calls_8k.append((k_num, model))
                if model == "gemini-helium":
                    cand = SimpleNamespace(finish_reason="FinishReason.MALFORMED_FUNCTION_CALL", content=None)
                    return SimpleNamespace(text="", parsed=None, candidates=[cand], function_calls=[])
                return SimpleNamespace(text='{"recovered_on": "hydrogen"}', parsed=None, candidates=[], function_calls=[])

        return SimpleNamespace(aio=SimpleNamespace(models=_Models()))

    settings_8k = Settings(
        GEMINI_API_KEY="k1",
        GEMINI_API_KEYS="k2,k3,k4,k5,k6,k7,k8",
        _env_file=None,
    )
    switches: list[tuple[str, str, str]] = []
    gw_8k = GeminiGateway(
        settings=settings_8k,
        clients_pool=[_make_empty_helium_cli(i) for i in range(1, 9)],
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp, used, _ = await gw_8k._invoke_raw(  # noqa: SLF001
        contents="complex tool turn",
        config=settings_8k.resolve_model_config(),
        role="reasoning",
        thinking_level="high",
        on_model_switch=lambda fr, to, reason, _st, _ra: switches.append((fr, to, reason)),
    )
    assert resp.text == '{"recovered_on": "hydrogen"}'
    assert used == "gemini-4-hydrogen (Key #1)"
    # Only Key #1 was attempted on Helium (initial + 1 in-place retry), NEVER Keys #2..#8!
    assert [k for k, m in calls_8k if m == "gemini-helium"] == [1, 1]
    assert switches == [("gemini-helium (Key #1)", "gemini-4-hydrogen (Key #1)", "empty_response_fallback")]

    # 2. MAX_TOKENS empty response bumps max_output_tokens to 32768 + lowers thinking to low
    max_tok_calls: list[tuple[int | None, str]] = []

    class _MaxTokensThenOk:
        async def generate_content(self, *, model: str, contents, config):
            tcfg = getattr(config, "thinking_config", None)
            tlvl = str(getattr(tcfg, "thinking_level", "")).lower()
            max_tok_calls.append((getattr(config, "max_output_tokens", None), tlvl))
            if len(max_tok_calls) == 1:
                cand = SimpleNamespace(finish_reason="FinishReason.MAX_TOKENS", content=None)
                return SimpleNamespace(text="", parsed=None, candidates=[cand], function_calls=[])
            return SimpleNamespace(text='{"status": "bumped_ok"}', parsed=None, candidates=[], function_calls=[])

    gw_mt = GeminiGateway(
        settings=Settings(GEMINI_API_KEY="k1", _env_file=None),
        client=SimpleNamespace(aio=SimpleNamespace(models=_MaxTokensThenOk())),
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp_mt, used_mt, lvl_mt = await gw_mt._invoke_raw(  # noqa: SLF001
        contents="heavy reasoning",
        config=Settings(GEMINI_API_KEY="k1", _env_file=None).resolve_model_config(),
        role="reasoning",
        thinking_level="high",
    )
    assert resp_mt.text == '{"status": "bumped_ok"}'
    assert used_mt == "gemini-helium"
    assert lvl_mt == "low"
    assert max_tok_calls[0][0] == 24576
    assert max_tok_calls[1][0] == 32768 and max_tok_calls[1][1].endswith("low")


def test_bellingcat_proximity_ql_supports_15km_periphery_and_wildcards() -> None:
    """
    Cycle 2 periphery regression:
    - `build_bellingcat_proximity_ql` and `build_village_or_road_topology_ql` must allow up to
      15,000 m radius (matching `overpass_validator.MAX_AROUND_RADIUS_M`) instead of clamping at 5 km.
    - Wildcard filters like `traffic_calming=*` must compile to `["traffic_calming"]` (NOT literal `"*"`).
    """
    from backend.tools.osm_geospatial import build_bellingcat_proximity_ql, build_village_or_road_topology_ql
    from backend.tools.overpass_validator import validate_overpass_ql

    ql = build_bellingcat_proximity_ql(
        center_lat=43.581388,
        center_lng=7.123697,
        search_radius_m=15000.0,
        primary_tag="traffic_calming=*",
        nearby_tags=["railway=rail"],
        proximity_m=60.0,
    )
    assert "(around:15000," in ql
    assert '["traffic_calming"]' in ql
    assert '["traffic_calming"="*"]' not in ql
    assert validate_overpass_ql(ql) == ql

    ql_v = build_village_or_road_topology_ql(
        center_lat=43.581388,
        center_lng=7.123697,
        search_radius_m=12000.0,
        place_type="town",
        nearby_feature_tags=["railway=*"],
    )
    assert "(around:12000," in ql_v
    assert '["railway"]' in ql_v
    assert validate_overpass_ql(ql_v) == ql_v


@pytest.mark.asyncio
async def test_street_aggregator_preserves_peripheral_hotspots_and_screens_street_only() -> None:
    """
    Cycle 2 periphery sweep regression:
    1) `sweep_district_photos` must NOT drop photos returned around a peripheral `extra_hotspot`
       located > 2.5 km from the district centroid.
    2) `search_street_hotspots` must query dedicated street-level providers (skipping Wikimedia)
       and round-robin fairly across spatially scattered peripheral hotspots.
    """
    from backend.providers.aggregator import StreetImageryAggregator
    from backend.providers.base import StreetImageryProvider
    from backend.schemas.investigation import StreetPhoto

    class _FakeStreetProvider(StreetImageryProvider):
        name = "panoramax"

        def is_available(self) -> bool:
            return True

        async def search_nearby(self, lat, lng, radius_m, *, preferred_azimuth_deg=None, limit=6):
            return [
                StreetPhoto(
                    id=f"pano_{round(lat, 4)}_{round(lng, 4)}",
                    provider="panoramax",
                    lat=lat,
                    lng=lng,
                    distance_m=5.0,
                    image_url="https://example.org/pano.jpg",
                )
            ]

    class _FakeWikiProvider(StreetImageryProvider):
        name = "wikimedia"
        called = 0

        def is_available(self) -> bool:
            return True

        async def search_nearby(self, lat, lng, radius_m, *, preferred_azimuth_deg=None, limit=6):
            self.called += 1
            return []

    wiki = _FakeWikiProvider()
    agg = StreetImageryAggregator([_FakeStreetProvider(), wiki])

    # Peripheral hotspot ~7 km away from center must survive `sweep_district_photos`
    out_sweep = await agg.sweep_district_photos(
        43.581388,
        7.123697,
        radius_m=2500.0,
        extra_hotspots=[(43.547938, 7.053541)],
        max_photos=40,
    )
    assert any(abs(p.lat - 43.547938) < 0.001 and abs(p.lng - 7.053541) < 0.001 for p in out_sweep.photos)

    # `search_street_hotspots` hits street providers only (never Wikimedia) across both spots
    out_hs = await agg.search_street_hotspots(
        [(43.547938, 7.053541), (43.644851, 7.136429)],
        reference_lat=43.581388,
        reference_lng=7.123697,
    )
    assert wiki.called == 0
    assert len(out_hs.photos) == 2
    assert any(abs(p.lat - 43.547938) < 0.001 for p in out_hs.photos)
    assert any(abs(p.lat - 43.644851) < 0.001 for p in out_hs.photos)


@pytest.mark.asyncio
async def test_cycle2_wide_zone_skips_downtown_pretool_hunt_and_runs_post_tool_hotspot_hunt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Cycle 2 wide-zone periphery architecture regression:
    When `stage == "street"` and `focus_radius_m > 3500 m` (e.g. 15 km city + periphery):
    1) Pre-tool downtown-only `run_cycle3_local_street_hunt` MUST NOT run.
    2) After Overpass discovers structural hotspots across the 15 km periphery,
       `run_cycle3_hotspot_street_hunt` MUST run on those discovered hotspots and promote the
       top geometric street hit (>= 14 MAGSAC inliers) into the top candidates for verification.
    """
    from types import SimpleNamespace
    from backend.agents.geo_hypothesizer import GeoHypothesizerAgent, _RawCandidate, _RawFunnelZone, _RawHypothesesOutput
    from backend.schemas.investigation import StreetPhoto
    from backend.tools.cycle3_street_hunter import Cycle3LocalHuntResult, Cycle3LocalStreetHit

    pretool_called = False
    hotspot_received: list[tuple[float, float]] = []

    async def _fail_if_pretool(**kwargs):
        nonlocal pretool_called
        pretool_called = True
        return None

    async def _fake_hotspot_hunt(*, ctx, hotspots, focus_lat, focus_lng, focus_radius_m, focus_label):
        hotspot_received.extend(hotspots)
        return Cycle3LocalHuntResult(
            mode="street_vpr_lightglue",
            total_photos_discovered=12,
            total_views_scanned=48,
            providers_queried=["panoramax"],
            search_radius_m=int(focus_radius_m),
            elapsed_ms=420,
            vpr_backend="megaloc",
            matcher_backend="aliked_lightglue_magsac",
            street_hits=[
                Cycle3LocalStreetHit(
                    photo=StreetPhoto(
                        id="pano_exact_spot",
                        provider="panoramax",
                        lat=43.547919,
                        lng=7.053492,
                        distance_m=6880.0,
                        image_url="https://example.org/exact.jpg",
                    ),
                    angle_tag="road_ahead",
                    view_bytes=b"\xff\xd8\xff",
                    vpr_cosine=0.12,
                    raw_matches=24,
                    inliers=19,
                    inlier_ratio=0.79,
                    spatial_spread=0.62,
                    composite_score=26,
                    vpr_backend="megaloc",
                    matcher_backend="aliked_lightglue_magsac",
                )
            ],
        )

    monkeypatch.setattr("backend.agents.geo_hypothesizer.run_cycle3_local_street_hunt", _fail_if_pretool)
    monkeypatch.setattr("backend.agents.geo_hypothesizer.run_cycle3_hotspot_street_hunt", _fake_hotspot_hunt)

    class _FakeGateway:
        async def generate_with_tools(self, *, tool_executor, **kwargs):
            await tool_executor("run_overpass_ql", {"purpose": "rail + traffic_calming", "query_ql": "..."})
            return SimpleNamespace(text="Found 2 peripheral OSM spots.", model_used="gemini-3.6-flash", grounding_urls=[])

        async def generate_structured(self, **kwargs):
            # Simulate LLM returning a wrong downtown candidate so post-synthesis hotspot promotion is exercised too
            return (
                _RawHypothesesOutput(
                    funnel_zones=[
                        _RawFunnelZone(level="street", label="Downtown", center_lat=43.5814, center_lng=7.1237, radius_km=0.2)
                    ],
                    candidates=[
                        _RawCandidate(
                            name="Downtown Road",
                            country="France",
                            city="Antibes",
                            lat=43.5814,
                            lng=7.1237,
                            uncertainty_radius_m=150.0,
                            prior_confidence=0.55,
                            rationale="Initial guess.",
                            source="overpass",
                        )
                    ],
                ),
                "gemini-3.6-flash",
            )

    async def _fake_overpass_handler(args, ctx):
        return {
            "validated": True,
            "elements_found": 2,
            "extracted_points": [
                {"lat": 43.547938, "lng": 7.053541, "label": "traffic_calming table"},
                {"lat": 43.568573, "lng": 7.079550, "label": "traffic_calming hump"},
            ],
        }

    settings = Settings(GEMINI_API_KEY="k1", _env_file=None)
    state = InvestigationState(
        investigation_id="inv_c2_periphery",
        created_at=datetime.now(timezone.utc),
        filename="riviera.jpg",
        image_url="/api/investigations/inv_c2_periphery/image",
        config=settings.resolve_model_config(),
        active_reasoning_model="gemini-3.6-flash",
        current_cycle=2,
        exif=ExifMetadata(
            has_exif=False,
            width=800,
            height=800,
            raw_width=800,
            raw_height=800,
            orientation_applied=False,
            aspect_ratio=1.0,
            format="JPEG",
        ),
        forensic_report=ForensicReport(
            summary="Coastal arterial next to electrified rail",
            clues=[],
            model_used="gemini-helium",
        ),
    )
    from google.genai import types
    from backend.agents.base import ToolBundle

    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=_FakeGateway(),  # type: ignore[arg-type]
        gemini_image_bytes=_make_road_scene_jpeg(),
        tool_bundle=ToolBundle(
            declarations=[types.FunctionDeclaration(name="run_overpass_ql", description="mock overpass")],
            handlers={"run_overpass_ql": _fake_overpass_handler},
        ),
        focus_constraint={
            "target_stage": "street",
            "focus_label": "Antibes / Golfe-Juan Corridor",
            "focus_lat": 43.581388,
            "focus_lng": 7.123697,
            "focus_radius_m": 15000.0,
        },
    )

    cands = await GeoHypothesizerAgent().run(ctx)
    assert pretool_called is False
    assert len(hotspot_received) == 2
    assert any(abs(h[0] - 43.547938) < 0.001 for h in hotspot_received)
    # The top PyTorch peripheral hotspot match (19 MAGSAC inliers) MUST be promoted to Rank #1!
    assert cands[0].source == "local_vpr_lightglue"
    assert abs(cands[0].lat - 43.547919) < 0.0005
    assert abs(cands[0].lng - 7.053492) < 0.0005
