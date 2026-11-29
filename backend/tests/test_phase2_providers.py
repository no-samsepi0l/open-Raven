"""Tests Phase 2 : Panoramax, Mapillary, Wikimedia, Agrégateur 50m->150m, Overpass, Vérification visuelle & boucle critique."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import types
from PIL import Image

from backend.agents.base import AgentContext, ToolBundle
from backend.agents.orchestrator import OrchestratorAgent
from backend.agents.street_verifier import StreetImageryVerifierAgent
from backend.core.config import Settings
from backend.core.gemini_client import GeminiGateway
from backend.core.session_store import SessionStore
from backend.main import create_app
from backend.providers.aggregator import StreetImageryAggregator
from backend.providers.base import StreetImageryProvider
from backend.providers.mapillary import MapillaryProvider
from backend.providers.panoramax import PanoramaxProvider
from backend.providers.wikimedia import WikimediaCommonsProvider
from backend.schemas.investigation import GeoCandidate, StreetPhoto
from backend.tools.image_utils import prepare_investigation_image
from backend.tools.osm_geospatial import execute_overpass_ql
from backend.tools.tool_registry import build_default_tool_bundle


def _make_sample_jpeg(w: int = 320, h: int = 240) -> bytes:
    img = Image.new("RGB", (w, h), color=(70, 120, 180))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_panoramax_stac_parsing_and_radius_filter() -> None:
    stac_payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "e47515db-1111-2222-3333-444444444444",
                "geometry": {"type": "Point", "coordinates": [12.49225, 41.89022]},
                "properties": {
                    "datetime": "2026-05-10T09:15:00Z",
                    "view:azimuth": 142.5,
                    "pers:interior_orientation": {"field_of_view": 360},
                    "license": "etalab-2.0",
                },
                "assets": {
                    "sd": {"href": "https://panoramax.ign.fr/api/pictures/e475/sd.jpg"},
                    "hd": {"href": "https://panoramax.ign.fr/api/pictures/e475/hd.jpg"},
                },
            },
            {
                # Trop loin (~2.2 km) -> doit être filtré
                "type": "Feature",
                "id": "far-away-id",
                "geometry": {"type": "Point", "coordinates": [12.52, 41.89]},
                "properties": {"view:azimuth": 10.0},
                "assets": {"sd": {"href": "https://panoramax.ign.fr/far/sd.jpg"}},
            },
        ],
    }

    photos = PanoramaxProvider.parse_stac_response(
        stac_payload, center_lat=41.8902, center_lng=12.4922, radius_m=50
    )
    assert len(photos) == 1
    p = photos[0]
    assert p.provider == "panoramax"
    assert p.id.startswith("pano_")
    assert p.compass_angle_deg == 142.5
    assert p.is_panorama_360 is True
    assert p.image_url == "https://panoramax.ign.fr/api/pictures/e475/sd.jpg"
    assert "e47515db" in (p.viewer_url or "")


def test_mapillary_optional_token_and_bbox_clamping() -> None:
    disabled = MapillaryProvider(access_token="")
    assert disabled.is_available() is False

    enabled = MapillaryProvider(access_token="MLY|test-token")
    assert enabled.is_available() is True

    # Contrainte stricte API Mapillary v4 : bbox < 0.01° de côté même si rayon élevé
    min_lng, min_lat, max_lng, max_lat = MapillaryProvider.build_clamped_bbox(48.8566, 2.3522, radius_m=2000)
    assert (max_lat - min_lat) < 0.01
    assert (max_lng - min_lng) < 0.01

    graph_payload = {
        "data": [
            {
                "id": "1234567890",
                "geometry": {"type": "Point", "coordinates": [2.3523, 48.8567]},
                "compass_angle": 275.4,
                "is_pano": False,
                "thumb_1024_url": "https://scontent.example/1234.jpg",
                "captured_at": 1730000000000,
            }
        ]
    }
    photos = MapillaryProvider.parse_graph_response(
        graph_payload, center_lat=48.8566, center_lng=2.3522, radius_m=50
    )
    assert len(photos) == 1
    assert photos[0].id == "mly_1234567890"
    assert photos[0].compass_angle_deg == 275.4
    assert photos[0].viewer_url == "https://www.mapillary.com/app/?pKey=1234567890"


def test_wikimedia_geosearch_filters_non_raster_mimes() -> None:
    wiki_payload = {
        "query": {
            "pages": {
                "101": {
                    "pageid": 101,
                    "title": "File:Rome_street.jpg",
                    "coordinates": [{"lat": 41.89021, "lon": 12.49221}],
                    "imageinfo": [
                        {
                            "url": "https://upload.wikimedia.org/full.jpg",
                            "thumburl": "https://upload.wikimedia.org/thumb_1024.jpg",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Rome_street.jpg",
                            "mime": "image/jpeg",
                            "timestamp": "2025-06-01T12:00:00Z",
                            "extmetadata": {
                                "Artist": {"value": "<a href='#'>Alice</a>"},
                                "LicenseShortName": {"value": "CC BY-SA 4.0"},
                            },
                        }
                    ],
                },
                "102": {
                    "pageid": 102,
                    "title": "File:Vector_map.svg",
                    "coordinates": [{"lat": 41.89021, "lon": 12.49221}],
                    "imageinfo": [
                        {
                            "url": "https://upload.wikimedia.org/map.svg",
                            "mime": "image/svg+xml",
                        }
                    ],
                },
            }
        }
    }

    photos = WikimediaCommonsProvider.parse_geosearch_response(
        wiki_payload, center_lat=41.8902, center_lng=12.4922, radius_m=50
    )
    assert len(photos) == 1
    assert photos[0].id == "wiki_101"
    assert photos[0].image_url == "https://upload.wikimedia.org/thumb_1024.jpg"
    assert "Alice" in (photos[0].attribution or "")


@pytest.mark.asyncio
async def test_aggregator_radius_50m_to_150m_fallback_and_azimuth_ranking() -> None:
    calls: list[int] = []

    class _StubProvider(StreetImageryProvider):
        name = "panoramax"

        def is_available(self) -> bool:
            return True

        async def search_nearby(self, lat, lng, radius_m, *, preferred_azimuth_deg=None, limit=6):
            calls.append(radius_m)
            if radius_m == 50:
                return []
            return [
                StreetPhoto(
                    id="pano_wrong_dir",
                    provider="panoramax",
                    image_url="https://example.invalid/a.jpg",
                    lat=lat,
                    lng=lng,
                    distance_m=60.0,
                    compass_angle_deg=270.0,
                ),
                StreetPhoto(
                    id="pano_right_dir",
                    provider="panoramax",
                    image_url="https://example.invalid/b.jpg",
                    lat=lat,
                    lng=lng,
                    distance_m=70.0,
                    compass_angle_deg=92.0,
                ),
            ]

    agg = StreetImageryAggregator(providers=[_StubProvider()])
    outcome = await agg.search_best_photos(41.89, 12.49, preferred_azimuth_deg=90.0)
    assert calls == [50, 150]
    assert outcome.radius_used_m == 150
    assert outcome.photos[0].id == "pano_right_dir"


@pytest.mark.asyncio
async def test_overpass_execution_rejects_unbounded_without_network() -> None:
    res = await execute_overpass_ql("[out:json][timeout:60];node['shop'='sports'];out body;")
    assert res["validated"] is False
    assert res["endpoint_used"] == "rejected_by_validator"
    assert res["error"] is not None


def test_tool_bundle_declarations_valid_for_gemini_sdk_and_provider_status() -> None:
    settings = Settings(GEMINI_API_KEY="test-key", MAPILLARY_ACCESS_TOKEN="")
    bundle = build_default_tool_bundle(settings)
    assert bundle.has_tools is True
    assert set(bundle.handlers.keys()) == {
        "web_search",
        "wiki_lookup",
        "geocode_place",
        "run_overpass_ql",
        "osm_proximity_search",
        "wikidata_spatial_search",
        "reverse_image_search",
        "osm_village_topology_search",
        "osm_road_geometry_search",
        "dem_horizon_search",
        "osm_regional_brand_search",
    }

    # Vérifie la validité stricte dans types.Tool du SDK google-genai
    tool_obj = types.Tool(function_declarations=bundle.declarations)
    assert len(tool_obj.function_declarations or []) == 11

    app = create_app(settings=settings)
    with TestClient(app) as client:
        r = client.get("/api/providers/status")
        assert r.status_code == 200
        by_id = {p["id"]: p for p in r.json()["providers"]}
        assert by_id["duckduckgo"]["status"] == "ready"
        assert by_id["osm_overpass"]["status"] == "ready"
        assert by_id["panoramax"]["status"] == "ready"
        assert by_id["wikimedia"]["status"] == "ready"
        assert by_id["mapillary"]["status"] == "disabled"


@pytest.mark.asyncio
async def test_verifier_and_orchestrator_critical_loop_under_80_triggers_cycle_2(monkeypatch) -> None:
    """Vérifie la boucle critique : score < 80% au cycle 1 -> cycle_refined -> score >= 80% au cycle 2 + proxy photo."""
    sample_jpeg = _make_sample_jpeg()
    prepared = prepare_investigation_image(sample_jpeg)
    settings = Settings(GEMINI_API_KEY="test-key", MAX_CYCLES=2, MAX_CANDIDATES=1)
    store = SessionStore(ttl_seconds=600)
    session = store.create_session(
        filename="rome.jpg",
        config=settings.resolve_model_config(),
        original_bytes=prepared.original_bytes,
        original_ext=prepared.original_ext,
        original_media_type=prepared.original_media_type,
        gemini_jpeg_bytes=prepared.gemini_jpeg_bytes,
    )

    # Intercepte le téléchargement HTTP de la photo de rue avec des octets JPEG réels
    async def _fake_get(self, url, *args, **kwargs):
        return httpx.Response(
            200,
            content=sample_jpeg,
            headers={"content-type": "image/jpeg"},
            request=httpx.Request("GET", str(url)),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)

    class _StubStreetProvider(StreetImageryProvider):
        name = "panoramax"

        def is_available(self) -> bool:
            return True

        async def search_nearby(self, lat, lng, radius_m, *, preferred_azimuth_deg=None, limit=6):
            return [
                StreetPhoto(
                    id="pano_test_01",
                    provider="panoramax",
                    image_url="https://panoramax.example/pano_test_01.jpg",
                    viewer_url="https://api.panoramax.xyz/#focus=pic&pic=test",
                    lat=lat,
                    lng=lng,
                    distance_m=12.0,
                    compass_angle_deg=120.0,
                )
            ]

    call_seq: list[str] = []
    verif_call_count = 0

    class _SequenceFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            nonlocal verif_call_count
            schema = getattr(config, "response_schema", None)
            name = schema.__name__ if schema is not None else "text"
            call_seq.append(name)

            if name == "_RawForensicOutput":
                data = {
                    "summary": "Façade italienne avec enseigne GYD sport n°45.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["italien"],
                    "ocr_strings": ["GYD sport", "45"],
                    "initial_region_hints": ["Rome, Italie"],
                    "clues": [
                        {
                            "category": "business_sign",
                            "label": "GYD sport",
                            "description": "Enseigne magasin de sport",
                            "ocr_text": "GYD sport",
                            "geo_implication": "Commerce à Rome",
                            "confidence": 0.95,
                            "bbox_2d": [700, 500, 850, 820],
                        }
                    ],
                }
            elif name == "_RawHypothesesOutput":
                data = {
                    "funnel_zones": [
                        {"level": "country", "label": "Italie", "center_lat": 41.9, "center_lng": 12.5, "radius_km": 400},
                        {"level": "street", "label": "Rue candidate", "center_lat": 41.88, "center_lng": 12.49, "radius_km": 0.1},
                    ],
                    "candidates": [
                        {
                            "name": "GYD sport — Rue candidate 45",
                            "country": "Italie",
                            "city": "Rome",
                            "street_hint": "Via Test 45",
                            "lat": 41.88,
                            "lng": 12.49,
                            "uncertainty_radius_m": 25.0,
                            "prior_confidence": 0.85,
                            "rationale": "Test cycle",
                            "supporting_clues": ["clue_01"],
                            "source": "nominatim",
                        }
                    ],
                    "planned_overpass_queries": [],
                }
            elif name == "_RawVisualComparison":
                verif_call_count += 1
                score = 45 if verif_call_count == 1 else 91
                data = {
                    "best_photo_id": "pano_test_01",
                    "visual_match_score": score,
                    "matches": ["Façade cortina identique"] if score >= 80 else [],
                    "mismatches": ["Numéro non concordant"] if score < 80 else [],
                    "geometric_notes": "Comparaison géométrique test",
                }
            elif name == "_RawCritiqueOutput":
                data = {
                    "rejected_candidates": ["GYD sport — Rue candidate 45"],
                    "failure_reasons": ["Score 45/100 : façade différente"],
                    "refinement_directives": ["Chercher un autre arrondissement romain"],
                }
            elif name == "_RawFinalVerdictOutput":
                data = {
                    "best_candidate_id": "c2_cand_01",
                    "lat": 41.88,
                    "lng": 12.49,
                    "estimated_error_m": 15.0,
                    "confidence_score": 92,
                    "location_label": "Via Test 45, Rome, Italie",
                    "country": "Italie",
                    "city": "Rome",
                    "address_or_street": "Via Test 45",
                    "summary": "Confirmation visuelle street-level au cycle 2.",
                    "key_evidence": ["Correspondance Panoramax 91/100"],
                    "caveats": [],
                }
            else:
                data = {}

            return SimpleNamespace(text=json.dumps(data), parsed=None, candidates=[], function_calls=[])

    gw = GeminiGateway(settings=settings, client=SimpleNamespace(aio=SimpleNamespace(models=_SequenceFakeModels())))
    ctx = AgentContext(
        state=session.state,
        event_bus=session.event_bus,
        gateway=gw,
        gemini_image_bytes=prepared.gemini_jpeg_bytes,
        imagery_aggregator=StreetImageryAggregator(providers=[_StubStreetProvider()]),
        session_store=store,
        tool_bundle=ToolBundle(),
        cancel_event=session.cancel_event,
    )

    state = await OrchestratorAgent().run(ctx, prepared.exif)
    assert state.status == "completed"
    assert state.current_cycle == 2
    assert len(state.critiques) == 1
    assert state.critiques[0].best_score == 45
    assert state.verdict is not None
    assert state.verdict.visual_match_score == 91
    assert state.verdict.street_coverage_available is True
    assert state.verdict.best_evidence_photo is not None
    assert state.verdict.best_evidence_photo.proxy_url == f"/api/investigations/{state.investigation_id}/photos/pano_test_01"

    # Vérifie que la photo est bien servie localement par le proxy sécurisé
    resolved_photo = store.resolve_photo(state.investigation_id, "pano_test_01")
    assert resolved_photo is not None

    event_types = [ev.type for ev in session.event_bus.history]
    assert "cycle_refined" in event_types
    assert "candidate_verified" in event_types
    assert "final_report" in event_types


def test_phase25_contact_sheet_multi_angle_wikimedia_indoor_and_antispam() -> None:
    from backend.tools.image_utils import build_contact_sheet, extract_multi_angle_views

    # 1. Panorama 360° (2:1) -> extrait 2 vues latérales (gauche / droite)
    pano_bytes = _make_sample_jpeg(1000, 500)
    views = extract_multi_angle_views(pano_bytes, pano_heading_deg=90.0)
    assert len(views) == 2
    assert {tag for tag, _ in views} == {"facade_gauche", "facade_droite"}

    # 2. Planche-contact 4 tuiles -> JPEG valide composite
    sheet = build_contact_sheet([(f"v{i}", _make_sample_jpeg(320, 240)) for i in range(4)])
    with Image.open(io.BytesIO(sheet)) as sheet_img:
        assert sheet_img.width > 900
        assert sheet_img.height > 600

    # 3. Wikimedia rejette les photos d'intérieur (plafond / chapelle / fresque)
    indoor_payload = {
        "query": {
            "pages": {
                "201": {
                    "pageid": 201,
                    "title": "File:Santa_Croce_Gerusalemme_St_Helen_Chapel_ceiling_2.jpg",
                    "coordinates": [{"lat": 41.886, "lon": 12.515}],
                    "imageinfo": [{"url": "https://upload.wikimedia.org/c.jpg", "mime": "image/jpeg"}],
                }
            }
        }
    }
    assert WikimediaCommonsProvider.parse_geosearch_response(
        indoor_payload, center_lat=41.886, center_lng=12.515, radius_m=50
    ) == []

    # 4. Anti-spam model_switched : ne ré-émet pas si active_reasoning_model == to_model
    settings = Settings(GEMINI_API_KEY="test-key")
    store = SessionStore(ttl_seconds=600)
    prep = prepare_investigation_image(_make_sample_jpeg())
    sess = store.create_session(
        filename="x.jpg",
        config=settings.resolve_model_config(),
        original_bytes=prep.original_bytes,
        original_ext=prep.original_ext,
        original_media_type=prep.original_media_type,
        gemini_jpeg_bytes=prep.gemini_jpeg_bytes,
    )
    ctx = AgentContext(
        state=sess.state,
        event_bus=sess.event_bus,
        gateway=GeminiGateway(settings=settings),
        gemini_image_bytes=prep.gemini_jpeg_bytes,
    )
    cb = ctx.make_model_switch_callback("TestAgent")
    cb("gemini-4-hydrogen", "gemini-3.5-flash-lite", "429", 429, None)
    cb("gemini-4-hydrogen", "gemini-3.5-flash-lite", "429", 429, None)
    cb("gemini-3.8-flash", "gemini-3.5-flash-lite", "503", 503, None)
    switches = [ev for ev in sess.event_bus.history if ev.type == "model_switched"]
    assert len(switches) == 1
    assert switches[0].payload["to_model"] == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_phase25_anti_centroid_skips_city_wide_candidate() -> None:
    settings = Settings(GEMINI_API_KEY="test-key")
    store = SessionStore(ttl_seconds=600)
    prep = prepare_investigation_image(_make_sample_jpeg())
    sess = store.create_session(
        filename="x.jpg",
        config=settings.resolve_model_config(),
        original_bytes=prep.original_bytes,
        original_ext=prep.original_ext,
        original_media_type=prep.original_media_type,
        gemini_jpeg_bytes=prep.gemini_jpeg_bytes,
    )
    ctx = AgentContext(
        state=sess.state,
        event_bus=sess.event_bus,
        gateway=GeminiGateway(settings=settings),
        gemini_image_bytes=prep.gemini_jpeg_bytes,
        imagery_aggregator=StreetImageryAggregator(),
    )
    city_centroid = GeoCandidate(
        id="c1_cand_03",
        rank=3,
        cycle=1,
        name="Milan (centre)",
        country="Italie",
        lat=45.4642,
        lng=9.19,
        uncertainty_radius_m=5000.0,
        prior_confidence=0.2,
        rationale="Ville générique",
    )
    res = await StreetImageryVerifierAgent().run(ctx, [city_centroid])
    assert len(res) == 1
    assert res[0].street_coverage_found is False
    assert "centroïde" in (res[0].satellite_fallback_note or "").lower()


@pytest.mark.asyncio
async def test_forensic_two_pass_micro_sweep_merges_and_dedupes_clues() -> None:
    """Vérifie que la Passe 2 HD 6 zones s'exécute dès >=640px, enrichit l'OCR existant et ajoute tous les micro-indices sans doublon."""
    import io
    from types import SimpleNamespace
    from PIL import Image
    from backend.agents.forensic_extractor import ForensicExtractorAgent

    buf = io.BytesIO()
    Image.new("RGB", (1600, 960), color=(42, 46, 52)).save(buf, format="JPEG", quality=90)
    hd_bytes = buf.getvalue()
    prep = prepare_investigation_image(hd_bytes)

    seen_schemas: list[str] = []

    class _TwoPassFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            schema = getattr(config, "response_schema", None)
            sname = schema.__name__ if schema is not None else "raw"
            seen_schemas.append(sname)
            if sname == "_RawForensicOutput":
                payload = {
                    "summary": "Ruelle dense taïwanaise.",
                    "environment_type": "urban",
                    "urban_scale": "secondary_regional_city",
                    "plausible_secondary_cities": ["Banqiao", "Zhonghe", "Taichung"],
                    "franchise_or_chain_brands": [],
                    "driving_side": "right",
                    "detected_languages": ["chinois traditionnel"],
                    "ocr_strings": ["停"],
                    "initial_region_hints": ["Taïwan"],
                    "clues": [
                        {
                            "category": "business_sign",
                            "label": "Enseigne verticale herboristerie",
                            "description": "Panneau vertical blanc délavé",
                            "ocr_text": "蔘藥行",
                            "geo_implication": "Taïwan",
                            "confidence": 0.72,
                            "bbox_2d": [0, 470, 315, 550],
                            "regional_zones": [
                                {"label": "Nord Taïwan", "center_lat": 25.02, "center_lng": 121.48, "radius_km": 45.0, "specificity_weight": 0.85}
                            ],
                        },
                        {
                            "category": "road_marking",
                            "label": "Caractère 停 au sol",
                            "description": "Marquage stop taïwanais",
                            "ocr_text": "停",
                            "geo_implication": "Taïwan",
                            "confidence": 0.96,
                            "bbox_2d": [750, 590, 930, 685],
                            "regional_zones": [
                                {"label": "Taïwan", "center_lat": 24.15, "center_lng": 120.68, "radius_km": 180.0, "specificity_weight": 0.8}
                            ],
                        },
                    ],
                }
            else:
                payload = {
                    "clue_ocr_updates": [{"clue_id": "clue_01", "ocr_text": "元益蔘藥行"}],
                    "refined_ocr_strings": ["傷科", "傳統整復推拿"],
                    "micro_details": ["Reflet banderole violette dans vitrine gauche"],
                    "additional_clues": [
                        # Doublon recouvrant clue_02 -> doit être dédupliqué
                        {
                            "category": "road_marking",
                            "label": "Caractère 停 au sol",
                            "description": "Doublon test",
                            "ocr_text": "停",
                            "geo_implication": "Taïwan",
                            "confidence": 0.9,
                            "bbox_2d": [755, 592, 928, 682],
                        },
                        # Nouveaux micro-indices distincts -> doivent tous être ajoutés !
                        {
                            "category": "business_sign",
                            "label": "Enseigne jaune 傷科 (lecture D->G)",
                            "description": "Panneau jaune traumatologie traditionnelle",
                            "ocr_text": "傷科",
                            "geo_implication": "Clinique traditionnelle taïwanaise",
                            "confidence": 0.91,
                            "bbox_2d": [350, 515, 425, 605],
                        },
                        {
                            "category": "reflection_interior",
                            "label": "Reflet vitrine banderole violette",
                            "description": "Banderole reflétée en miroir dans la vitre gauche",
                            "ocr_text": "傳統整復推拿",
                            "geo_implication": "Commerce situé derrière la caméra",
                            "confidence": 0.82,
                            "bbox_2d": [485, 305, 665, 342],
                        },
                        {
                            "category": "street_furniture",
                            "label": "Miroirs convexes jumeaux sur poteau rouge/blanc",
                            "description": "Double miroir de sortie de ruelle",
                            "geo_implication": "Voirie urbaine taïwanaise",
                            "confidence": 0.89,
                            "bbox_2d": [515, 612, 622, 650],
                        },
                        {
                            "category": "drainage_curb",
                            "label": "Lignes rouges 紅線 et grilles d'égout",
                            "description": "Bordures rouges continues + dalles béton perforées",
                            "geo_implication": "Réglementation stationnement Taïwan",
                            "confidence": 0.94,
                            "bbox_2d": [685, 485, 995, 765],
                        },
                    ],
                }
            return SimpleNamespace(text=json.dumps(payload), parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="test-key")
    store = SessionStore(ttl_seconds=600)
    sess = store.create_session(
        filename="taiwan_alley.jpg",
        config=settings.resolve_model_config(),
        original_bytes=prep.original_bytes,
        original_ext=prep.original_ext,
        original_media_type=prep.original_media_type,
        gemini_jpeg_bytes=prep.gemini_jpeg_bytes,
    )
    ctx = AgentContext(
        state=sess.state,
        event_bus=sess.event_bus,
        gateway=GeminiGateway(settings=settings, client=SimpleNamespace(aio=SimpleNamespace(models=_TwoPassFakeModels()))),
        gemini_image_bytes=prep.gemini_jpeg_bytes,
        full_res_image_bytes=prep.original_bytes,
    )
    report = await ForensicExtractorAgent().run(ctx, prep.exif)
    assert seen_schemas == ["_RawForensicOutput", "_RawMicroSweepOutput"]
    assert len(report.clues) == 6
    assert report.clues[0].ocr_text == "元益蔘藥行"
    assert "元益蔘藥行" in report.franchise_or_chain_brands
    assert "傷科" in report.ocr_strings


@pytest.mark.asyncio
async def test_three_cycle_radius_calibration_and_strict_deadline_enforcement() -> None:
    """Vérifie le calibrage des rayons 3 cycles (Région/Ville -> Quartier -> Rue) et le respect strict du budget temps."""
    import asyncio
    import time
    from types import SimpleNamespace
    from backend.agents.geo_hypothesizer import GeoHypothesizerAgent
    from backend.core.gemini_client import GeminiBudgetExceededError

    # 1. Cycle 1 (Région / Ville) : empêche les faux rayons minuscules de 200 m au Cycle 1
    c1_city = GeoHypothesizerAgent._calibrate_stage_radius(
        raw_radius_m=200.0,
        stage="region_city",
        source="visual_reasoning",
        has_city=True,
        prior_confidence=0.82,
        urban_scale="secondary_regional_city",
        has_live_tools=True,
        focus_radius_m=None,
    )
    assert 6500.0 <= c1_city <= 35000.0

    c1_rural = GeoHypothesizerAgent._calibrate_stage_radius(
        raw_radius_m=500.0,
        stage="region_city",
        source="zone_intersection",
        has_city=False,
        prior_confidence=0.65,
        urban_scale="rural_road",
        has_live_tools=True,
        focus_radius_m=None,
    )
    assert 25000.0 <= c1_rural <= 140000.0

    # 2. Cycle 2 (Quartier / Sous-zone) : encadre le quartier (800 m - 4500 m)
    c2_district = GeoHypothesizerAgent._calibrate_stage_radius(
        raw_radius_m=150.0,
        stage="district",
        source="overpass",
        has_city=True,
        prior_confidence=0.85,
        urban_scale="secondary_regional_city",
        has_live_tools=True,
        focus_radius_m=12000.0,
    )
    assert 800.0 <= c2_district <= 4500.0

    # 3. Cycle 3 (Route / Rue exacte) : autorise la précision fine (15 m - 600 m)
    c3_street = GeoHypothesizerAgent._calibrate_stage_radius(
        raw_radius_m=35.0,
        stage="street",
        source="overpass",
        has_city=True,
        prior_confidence=0.92,
        urban_scale="secondary_regional_city",
        has_live_tools=True,
        focus_radius_m=1500.0,
    )
    assert c3_street == 35.0

    # 4. Respect strict de deadline_monotonic sur GeminiGateway (refus de dormir 30s sur 429 si le budget est écoulé)
    class _RateLimitedModels:
        async def generate_content(self, *, model: str, contents, config):
            raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: 45s")

    settings = Settings(GEMINI_API_KEY="test-key")
    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_RateLimitedModels())),
        max_retries_per_model=2,
        base_backoff_seconds=20.0,
    )
    t0 = time.monotonic()
    with pytest.raises(GeminiBudgetExceededError):
        await gw._invoke_raw(  # noqa: SLF001
            contents="test",
            config=settings.resolve_model_config(),
            deadline_monotonic=time.monotonic() + 4.0,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"Le garde-fou deadline aurait dû couper immédiatement, pas en {elapsed:.2f}s"

    # 5. Vérifie qu'un slot 0 trop lent NE PEUT PAS affamer le slot 1 rapide sous deadline_monotonic !
    calls_made: list[str] = []

    class _SlowPrimaryFastFallbackModels:
        async def generate_content(self, *, model: str, contents, config):
            calls_made.append(model)
            if len(calls_made) == 1:
                await asyncio.sleep(30.0)
            return SimpleNamespace(text='{"ok": true}', parsed=None, candidates=[], function_calls=[])

    gw_relay = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_SlowPrimaryFastFallbackModels())),
        max_retries_per_model=1,
    )
    t1 = time.monotonic()
    resp, used_model, _ = await gw_relay._invoke_raw(  # noqa: SLF001
        contents="test",
        config=settings.resolve_model_config(),
        timeout_override_s=25.0,
        deadline_monotonic=time.monotonic() + 11.0,
    )
    relay_elapsed = time.monotonic() - t1
    assert len(calls_made) == 2
    assert used_model == settings.resolve_model_config().fallback_model
    assert relay_elapsed < 8.0, f"Le relais rapide aurait dû prendre la main à ~52% du budget, pas {relay_elapsed:.2f}s"
    assert resp.text == '{"ok": true}'


def test_cycle2_venn_grid_intersection_isolates_exact_red_core() -> None:
    """Vérifie le diagramme de Venn Cycle 2 : 3 ellipses orientées -> zones violettes, recouvrements verts et noyau rouge exactement centré sur leur intersection."""
    from backend.providers.base import haversine_m
    from backend.schemas.investigation import ElementEllipseLobe, ElementSpatialFootprint
    from backend.tools.spatial_intersection import compute_cycle2_grid_intersection

    # Point d'intersection réel visé : (48.55, 7.65) à l'intérieur d'un cercle Cycle 1 de 20 km centré sur (48.58, 7.75)
    elements = [
        ElementSpatialFootprint(
            index=1,
            clue_id="clue_01",
            label="Corridor architectural Nord-Sud",
            category="architecture",
            specificity_weight=0.9,
            lobes=[
                ElementEllipseLobe(
                    center_lat=48.55,
                    center_lng=7.65,
                    semi_major_km=14.0,
                    semi_minor_km=3.5,
                    azimuth_deg=5.0,
                )
            ],
        ),
        ElementSpatialFootprint(
            index=2,
            clue_id="clue_02",
            label="Coteaux viticoles diagonaux NE-SO",
            category="vegetation",
            specificity_weight=0.85,
            lobes=[
                ElementEllipseLobe(
                    center_lat=48.58,
                    center_lng=7.69,
                    semi_major_km=14.0,
                    semi_minor_km=3.8,
                    azimuth_deg=50.0,
                )
            ],
        ),
        ElementSpatialFootprint(
            index=3,
            clue_id="clue_03",
            label="Axe routier / vallon NO-SE",
            category="topography",
            specificity_weight=0.88,
            lobes=[
                ElementEllipseLobe(
                    center_lat=48.53,
                    center_lng=7.68,
                    semi_major_km=14.0,
                    semi_minor_km=3.5,
                    azimuth_deg=125.0,
                )
            ],
        ),
    ]

    overlay = compute_cycle2_grid_intersection(
        cycle=2,
        parent_label="Alsace / Strasbourg",
        parent_lat=48.58,
        parent_lng=7.75,
        parent_radius_m=22000.0,
        elements=elements,
        grid_size=61,
        top_k=3,
    )
    assert overlay.element_count == 3
    assert overlay.max_overlap_count == 3
    assert len(overlay.peaks) >= 1

    peak1 = overlay.peaks[0]
    assert peak1.matched_clues_count == 3
    # Le centroïde du noyau rouge doit pointer à moins de 3 km du croisement géométrique exact (48.55, 7.65)
    err_km = haversine_m(peak1.center_lat, peak1.center_lng, 48.55, 7.65) / 1000.0
    assert err_km < 3.0, f"Le noyau rouge est trop éloigné du croisement exact : {err_km:.2f} km"

    kinds = [f["properties"]["kind"] for f in overlay.geojson["features"]]
    assert "parent_boundary" in kinds
    assert kinds.count("element_zone") == 3
    assert kinds.count("element_label") == 3
    assert "partial_overlap" in kinds
    assert "core_intersection" in kinds

    # Preuve géométrique anti-régression (Sutherland-Hodgman) :
    # CHAQUE sommet du noyau exact doit épouser les courbes elliptiques (norm_dist <= 1.01 sur TOUTES les ellipses, zéro débordement !)
    import math
    from backend.tools.spatial_intersection import _ellipse_norm_dist

    km_lat = 111.32
    km_lng = 111.32 * math.cos(math.radians(48.58))

    core_feats = [f for f in overlay.geojson["features"] if f["properties"]["kind"] == "core_intersection"]
    assert len(core_feats) == 1
    core_ring = core_feats[0]["geometry"]["coordinates"][0]
    assert len(core_ring) >= 12, f"Le polygone d'intersection doit être lisse et courbe, pas facetté ({len(core_ring)} sommets)"
    for lng, lat in core_ring:
        for el in elements:
            d = _ellipse_norm_dist(lat, lng, el.lobes[0], km_lat, km_lng)
            assert d <= 1.01, f"Débordement hors ellipse {el.index} sur le noyau exact : norm_dist={d:.4f}"

    # CHAQUE lentille de recouvrement partiel doit aussi être exactement contenue dans >= 2 ellipses
    partial_feats = [f for f in overlay.geojson["features"] if f["properties"]["kind"] == "partial_overlap"]
    assert len(partial_feats) >= 1
    for pfeat in partial_feats:
        pring = pfeat["geometry"]["coordinates"][0]
        assert len(pring) >= 12
        for lng, lat in pring:
            inside_count = sum(
                1 for el in elements if _ellipse_norm_dist(lat, lng, el.lobes[0], km_lat, km_lng) <= 1.01
            )
            assert inside_count >= 2, f"Un sommet d'une lentille partielle déborde hors des ellipses ({inside_count} ellipses)"

    # CHAQUE étiquette périmétrique façon GeoSpy Raven doit reposer exactement sur le bord de son ellipse
    label_feats = [f for f in overlay.geojson["features"] if f["properties"]["kind"] == "element_label"]
    for idx, lfeat in enumerate(label_feats):
        lng, lat = lfeat["geometry"]["coordinates"]
        d_edge = _ellipse_norm_dist(lat, lng, elements[idx].lobes[0], km_lat, km_lng)
        assert 0.98 <= d_edge <= 1.02, f"Le point d'étiquette #{idx + 1} n'est pas sur le périmètre de son ellipse (d={d_edge:.4f})"
        short_lbl = str(lfeat["properties"].get("short_label") or "")
        assert short_lbl and short_lbl == short_lbl.upper()



