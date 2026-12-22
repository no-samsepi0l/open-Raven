"""Phase 1 validation tests: image/EXIF, bounding boxes, Overpass QL, GeminiGateway, REST/SSE API, and cancellation."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.core.config import Settings
from backend.core.gemini_client import GeminiGateway
from backend.core.model_registry import get_model_spec
from backend.core.session_store import SessionStore
from backend.core.sse import InvestigationEventBus
from backend.main import create_app
from backend.schemas.investigation import BoundingBox
from backend.tools.image_utils import prepare_investigation_image
from backend.tools.overpass_validator import OverpassValidationError, validate_overpass_ql


def _make_jpeg_bytes(width: int, height: int, orientation: int | None = None) -> bytes:
    img = Image.new("RGB", (width, height), color=(30, 80, 140))
    buf = io.BytesIO()
    if orientation is not None:
        exif = img.getexif()
        exif[274] = orientation
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


def test_image_normalization_exif_transpose_and_2048px_resize() -> None:
    # 3000x1500 image with EXIF Orientation=6 (90° rotation) -> after exif_transpose: 1500x3000
    raw = _make_jpeg_bytes(3000, 1500, orientation=6)
    prepared = prepare_investigation_image(raw)

    assert prepared.exif.raw_width == 3000
    assert prepared.exif.raw_height == 1500
    assert prepared.exif.orientation_applied is True
    assert prepared.width == 1500
    assert prepared.height == 3000

    # The transposed UI original preserves full 1500x3000 resolution
    with Image.open(io.BytesIO(prepared.original_bytes)) as ui_img:
        assert ui_img.size == (1500, 3000)

    # The Gemini copy is capped at 2048px on the longest edge while preserving exact aspect ratio (1024x2048)
    assert max(prepared.gemini_width, prepared.gemini_height) == 2048
    assert prepared.gemini_width == 1024
    assert prepared.gemini_height == 2048


def test_image_without_exif_succeeds_cleanly() -> None:
    raw = _make_jpeg_bytes(800, 600, orientation=None)
    prepared = prepare_investigation_image(raw)
    assert prepared.exif.has_exif is False
    assert prepared.exif.gps_lat is None
    assert prepared.exif.orientation_applied is False
    assert prepared.width == 800
    assert prepared.height == 600


def test_bounding_box_explicit_0_1000_scale() -> None:
    box = BoundingBox(ymin=100, xmin=200, ymax=500, xmax=800)
    assert box.scale == 1000
    assert box.as_list() == [100, 200, 500, 800]

    norm = BoundingBox.from_raw_box([0.1, 0.2, 0.5, 0.8])
    assert norm is not None
    assert norm.as_list() == [100, 200, 500, 800]

    with pytest.raises(ValueError):
        BoundingBox(ymin=600, xmin=200, ymax=500, xmax=800)


def test_overpass_validator_security_guards() -> None:
    valid_bbox = (
        "[out:json][timeout:15];"
        "(node['amenity'='pharmacy'](48.85,2.34,48.86,2.36););"
        "out center 25;"
    )
    assert validate_overpass_ql(valid_bbox) == valid_bbox

    valid_around = (
        "[out:json][timeout:15];"
        "node['railway'='tram_stop'](around:200,45.7640,4.8357);"
        "out center 25;"
    )
    assert validate_overpass_ql(valid_around) == valid_around

    # Timeout > 15 is forbidden
    with pytest.raises(OverpassValidationError):
        validate_overpass_ql("[out:json][timeout:30];node(around:100,48.85,2.35);out center 25;")

    # Missing spatial filter is forbidden
    with pytest.raises(OverpassValidationError):
        validate_overpass_ql("[out:json][timeout:15];node['amenity'='pharmacy'];out center 25;")

    # Overly wide bbox is forbidden
    with pytest.raises(OverpassValidationError):
        validate_overpass_ql("[out:json][timeout:15];node(40.0,0.0,50.0,10.0);out center 25;")

    # out body; or limit > 25 are forbidden
    with pytest.raises(OverpassValidationError):
        validate_overpass_ql("[out:json][timeout:15];node(around:100,48.85,2.35);out body;")
    with pytest.raises(OverpassValidationError):
        validate_overpass_ql("[out:json][timeout:15];node(around:100,48.85,2.35);out center 100;")


@pytest.mark.asyncio
async def test_gemini_gateway_hydrogen_rules_and_429_fallback() -> None:
    recorded_calls: list[tuple[str, object]] = []

    class _FakeRateLimitError(Exception):
        code = 429

    class _FakeModels:
        async def generate_content(self, *, model: str, contents, config):
            recorded_calls.append((model, config))
            if model == "gemini-4-hydrogen":
                raise _FakeRateLimitError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay quota exceeded")
            return SimpleNamespace(text='{"ok": true}', parsed=None, candidates=[], function_calls=[])

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    settings = Settings(GEMINI_API_KEY="test-key")
    gw = GeminiGateway(settings=settings, client=fake_client, max_retries_per_model=1, base_backoff_seconds=0.01)

    switches: list[tuple[str, str, str]] = []

    def _on_switch(fr: str, to: str, reason: str, status: int | None, retry: float | None) -> None:
        switches.append((fr, to, reason))

    resolved = settings.resolve_model_config()
    resp, model_used, _ = await gw._invoke_raw(  # noqa: SLF001
        contents="test",
        config=resolved,
        role="reasoning",
        thinking_level="high",
        temperature=0.7,  # must be ignored on gemini-4-hydrogen!
        on_model_switch=_on_switch,
    )

    assert resp.text == '{"ok": true}'
    assert model_used == "gemini-3.8-flash"
    assert len(switches) == 1
    assert switches[0][0] == "gemini-4-hydrogen"
    assert switches[0][1] == "gemini-3.8-flash"
    assert switches[0][2] == "429_daily_quota_exhausted"

    # Verify that temperature/top_p were NEVER sent to gemini-4-hydrogen
    hydrogen_call_cfg = recorded_calls[0][1]
    assert getattr(hydrogen_call_cfg, "temperature", None) is None
    assert getattr(hydrogen_call_cfg, "top_p", None) is None
    assert get_model_spec("gemini-4-hydrogen").disallow_sampling_params is True


@pytest.mark.asyncio
async def test_sse_replay_buffer_no_race_condition() -> None:
    bus = InvestigationEventBus(heartbeat_seconds=1.0)
    bus.emit("agent_started", {"step": "1"}, agent="ForensicExtractorAgent", cycle=1)
    bus.emit("clue_detected", {"id": "clue_01"}, agent="ForensicExtractorAgent", cycle=1)
    bus.emit("final_report", {"ok": True}, agent="OrchestratorAgent", cycle=1)

    received = [ev async for ev in bus.subscribe(last_event_id=0)]
    assert [e.type for e in received] == ["agent_started", "clue_detected", "final_report"]
    assert [e.event_id for e in received] == [1, 2, 3]

    # Partial reconnection with last_event_id=1
    resumed = [ev async for ev in bus.subscribe(last_event_id=1)]
    assert [e.event_id for e in resumed] == [2, 3]


def test_api_models_proxy_security_and_cancel() -> None:
    settings = Settings(GEMINI_API_KEY="test-key")
    store = SessionStore(ttl_seconds=600)

    # Manually create a session to verify /photos/{photo_id} and /cancel
    raw = _make_jpeg_bytes(400, 300)
    prepared = prepare_investigation_image(raw)
    session = store.create_session(
        filename="sample.jpg",
        config=settings.resolve_model_config(),
        original_bytes=prepared.original_bytes,
        original_ext=prepared.original_ext,
        original_media_type=prepared.original_media_type,
        gemini_jpeg_bytes=prepared.gemini_jpeg_bytes,
    )
    photo_url = store.register_photo(session.state.investigation_id, "pano_01", raw, media_type="image/jpeg")
    assert photo_url == f"/api/investigations/{session.state.investigation_id}/photos/pano_01"

    app = create_app(settings=settings, session_store=store)
    with TestClient(app) as client:
        # GET /api/models
        r_models = client.get("/api/models")
        assert r_models.status_code == 200
        body = r_models.json()
        ids = {m["id"] for m in body["models"]}
        assert {
            "gemini-helium",
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "gemini-4-neon",
            "gemini-4-carbon",
            "nvidia/nemotron-3.5-super-vl:free",
        } <= ids
        assert "gemini-4-argon" not in ids
        assert "google/gemma-4-31b-it:free" not in ids
        assert "qwen/qwen3.8-27b:free" not in ids
        assert "openrouter/free" not in ids

        # GET /api/providers/status
        r_prov = client.get("/api/providers/status")
        assert r_prov.status_code == 200
        providers_payload = r_prov.json()["providers"]
        assert len(providers_payload) == 12
        prov_ids = {p["id"] for p in providers_payload}
        assert {"gemini", "openrouter", "kartaview", "geograph", "google_lens", "streetlevel_plugin"} <= prov_ids

        # Secure proxy: valid ID succeeds, nonexistent ID or path traversal -> 404
        r_photo = client.get(photo_url)
        assert r_photo.status_code == 200
        assert r_photo.headers["content-type"] == "image/jpeg"

        r_bad = client.get(f"/api/investigations/{session.state.investigation_id}/photos/../../etc/passwd")
        assert r_bad.status_code == 404

        r_missing = client.get(f"/api/investigations/{session.state.investigation_id}/photos/unknown_id")
        assert r_missing.status_code == 404

        # POST /api/investigations/{id}/cancel
        r_cancel = client.post(f"/api/investigations/{session.state.investigation_id}/cancel")
        assert r_cancel.status_code == 200
        assert r_cancel.json()["status"] == "cancelled"
        assert session.state.status == "cancelled"


def test_post_investigate_accepts_model_config_override_and_cancels_active_task() -> None:
    import json

    class _SlowFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            await asyncio.sleep(10.0)
            return SimpleNamespace(text="{}", parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="test-key")
    gw = GeminiGateway(settings=settings, client=SimpleNamespace(aio=SimpleNamespace(models=_SlowFakeModels())))
    store = SessionStore(ttl_seconds=600)
    app = create_app(settings=settings, gateway=gw, session_store=store)

    raw = _make_jpeg_bytes(1200, 800, orientation=6)
    override_payload = {
        "reasoning_model": "gemini-3.8-flash",
        "thinking_level": "high",
        "max_cycles": 1,
        "enable_search_grounding": False,
    }

    with TestClient(app) as client:
        resp = client.post(
            "/api/investigate",
            files={"image": ("test.jpg", raw, "image/jpeg")},
            data={"model_config": json.dumps(override_payload)},
        )
        assert resp.status_code == 202
        body = resp.json()
        inv_id = body["investigation_id"]
        assert body["resolved_config"]["reasoning_model"] == "gemini-3.8-flash"
        assert body["resolved_config"]["thinking_level"] == "high"
        assert body["resolved_config"]["max_cycles"] == 1

        # The transposed image served to the UI must be 800x1200 (after exif_transpose)
        r_img = client.get(body["image_url"])
        assert r_img.status_code == 200
        with Image.open(io.BytesIO(r_img.content)) as served_img:
            assert served_img.size == (800, 1200)

        # Immediately cancel the running asyncio task (preserves Gemini quota)
        r_cancel = client.post(body["cancel_url"])
        assert r_cancel.status_code == 200
        assert r_cancel.json()["status"] == "cancelled"

        r_state = client.get(f"/api/investigations/{inv_id}")
        assert r_state.status_code == 200
        assert r_state.json()["status"] == "cancelled"


def test_all_agent_response_schemas_compatible_with_google_genai_sdk() -> None:
    """Verify that every Pydantic schema passed as response_schema succeeds in google-genai SDK t_schema()."""
    from google.genai import _transformers as genai_transformers

    from backend.agents.adversarial_arbiter import _RawAdversarialAuditOutput
    from backend.agents.forensic_extractor import (
        _RawForensicOutput,
        _RawMicroSweepOutput,
        _RawZoomOcrOutput,
    )
    from backend.agents.geo_hypothesizer import _RawCycle2ElementZonesOutput, _RawHypothesesOutput
    from backend.agents.orchestrator import _RawCritiqueOutput, _RawFinalVerdictOutput
    from backend.agents.street_verifier import _RawContactSheetTriage, _RawVisualComparison
    from backend.tools.aerial_verifier import _RawAerialVerificationOutput
    from backend.tools.reverse_image import _RawReverseImageAuditOutput

    for schema_cls in (
        _RawForensicOutput,
        _RawMicroSweepOutput,
        _RawZoomOcrOutput,
        _RawCycle2ElementZonesOutput,
        _RawHypothesesOutput,
        _RawContactSheetTriage,
        _RawVisualComparison,
        _RawAdversarialAuditOutput,
        _RawCritiqueOutput,
        _RawFinalVerdictOutput,
        _RawReverseImageAuditOutput,
        _RawAerialVerificationOutput,
    ):
        converted = genai_transformers.t_schema(None, schema_cls)
        assert converted is not None


