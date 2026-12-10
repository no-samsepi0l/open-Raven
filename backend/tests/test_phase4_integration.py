"""Integration & edge-case tests (Phase 4): multi-key API + context handoff, drilldown, time budget, no EXIF, no coverage."""

from __future__ import annotations

import asyncio
import io
import json
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from backend.agents.base import AgentContext, ToolBundle
from backend.agents.orchestrator import OrchestratorAgent
from backend.core.config import Settings
from backend.core.gemini_client import GeminiGateway
from backend.core.session_store import SessionStore
from backend.main import create_app
from backend.providers.aggregator import StreetImageryAggregator
from backend.tools.image_utils import prepare_investigation_image


def _make_jpeg(w: int = 320, h: int = 240) -> bytes:
    img = Image.new("RGB", (w, h), color=(15, 20, 25))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_parallel_key_probing_short_circuits_and_ranks_strongest_fastest_first() -> None:
    """
    Verify tiered parallel key probing:
      - Tier 1 (Hydrogen) sent simultaneously to ALL keys.
      - Key #3 (fast Hydrogen) ranked #1, Key #2 (slow Hydrogen) ranked #2 -> NEVER probed on lower-tier models!
      - Tier 2 (3.8-flash) sent ONLY to remaining keys (#1 and #4): Key #1 responds -> ranked #3 and short-circuited.
      - Tier 3 (3.5-flash-lite) sent ONLY to Key #4 -> ranked #4.
    """
    probed_models_by_key: dict[int, list[str]] = {1: [], 2: [], 3: [], 4: []}
    in_flight_tier1 = 0
    max_concurrent_tier1 = 0

    class _RateLimit429(Exception):
        code = 429

    def _make_probe_client(key_num: int, working_model: str, delay_s: float):
        class _Models:
            async def generate_content(self, *, model: str, contents, config):
                nonlocal in_flight_tier1, max_concurrent_tier1
                probed_models_by_key[key_num].append(model)
                if model == "gemini-4-hydrogen":
                    in_flight_tier1 += 1
                    max_concurrent_tier1 = max(max_concurrent_tier1, in_flight_tier1)
                try:
                    await asyncio.sleep(delay_s)
                    if model == working_model:
                        return SimpleNamespace(text="OK", parsed=None, candidates=[], function_calls=[])
                    raise _RateLimit429("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay")
                finally:
                    if model == "gemini-4-hydrogen":
                        in_flight_tier1 -= 1

        return SimpleNamespace(aio=SimpleNamespace(models=_Models()))

    pool = [
        _make_probe_client(1, "gemini-3.8-flash", 0.015),
        _make_probe_client(2, "gemini-4-hydrogen", 0.06),
        _make_probe_client(3, "gemini-4-hydrogen", 0.015),
        _make_probe_client(4, "gemini-3.5-flash-lite", 0.01),
    ]
    settings = Settings(GEMINI_API_KEY="k1", GEMINI_API_KEYS="k2,k3,k4")
    gw = GeminiGateway(
        settings=settings,
        clients_pool=pool,
        enable_key_probing=True,
        max_retries_per_model=1,
        base_backoff_seconds=0.01,
    )

    plan = await gw.probe_and_rank_keys(config=settings.resolve_model_config())
    assert plan is not None
    # Confirmed parallelism on Tier 1 (all 4 keys probed simultaneously)
    assert max_concurrent_tier1 == 4

    # Ranking: Key #3 (fast Hydrogen) -> Key #2 (Hydrogen) -> Key #1 (3.8-flash) -> Key #4 (3.5-flash-lite)
    assert [(e.key_index, e.best_model) for e in plan.entries] == [
        (3, "gemini-4-hydrogen"),
        (2, "gemini-4-hydrogen"),
        (1, "gemini-3.8-flash"),
        (4, "gemini-3.5-flash-lite"),
    ]
    # Strict short-circuit verified: keys that succeeded on Hydrogen NEVER probe any lower-tier model!
    assert probed_models_by_key[3] == ["gemini-4-hydrogen"]
    assert probed_models_by_key[2] == ["gemini-4-hydrogen"]
    assert probed_models_by_key[1] == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    assert probed_models_by_key[4] == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]


@pytest.mark.asyncio
async def test_horizontal_key_rotation_stays_on_hydrogen_then_drops_tier_with_handoff() -> None:
    """
    Verify HORIZONTAL key rotation guided by parallel probing:
      - Probe: Key #3 (fast Hydrogen) -> Key #2 (Hydrogen) -> Key #1 (3.8-flash, Hydrogen already 429).
      - Call 1: Key #3 hits 429 on Hydrogen -> rotates HORIZONTALLY to Key #2 STAYING ON HYDROGEN + handoff!
      - Call 2: Key #2 also hits 429 on Hydrogen -> no key can run Hydrogen anymore -> drops to 3.8-flash
        directly targeting Key #1 (already validated on 3.8-flash during probing) + handoff!
    """
    received_calls: list[tuple[int, str, str]] = []
    phase = "probe"

    class _RateLimit429(Exception):
        code = 429

    def _make_client(key_num: int, probe_delay_s: float):
        class _Models:
            async def generate_content(self, *, model: str, contents, config):
                if contents == "Reply ONLY OK.":
                    await asyncio.sleep(probe_delay_s)
                    if key_num == 1 and model == "gemini-4-hydrogen":
                        raise _RateLimit429("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay")
                    return SimpleNamespace(text="OK", parsed=None, candidates=[], function_calls=[])

                sys_txt = str(getattr(config, "system_instruction", ""))
                received_calls.append((key_num, model, sys_txt))

                if phase == "call1":
                    # Key #3 hits 429 on Hydrogen -> must switch to Key #2 Hydrogen!
                    if key_num == 3 and model == "gemini-4-hydrogen":
                        raise _RateLimit429("429 RESOURCE_EXHAUSTED: GenerateRequestsPerMinute")
                    return SimpleNamespace(text='{"status": "ok_k2_hydro"}', parsed=None, candidates=[], function_calls=[])

                # phase == "call2": Key #2 also hits 429 on Hydrogen -> drops to 3.8-flash (Key #1 first!)
                if model == "gemini-4-hydrogen":
                    raise _RateLimit429("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay")
                return SimpleNamespace(text='{"status": "ok_k1_38"}', parsed=None, candidates=[], function_calls=[])

        return SimpleNamespace(aio=SimpleNamespace(models=_Models()))

    pool = [_make_client(1, 0.01), _make_client(2, 0.05), _make_client(3, 0.01)]
    settings = Settings(GEMINI_API_KEY="key1", GEMINI_API_KEYS="key2,key3")
    gw = GeminiGateway(
        settings=settings,
        clients_pool=pool,
        enable_key_probing=True,
        max_retries_per_model=1,
        base_backoff_seconds=0.01,
    )

    plan = await gw.probe_and_rank_keys(config=settings.resolve_model_config())
    assert plan is not None
    assert [(e.key_index, e.best_model) for e in plan.entries] == [
        (3, "gemini-4-hydrogen"),
        (2, "gemini-4-hydrogen"),
        (1, "gemini-3.8-flash"),
    ]

    # Call 1: Key #3 (Hydrogen) -> 429 -> HORIZONTAL rotation to Key #2 (Hydrogen) with handoff!
    phase = "call1"
    switches_1: list[tuple[str, str, str]] = []
    resp1, used1, _ = await gw._invoke_raw(  # noqa: SLF001
        contents="step1",
        config=settings.resolve_model_config(),
        system_instruction="Base system prompt.",
        handoff_context="OCR texts already extracted: GYD sport, IL RITROVO, 45.",
        on_model_switch=lambda fr, to, reason, st, ra: switches_1.append((fr, to, reason)),
    )
    assert resp1.text == '{"status": "ok_k2_hydro"}'
    assert used1 == "gemini-4-hydrogen (Key #2)"
    assert switches_1 == [("gemini-4-hydrogen (Key #3)", "gemini-4-hydrogen (Key #2)", "429_key_rotated")]
    assert "CONTEXT HANDOFF" in received_calls[-1][2]
    assert "GYD sport, IL RITROVO, 45" in received_calls[-1][2]

    # Call 2: Key #2 (Hydrogen) -> 429 -> all Hydrogen keys exhausted (Key #1 already skipped on Hydrogen!)
    # -> drops to gemini-3.8-flash targeting Key #1 directly (validated during probe) + handoff!
    phase = "call2"
    switches_2: list[tuple[str, str, str]] = []
    resp2, used2, _ = await gw._invoke_raw(  # noqa: SLF001
        contents="step2",
        config=settings.resolve_model_config(),
        system_instruction="Base system prompt.",
        handoff_context="Active lead: Via Michele Amari, Rome.",
        on_model_switch=lambda fr, to, reason, st, ra: switches_2.append((fr, to, reason)),
    )
    assert resp2.text == '{"status": "ok_k1_38"}'
    assert used2 == "gemini-3.8-flash (Key #1)"
    # Key #1 was NEVER redundantly called on Hydrogen!
    assert not any(k == 1 and m == "gemini-4-hydrogen" for k, m, _ in received_calls)
    assert any(to == "gemini-3.8-flash (Key #1)" for _, to, _ in switches_2)
    assert "CONTEXT HANDOFF" in received_calls[-1][2]
    assert "Via Michele Amari, Rome" in received_calls[-1][2]


@pytest.mark.asyncio
async def test_timeout_steps_down_thinking_level_on_same_key_without_tripping_quota() -> None:
    """
    A simple timeout does NOT trigger a quota switch: it first steps down the thinking level
    on the SAME key and SAME model (`high` -> `medium`), keeping the quota circuit-breaker closed!
    """
    seen_thinking: list[str | None] = []

    class _SlowHighFastMediumModels:
        async def generate_content(self, *, model: str, contents, config):
            tcfg = getattr(config, "thinking_config", None)
            lvl = getattr(tcfg, "thinking_level", None)
            lvl_str = str(lvl).lower().split(".")[-1] if lvl is not None else None
            seen_thinking.append(lvl_str)
            if lvl_str == "high":
                await asyncio.sleep(5.0)
            return SimpleNamespace(text='{"status": "ok_after_stepdown"}', parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="key1")
    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_SlowHighFastMediumModels())),
        max_retries_per_model=1,
        call_timeout_seconds=0.12,
    )

    resp, used_model, used_thinking = await gw._invoke_raw(  # noqa: SLF001
        contents="test timeout",
        config=settings.resolve_model_config(),
        thinking_level="high",
        timeout_override_s=0.12,
    )
    assert resp.text == '{"status": "ok_after_stepdown"}'
    assert used_model == "gemini-4-hydrogen"
    assert used_thinking == "medium"
    assert seen_thinking == ["high", "medium"]
    # Hydrogen quota on Key #1 was NOT tripped by the simple timeout!
    assert gw.circuit_breaker.is_open("gemini-4-hydrogen@key1") is False


@pytest.mark.asyncio
async def test_503_retries_politely_then_rotates_horizontally_across_distinct_keys() -> None:
    """
    Anti-503 strategy (without self-sabotage):
      1. An isolated transient 503 on Hydrogen Key #1 does 1 polite retry -> succeeds directly on Hydrogen Key #1.
      2. If Key #1 stays in 503 after retry, rotates horizontally to Hydrogen Key #2 (without banning other keys!).
      3. Only when distinct keys fail with persistent 503 on Hydrogen does it apply a soft cooldown (60s) and fall back to 3.8-flash.
    """

    class _Error503(Exception):
        code = 503

    # Case 1: transient 503 on Key #1 -> recovers on polite retry using the same key
    transient_attempts = 0

    class _TransientOnceModels:
        async def generate_content(self, *, model: str, contents, config):
            nonlocal transient_attempts
            transient_attempts += 1
            if transient_attempts == 1:
                raise _Error503("503 UNAVAILABLE: temporary spike")
            return SimpleNamespace(text='{"status": "recovered_key1"}', parsed=None, candidates=[], function_calls=[])

    settings1 = Settings(GEMINI_API_KEY="k1", GEMINI_API_KEYS="k2", _env_file=None)
    gw1 = GeminiGateway(
        settings=settings1,
        clients_pool=[
            SimpleNamespace(aio=SimpleNamespace(models=_TransientOnceModels())),
            SimpleNamespace(aio=SimpleNamespace(models=_TransientOnceModels())),
        ],
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp_rec, used_rec, _ = await gw1._invoke_raw(  # noqa: SLF001
        contents="call_recover",
        config=settings1.resolve_model_config(),
    )
    assert resp_rec.text == '{"status": "recovered_key1"}'
    assert used_rec == "gemini-4-hydrogen (Key #1)"
    assert transient_attempts == 2
    assert gw1._is_model_overloaded("gemini-4-hydrogen") is False  # noqa: SLF001

    # Case 2: Key #1 persistent 503, Key #2 healthy -> stays on Hydrogen via Key #2!
    called_case2: list[tuple[int, str]] = []

    def _make_case2_cli(key_num: int):
        class _Models:
            async def generate_content(self, *, model: str, contents, config):
                called_case2.append((key_num, model))
                if key_num == 1 and model == "gemini-4-hydrogen":
                    raise _Error503("503 UNAVAILABLE on key 1")
                return SimpleNamespace(text='{"status": "ok_hydrogen_key2"}', parsed=None, candidates=[], function_calls=[])

        return SimpleNamespace(aio=SimpleNamespace(models=_Models()))

    switches2: list[tuple[str, str, str]] = []
    gw2 = GeminiGateway(
        settings=settings1,
        clients_pool=[_make_case2_cli(1), _make_case2_cli(2)],
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp2, used2, _ = await gw2._invoke_raw(  # noqa: SLF001
        contents="call_rotate",
        config=settings1.resolve_model_config(),
        on_model_switch=lambda fr, to, reason, _st, _ra: switches2.append((fr, to, reason)),
    )
    assert resp2.text == '{"status": "ok_hydrogen_key2"}'
    assert used2 == "gemini-4-hydrogen (Key #2)"
    assert switches2 == [("gemini-4-hydrogen (Key #1)", "gemini-4-hydrogen (Key #2)", "503_key_rotated")]
    assert gw2._is_model_overloaded("gemini-4-hydrogen") is False  # noqa: SLF001

    # Case 3: 2 distinct keys hit persistent 503 on Hydrogen -> fast exit (no 2nd retry on Key #2,
    # Keys #3/#4 not wasted) -> soft 60s cooldown and immediate fallback to gemini-3.8-flash (Key #1)
    called_case3: list[tuple[int, str]] = []

    def _make_case3_cli(key_num: int):
        class _Models:
            async def generate_content(self, *, model: str, contents, config):
                called_case3.append((key_num, model))
                if model == "gemini-4-hydrogen":
                    raise _Error503("503 UNAVAILABLE: overloaded")
                return SimpleNamespace(text='{"status": "ok_flash"}', parsed=None, candidates=[], function_calls=[])

        return SimpleNamespace(aio=SimpleNamespace(models=_Models()))

    settings4 = Settings(GEMINI_API_KEY="k1", GEMINI_API_KEYS="k2,k3,k4", _env_file=None)
    gw3 = GeminiGateway(
        settings=settings4,
        clients_pool=[_make_case3_cli(1), _make_case3_cli(2), _make_case3_cli(3), _make_case3_cli(4)],
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp3, used3, _ = await gw3._invoke_raw(  # noqa: SLF001
        contents="call_all_503",
        config=settings4.resolve_model_config(),
    )
    assert resp3.text == '{"status": "ok_flash"}'
    assert used3 == "gemini-3.8-flash (Key #1)"
    # Key #1 (2 attempts: initial + 1 polite retry) + Key #2 (1 attempt only) -> confirms 503 wave and switches to 3.8-flash!
    assert called_case3 == [
        (1, "gemini-4-hydrogen"),
        (1, "gemini-4-hydrogen"),
        (2, "gemini-4-hydrogen"),
        (1, "gemini-3.8-flash"),
    ]
    assert gw3._is_model_overloaded("gemini-4-hydrogen") is True  # noqa: SLF001


@pytest.mark.asyncio
async def test_gemini_streaming_preserves_thought_signature_stage_tools_and_1536_resize() -> None:
    """
    Verify the 3 anti-503 / anti-timeout optimizations without precision loss:
      1. `generate_content_stream` merges text + `function_call` while fully preserving `thought_signature`,
         `grounding_metadata`, and passing `HttpOptions(timeout=...)` (`X-Server-Timeout`).
      2. `_select_declarations_for_stage` trims Cycle 1 (6 macro + active-zoom tools) while keeping 100% of
         all 12 tools in Cycles 2 (`district`) and 3 (`street`).
      3. `resize_jpeg_bytes_max_side` downsizes images > 1536 px to <= 1536 px for the multi-turn tool loop.
    """
    from google.genai import types as genai_types

    from backend.agents.geo_hypothesizer import _select_declarations_for_stage
    from backend.tools.image_utils import resize_jpeg_bytes_max_side
    from backend.tools.tool_registry import build_default_tool_bundle

    seen_http_timeouts: list[int | None] = []

    class _StreamingModels:
        async def generate_content_stream(self, *, model: str, contents, config):
            http_opts = getattr(config, "http_options", None)
            seen_http_timeouts.append(getattr(http_opts, "timeout", None))

            async def _gen():
                # Chunk 1: internal thought (must be excluded from final text) + start of text
                yield SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=genai_types.Content(
                                role="model",
                                parts=[
                                    genai_types.Part(text="internal reasoning", thought=True),
                                    genai_types.Part.from_text(text='{"city": '),
                                ],
                            ),
                            finish_reason=None,
                            grounding_metadata=SimpleNamespace(
                                grounding_chunks=[SimpleNamespace(web=SimpleNamespace(uri="https://example.org/clue"))]
                            ),
                        )
                    ],
                    prompt_feedback=None,
                    usage_metadata=None,
                )
                # Chunk 2: remaining text + tool call carrying a Google thought_signature
                signed_fc_part = genai_types.Part(
                    function_call=genai_types.FunctionCall(id="fc_1", name="geocode_place", args={"query": "Bled"}),
                    thought_signature=b"signed-bytes-xyz",
                )
                yield SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=genai_types.Content(
                                role="model",
                                parts=[
                                    genai_types.Part.from_text(text='"Bled"}'),
                                    signed_fc_part,
                                ],
                            ),
                            finish_reason="STOP",
                            grounding_metadata=None,
                        )
                    ],
                    prompt_feedback=None,
                    usage_metadata=None,
                )

            return _gen()

    settings = Settings(GEMINI_API_KEY="k1", _env_file=None)
    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_StreamingModels())),
    )
    resp, used_model, _ = await gw._invoke_raw(  # noqa: SLF001
        contents="Streamed analysis",
        config=settings.resolve_model_config(),
        timeout_override_s=45.0,
    )
    assert used_model == "gemini-4-hydrogen"
    assert resp.text == '{"city": "Bled"}'
    assert seen_http_timeouts == [45000]
    assert resp.function_calls is not None and len(resp.function_calls) == 1
    assert resp.function_calls[0].name == "geocode_place"
    # Verify that the Google thought_signature was fully preserved on the candidate Part!
    fc_parts = [p for p in resp.candidates[0].content.parts if getattr(p, "function_call", None) is not None]
    assert len(fc_parts) == 1
    assert fc_parts[0].thought_signature == b"signed-bytes-xyz"
    assert resp.candidates[0].grounding_metadata.grounding_chunks[0].web.uri == "https://example.org/clue"

    # 2. Per-stage tool filtering (Cycle 1 = 6 core macro/zoom/meta tools, Cycles 2 & 3 = all 18 autonomous tools;
    # Google Lens reverse search is strictly user-triggered on-demand and NEVER exposed as an autonomous LLM tool)
    bundle = build_default_tool_bundle(settings)
    c1_tools = _select_declarations_for_stage(bundle.declarations, "region_city")
    c2_tools = _select_declarations_for_stage(bundle.declarations, "district")
    c3_tools = _select_declarations_for_stage(bundle.declarations, "street")
    assert len(c1_tools) == 6
    assert {t.name for t in c1_tools} == {
        "web_search",
        "wiki_lookup",
        "geocode_place",
        "osm_regional_brand_search",
        "zoom_inspect_image",
        "geometa_lookup",
    }
    assert len(c2_tools) == len(bundle.declarations) == 18
    assert len(c3_tools) == len(bundle.declarations) == 18

    # 3. Downsizing <= 1536 px for the multi-turn tool loop
    big_jpg = _make_jpeg(2048, 1536)
    small_jpg = _make_jpeg(1024, 768)
    resized = resize_jpeg_bytes_max_side(big_jpg, max_side=1536)
    with Image.open(io.BytesIO(resized)) as im_res:
        assert max(im_res.size) == 1536
    assert resize_jpeg_bytes_max_side(small_jpg, max_side=1536) == small_jpg


@pytest.mark.asyncio
async def test_gemini_recovery_daily_429_false_positive_httpx2_hydrogen_empty_and_tool_schemas() -> None:
    """
    Verify all recovery fixes for strong Gemini models:
      1. `_is_daily_quota_error` NO LONGER classifies a simple RPM 429 ('Quota exceeded for metric ... limit: 5') as a 15-min daily quota block.
      2. Burst key probing (`probe_and_rank_keys`) is disabled by default in production.
      3. `sub_deadline(..., libre_max_s=140)` returns `None` in Unlimited (Free) time mode.
      4. `httpx2` exceptions (real google-genai 3.6.1 transport) are caught and trigger a clean fallback.
      5. An empty response on Hydrogen with thinking='low' does NOT disable thinking_config (prevents jumping back to HIGH/8192).
      6. `convert_gemini_tools_to_openai` serializes real `types.Schema` parameters of our OSINT/OSM tools.
    """
    import httpx2
    from google.genai import types as genai_types

    from backend.core.gemini_client import _is_daily_quota_error
    from backend.core.openrouter_client import convert_gemini_tools_to_openai
    from backend.tools.tool_registry import build_default_tool_bundle

    # 1. Fixed daily 429 false positive
    rpm_err = RuntimeError(
        "429 RESOURCE_EXHAUSTED: Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 5. Please retry in 14.2s."
    )
    assert _is_daily_quota_error(rpm_err) is False
    assert _is_daily_quota_error(RuntimeError("429 Quota exceeded: GenerateRequestsPerDayPerProjectPerModel")) is True
    assert _is_daily_quota_error(RuntimeError("429 Quota exceeded for metric ..., limit: 0")) is True

    # 2. Burst probing disabled by default in production
    prod_gw = GeminiGateway(settings=Settings(GEMINI_API_KEY="k1", _env_file=None))
    assert prod_gw._enable_key_probing is False  # noqa: SLF001

    # 3. Unlimited mode: sub_deadline always returns None even when libre_max_s is provided
    settings = Settings(GEMINI_API_KEY="k1", _env_file=None)
    store = SessionStore(ttl_seconds=600)
    prep = prepare_investigation_image(_make_jpeg())
    sess = store.create_session(
        filename="unlimited.jpg",
        config=settings.resolve_model_config(),
        original_bytes=prep.original_bytes,
        original_ext=prep.original_ext,
        original_media_type=prep.original_media_type,
        gemini_jpeg_bytes=prep.gemini_jpeg_bytes,
    )
    ctx_libre = AgentContext(
        state=sess.state,
        event_bus=sess.event_bus,
        gateway=prod_gw,
        gemini_image_bytes=prep.gemini_jpeg_bytes,
        deadline_monotonic=None,
    )
    assert ctx_libre.sub_deadline(55.0, reserve_s=16.0, libre_max_s=140.0) is None

    # 4. httpx2 exceptions (TimeoutException & TransportError) cleanly caught
    class _Httpx2FailingPrimary:
        async def generate_content(self, *, model: str, contents, config):
            if model == "gemini-4-hydrogen":
                raise httpx2.ReadTimeout("Simulated httpx2 read timeout")
            return SimpleNamespace(text='{"ok": true}', parsed=None, candidates=[], function_calls=[])

    gw_hx2 = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_Httpx2FailingPrimary())),
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp_hx2, used_hx2, _ = await gw_hx2._invoke_raw(  # noqa: SLF001
        contents="test httpx2",
        config=settings.resolve_model_config(),
        thinking_level="low",
    )
    assert resp_hx2.text == '{"ok": true}'
    assert used_hx2 == "gemini-3.8-flash"

    # 5. Empty response on Hydrogen with thinking='low' must NOT retry Hydrogen without thinking_config
    hydrogen_configs: list[object] = []

    class _EmptyHydrogenLow:
        async def generate_content(self, *, model: str, contents, config):
            if model == "gemini-4-hydrogen":
                hydrogen_configs.append(getattr(config, "thinking_config", None))
                return SimpleNamespace(text="", parsed=None, candidates=[], function_calls=[])
            return SimpleNamespace(text='{"fallback_ok": true}', parsed=None, candidates=[], function_calls=[])

    gw_empty = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_EmptyHydrogenLow())),
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp_emp, used_emp, _ = await gw_empty._invoke_raw(  # noqa: SLF001
        contents="test empty hydrogen",
        config=settings.resolve_model_config(),
        thinking_level="low",
    )
    assert resp_emp.text == '{"fallback_ok": true}'
    assert used_emp == "gemini-3.8-flash"
    assert len(hydrogen_configs) == 1 and hydrogen_configs[0] is not None

    # 6. Conversion of types.Schema definitions for OpenRouter (no more empty properties {})
    bundle = build_default_tool_bundle(settings)
    converted_tools = convert_gemini_tools_to_openai([genai_types.Tool(function_declarations=bundle.declarations)])
    assert converted_tools is not None and len(converted_tools) == len(bundle.declarations)
    geo_tool = next(t for t in converted_tools if t["function"]["name"] == "geocode_place")
    assert geo_tool["function"]["parameters"]["type"] == "object"
    assert "query" in geo_tool["function"]["parameters"]["properties"]
    assert geo_tool["function"]["parameters"]["properties"]["query"]["type"] == "string"


@pytest.mark.asyncio
async def test_probe_runs_only_per_new_photo_and_not_between_cycles() -> None:
    """Verify parallel probing runs at the start of each new photo (Cycle 1), never on /drilldown (Cycles 2+)."""
    probe_calls = 0

    class _ProbeAwareFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            nonlocal probe_calls
            if contents == "Reply ONLY OK.":
                probe_calls += 1
                return SimpleNamespace(text="OK", parsed=None, candidates=[], function_calls=[])
            schema = getattr(config, "response_schema", None)
            name = schema.__name__ if schema is not None else "text"
            if name == "_RawForensicOutput":
                data = {
                    "summary": "European street.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["French"],
                    "ocr_strings": [],
                    "initial_region_hints": ["Lyon, France"],
                    "clues": [],
                }
            elif name == "_RawHypothesesOutput":
                data = {
                    "funnel_zones": [],
                    "candidates": [
                        {
                            "name": "Lyon, France",
                            "country": "France",
                            "city": "Lyon",
                            "lat": 45.764,
                            "lng": 4.8357,
                            "uncertainty_radius_m": 10000.0,
                            "prior_confidence": 0.78,
                            "rationale": "Test cycle",
                            "supporting_clues": [],
                            "source": "visual_reasoning",
                        }
                    ],
                    "planned_overpass_queries": [],
                }
            elif name == "_RawFinalVerdictOutput":
                data = {
                    "best_candidate_id": "c1_cand_01",
                    "lat": 45.764,
                    "lng": 4.8357,
                    "estimated_error_m": 10000.0,
                    "confidence_score": 75,
                    "location_label": "Lyon, France",
                    "country": "France",
                    "city": "Lyon",
                    "summary": "Lyon.",
                    "key_evidence": [],
                    "caveats": [],
                }
            else:
                data = {"elements": []}
            return SimpleNamespace(text=json.dumps(data), parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="k1", GEMINI_API_KEYS="k2", MAX_CYCLES=1)
    gw = GeminiGateway(
        settings=settings,
        clients_pool=[
            SimpleNamespace(aio=SimpleNamespace(models=_ProbeAwareFakeModels())),
            SimpleNamespace(aio=SimpleNamespace(models=_ProbeAwareFakeModels())),
        ],
        enable_key_probing=True,
    )
    store = SessionStore(ttl_seconds=600)
    app = create_app(
        settings=settings,
        gateway=gw,
        session_store=store,
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=ToolBundle(),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Photo #1 -> 1 parallel probe across the 2 keys (2 Tier 1 requests that short-circuit)
        r1 = await client.post("/api/investigate", files={"image": ("p1.jpg", _make_jpeg(), "image/jpeg")})
        assert r1.status_code == 202
        inv1 = r1.json()["investigation_id"]
        s1 = store.get(inv1)
        assert s1 is not None and s1.task is not None
        await s1.task
        assert probe_calls == 2

        # Cycle 2 (drilldown) on the SAME photo -> NO re-probing!
        r_drill = await client.post(
            f"/api/investigations/{inv1}/drilldown",
            json={
                "mode": "continue_zone",
                "target_stage": "district",
                "focus_label": "Lyon",
                "focus_lat": 45.764,
                "focus_lng": 4.8357,
                "focus_radius_m": 12000,
            },
        )
        assert r_drill.status_code == 202
        assert s1.task is not None
        await s1.task
        assert probe_calls == 2

        # Photo #2 (new investigation) -> fresh probe across the 2 keys (+2 Tier 1 requests = 4)!
        r2 = await client.post("/api/investigate", files={"image": ("p2.jpg", _make_jpeg(), "image/jpeg")})
        assert r2.status_code == 202
        s2 = store.get(r2.json()["investigation_id"])
        assert s2 is not None and s2.task is not None
        await s2.task
        assert probe_calls == 4


@pytest.mark.asyncio
async def test_drilldown_endpoint_reuses_forensic_context_for_district_and_street() -> None:
    """Verify the full interactive workflow: Initial investigation (City) -> POST /drilldown (District -> Street) without re-running forensics."""
    forensic_calls = 0
    hypothesizer_prompts: list[str] = []

    class _InteractiveFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            nonlocal forensic_calls
            schema = getattr(config, "response_schema", None)
            name = schema.__name__ if schema is not None else "text"

            if name == "_RawForensicOutput":
                forensic_calls += 1
                data = {
                    "summary": "Roman cortina-brick building, GYD sport 45 and IL RITROVO signs.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["Italian"],
                    "ocr_strings": ["GYD sport", "IL RITROVO", "45"],
                    "initial_region_hints": ["Rome, Italy"],
                    "clues": [
                        {
                            "category": "business_sign",
                            "label": "GYD sport",
                            "description": "Sports shop",
                            "ocr_text": "GYD sport",
                            "geo_implication": "Shop in Rome",
                            "confidence": 0.94,
                            "bbox_2d": [720, 510, 850, 820],
                        }
                    ],
                }
            elif name == "_RawHypothesesOutput":
                prompt_text = str(contents[-1]) if isinstance(contents, list) else str(contents)
                hypothesizer_prompts.append(prompt_text)
                is_street = "FIND THE EXACT ROAD, STREET, OR SPOT" in prompt_text
                data = {
                    "funnel_zones": [
                        {
                            "level": "street" if is_street else "city",
                            "label": "Via Michele Amari 45, Rome" if is_street else "Rome, Italy",
                            "center_lat": 41.8744 if is_street else 41.8933,
                            "center_lng": 12.5159 if is_street else 12.4829,
                            "radius_km": 0.05 if is_street else 12.0,
                        }
                    ],
                    "candidates": [
                        {
                            "name": "Via Michele Amari 45, Rome" if is_street else "Rome (center)",
                            "country": "Italy",
                            "city": "Rome",
                            "street_hint": "Via Michele Amari 45" if is_street else None,
                            "lat": 41.8744 if is_street else 41.8933,
                            "lng": 12.5159 if is_street else 12.4829,
                            "uncertainty_radius_m": 25.0 if is_street else 10000.0,
                            "prior_confidence": 0.9 if is_street else 0.78,
                            "rationale": "Drilldown targeting" if is_street else "Initial city estimate",
                            "supporting_clues": ["clue_01"],
                            "source": "overpass" if is_street else "visual_reasoning",
                        }
                    ],
                    "planned_overpass_queries": [],
                }
            elif name == "_RawFinalVerdictOutput":
                is_second = len(hypothesizer_prompts) >= 2
                data = {
                    "best_candidate_id": "c2_cand_01" if is_second else "c1_cand_01",
                    "lat": 41.8744 if is_second else 41.8933,
                    "lng": 12.5159 if is_second else 12.4829,
                    "estimated_error_m": 25.0 if is_second else 10000.0,
                    "confidence_score": 88 if is_second else 65,
                    "location_label": "Via Michele Amari 45, Rome" if is_second else "Rome, Italy",
                    "country": "Italy",
                    "city": "Rome",
                    "address_or_street": "Via Michele Amari 45" if is_second else None,
                    "summary": "Location refined via drilldown." if is_second else "City identified.",
                    "key_evidence": ["GYD sport", "IL RITROVO"],
                    "caveats": [],
                }
            else:
                data = {}
            return SimpleNamespace(text=json.dumps(data), parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="test-key", MAX_CYCLES=1)
    gw = GeminiGateway(settings=settings, client=SimpleNamespace(aio=SimpleNamespace(models=_InteractiveFakeModels())))
    store = SessionStore(ttl_seconds=600)
    app = create_app(
        settings=settings,
        gateway=gw,
        session_store=store,
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=ToolBundle(),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Initial investigation without EXIF, without street-level coverage, with a 90s time budget
        resp = await client.post(
            "/api/investigate",
            files={"image": ("no_exif.jpg", _make_jpeg(), "image/jpeg")},
            data={
                "model_config": json.dumps(
                    {
                        "thinking_level": "medium",
                        "max_cycles": 1,
                        "time_budget_seconds": 90,
                        "api_keys": ["secret-key-should-never-leak"],
                    }
                )
            },
        )
        assert resp.status_code == 202
        inv_id = resp.json()["investigation_id"]
        assert "secret-key-should-never-leak" not in json.dumps(resp.json())

        session = store.get(inv_id)
        assert session is not None and session.task is not None
        await session.task

        st1 = (await client.get(f"/api/investigations/{inv_id}")).json()
        assert st1["status"] == "completed"
        assert st1["verdict"]["location_label"] == "Rome, Italy"
        assert forensic_calls == 1

        # 2. Interactive drilldown on district -> exact street with thinking_level="xhigh" and 60s budget
        r_drill = await client.post(
            f"/api/investigations/{inv_id}/drilldown",
            json={
                "mode": "continue_zone",
                "target_stage": "street",
                "focus_label": "Appio-Latino / Furio Camillo, Rome",
                "focus_lat": 41.875,
                "focus_lng": 12.515,
                "focus_radius_m": 1500,
                "thinking_level": "xhigh",
                "time_budget_seconds": 60,
            },
        )
        assert r_drill.status_code == 202
        assert session.task is not None
        await session.task

        st2 = (await client.get(f"/api/investigations/{inv_id}")).json()
        assert st2["status"] == "completed"
        assert st2["current_cycle"] == 2
        assert st2["verdict"]["address_or_street"] == "Via Michele Amari 45"
        assert forensic_calls == 1
        assert "Appio-Latino / Furio Camillo, Rome" in hypothesizer_prompts[-1]

        r_exp = await client.get(f"/api/investigations/{inv_id}/export?format=json")
        assert r_exp.status_code == 200
        assert "secret-key-should-never-leak" not in r_exp.text

        # 3. Retry excluding false results then final lock (/finalize)
        r_retry = await client.post(
            f"/api/investigations/{inv_id}/drilldown",
            json={
                "mode": "retry_exclude",
                "target_stage": "street",
                "exclude_current_candidates": True,
                "thinking_level": "high",
                "time_budget_seconds": 45,
            },
        )
        assert r_retry.status_code == 202
        assert session.task is not None
        await session.task

        st3 = (await client.get(f"/api/investigations/{inv_id}")).json()
        assert len(st3["excluded_locations"]) >= 1

        r_fin = await client.post(f"/api/investigations/{inv_id}/finalize", json={})
        assert r_fin.status_code == 200
        assert r_fin.json()["is_final_locked"] is True

        # 4. Roll back one cycle (/rollback-cycle): unlocks and reverts from Cycle 3 -> 2 -> 1
        r_back1 = await client.post(f"/api/investigations/{inv_id}/rollback-cycle")
        assert r_back1.status_code == 200
        b1 = r_back1.json()
        assert b1["current_cycle"] == 2
        assert b1["is_final_locked"] is False
        assert all(c["cycle"] <= 2 for c in b1["candidates"])

        r_back2 = await client.post(f"/api/investigations/{inv_id}/rollback-cycle")
        assert r_back2.status_code == 200
        b2 = r_back2.json()
        assert b2["current_cycle"] == 1
        assert all(c["cycle"] == 1 for c in b2["candidates"])

        # Cannot roll back before Cycle 1
        r_back3 = await client.post(f"/api/investigations/{inv_id}/rollback-cycle")
        assert r_back3.status_code == 400


def test_bellingcat_proximity_ql_zoom_ocr_strip_and_solar_calc() -> None:
    from datetime import datetime, timezone

    from backend.tools.image_utils import build_high_res_bbox_crops_strip
    from backend.tools.osm_geospatial import build_bellingcat_proximity_ql
    from backend.tools.overpass_validator import validate_overpass_ql
    from backend.tools.solar_calc import compute_solar_position

    ql = build_bellingcat_proximity_ql(
        center_lat=41.875,
        center_lng=12.515,
        search_radius_m=1500,
        primary_tag="addr:housenumber=45",
        nearby_tags=["shop", "highway=residential"],
        proximity_m=80,
    )
    assert validate_overpass_ql(ql) == ql

    strip = build_high_res_bbox_crops_strip(
        _make_jpeg(1200, 900),
        [("GYD sport", 720, 510, 850, 820), ("IL RITROVO", 770, 340, 860, 500)],
    )
    assert strip is not None and len(strip) > 1000

    # At solar noon on June 21 in Rome, the sun is high in the South (~180° ±20°, elevation > 65°)
    az, el = compute_solar_position(41.9, 12.5, datetime(2026, 6, 21, 11, 10, tzinfo=timezone.utc))
    assert 150.0 <= az <= 210.0
    assert el > 65.0


@pytest.mark.asyncio
async def test_empty_http_200_response_downgrades_thinking_then_rotates_slot() -> None:
    """Regression: an empty HTTP 200 response (MAX_TOKENS spent on thinking) steps down to thinking_level='low' then switches to fallback."""
    from backend.agents.forensic_extractor import _RawForensicOutput

    key1_configs: list[object] = []

    class _EmptyHydrogenModels:
        async def generate_content(self, *, model: str, contents, config):
            if model == "gemini-4-hydrogen":
                key1_configs.append(config)
                # Simulate an HTTP 200 response where all tokens went to thought=True -> text=""
                return SimpleNamespace(
                    text="",
                    parsed=None,
                    candidates=[
                        SimpleNamespace(
                            finish_reason="MAX_TOKENS",
                            content=SimpleNamespace(parts=[SimpleNamespace(thought=True, text="long internal thought")]),
                        )
                    ],
                    usage_metadata=SimpleNamespace(thoughts_token_count=8192, candidates_token_count=0),
                    function_calls=[],
                )
            valid_payload = {
                "summary": "GYD sport sign #45 in Rome.",
                "estimated_hemisphere": "north",
                "driving_side": "right",
                "detected_languages": ["Italian"],
                "ocr_strings": ["GYD sport", "45"],
                "initial_region_hints": ["Rome, Italy"],
                "clues": [],
            }
            return SimpleNamespace(text=json.dumps(valid_payload), parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="key1")
    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_EmptyHydrogenModels())),
        max_retries_per_model=0,
        base_backoff_seconds=0.01,
    )

    switches: list[tuple[str, str, str]] = []
    parsed, used_model = await gw.generate_structured(
        contents="test forensic",
        response_schema=_RawForensicOutput,
        config=settings.resolve_model_config(),
        thinking_level="high",
        max_output_tokens=8192,
        on_model_switch=lambda fr, to, reason, st, ra: switches.append((fr, to, reason)),
    )

    # 1) Balanced cap 16384 (large enough to avoid MAX_TOKENS in thinking without reserving 65k Free Tier TPM tokens)
    assert getattr(key1_configs[0], "max_output_tokens", None) == 16384
    # 2) A retry with thinking_level="low" was attempted on Hydrogen before switching
    assert len(key1_configs) == 2
    assert getattr(key1_configs[1].thinking_config, "thinking_level", None) in ("low", "LOW")
    # 3) Since Hydrogen still returned empty, cleanly switches to gemini-3.8-flash without a ValueError crash!
    assert used_model == "gemini-3.8-flash"
    assert parsed.summary == "GYD sport sign #45 in Rome."
    assert switches == [("gemini-4-hydrogen", "gemini-3.8-flash", "empty_response_fallback")]


def test_extract_retry_after_parses_google_rpc_retry_delay() -> None:
    from backend.core.gemini_client import _extract_retry_after

    err_rpc = Exception("429 RESOURCE_EXHAUSTED {'details': [{'@type': 'google.rpc.RetryInfo', 'retryDelay': '42s'}]}")
    assert _extract_retry_after(err_rpc) == 42.0
    err_msg = Exception("Please retry in 18.5s.")
    assert _extract_retry_after(err_msg) == 18.5


@pytest.mark.asyncio
async def test_google_search_grounding_429_auto_disables_grounding_and_succeeds_same_model() -> None:
    """Critical regression: if enable_search_grounding=True returns 429 (Free Tier 0 quota), drops GoogleSearch and succeeds on the same model!"""
    from google.genai import types

    seen_tools_per_call: list[list[object]] = []

    class _GroundingBlockedModels:
        async def generate_content(self, *, model: str, contents, config):
            tools = list(getattr(config, "tools", None) or [])
            seen_tools_per_call.append(tools)
            if any(getattr(t, "google_search", None) is not None for t in tools):
                err = Exception("429 RESOURCE_EXHAUSTED: You exceeded your current quota")
                err.code = 429  # type: ignore[attr-defined]
                raise err
            return SimpleNamespace(text='{"funnel_zones": [], "candidates": []}', parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="key1", ENABLE_SEARCH_GROUNDING=True)
    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_GroundingBlockedModels())),
    )
    fn_decl = types.FunctionDeclaration(
        name="web_search",
        description="DuckDuckGo search",
        parameters_json_schema={"type": "object", "properties": {"query": {"type": "string"}}},
    )

    async def _noop_exec(name, args):
        return {"ok": True}

    res = await gw.generate_with_tools(
        initial_contents=["test"],
        config=settings.resolve_model_config(),
        system_instruction="sys",
        function_declarations=[fn_decl],
        tool_executor=_noop_exec,
        max_tool_rounds=1,
    )
    assert res.model_used == "gemini-4-hydrogen"
    assert len(seen_tools_per_call) == 2
    assert any(getattr(t, "google_search", None) is not None for t in seen_tools_per_call[0])
    assert all(getattr(t, "google_search", None) is None for t in seen_tools_per_call[1])
    assert gw._grounding_quota_unavailable is True  # noqa: SLF001


def test_geospy_multi_zone_intersection_and_reverse_image_95_gate() -> None:
    """Verify multi-zone intersection rules out a false capital and reverse image search blocks any score < 95%."""
    from backend.providers.kartaview import KartaViewProvider
    from backend.schemas.investigation import ClueFootprintZone, VisualClue
    from backend.tools.reverse_image import (
        _CandidateVisualHit,
        _RawSingleMatchAudit,
        filter_verified_reverse_matches,
    )
    from backend.tools.spatial_intersection import compute_clue_zone_intersections

    # 1. Bergamo / Lombard Prealps scenario vs Rome false positive
    clues = [
        VisualClue(
            id="c1",
            category="architecture",
            label="Cortina bricks",
            description="Italian facade",
            geo_implication="Central or Northern Italy",
            confidence=0.85,
            regional_zones=[
                ClueFootprintZone(label="Lazio / Rome", center_lat=41.90, center_lng=12.49, radius_km=90, specificity_weight=0.6),
                ClueFootprintZone(label="Eastern Lombardy", center_lat=45.69, center_lng=9.67, radius_km=110, specificity_weight=0.6),
            ],
        ),
        VisualClue(
            id="c2",
            category="topography",
            label="Limestone pre-Alpine foothills to the North",
            description="Steep pre-Alpine relief",
            geo_implication="Lombard / Venetian Prealps",
            confidence=0.92,
            regional_zones=[
                ClueFootprintZone(label="Bergamo-Brescia Prealps", center_lat=45.72, center_lng=9.70, radius_km=65, specificity_weight=0.95),
            ],
        ),
        VisualClue(
            id="c3",
            category="vegetation",
            label="Humid continental pre-Alpine flora",
            description="Chestnuts and low spruces",
            geo_implication="Northern Italy",
            confidence=0.82,
            regional_zones=[
                ClueFootprintZone(label="Italian pre-Alpine arc", center_lat=45.75, center_lng=9.80, radius_km=140, specificity_weight=0.85),
            ],
        ),
        VisualClue(
            id="c4",
            category="bollard",
            label="Lombard provincial SP bollard",
            description="Italian provincial road delineator",
            geo_implication="Province of Bergamo",
            confidence=0.88,
            regional_zones=[
                ClueFootprintZone(label="Province of Bergamo (BG)", center_lat=45.70, center_lng=9.68, radius_km=45, specificity_weight=0.95),
            ],
        ),
    ]

    hotspots = compute_clue_zone_intersections(clues, top_k=2)
    assert len(hotspots) >= 1
    top = hotspots[0]
    assert top.matched_clues_count == 4
    # Peak #1 is centered on Bergamo (~45.7, ~9.7) and NOT on Rome (~41.9, ~12.5)!
    assert 45.2 <= top.center_lat <= 46.2
    assert 9.1 <= top.center_lng <= 10.3

    # 2. Strict >= 95% gate on reverse image search
    cands = [
        _CandidateVisualHit(source="ddgs_images", title="Milan lookalike 91%", page_url="https://ex/1", image_url="https://ex/1.jpg"),
        _CandidateVisualHit(source="wikimedia_commons", title="Exact church in Bergamo", page_url="https://ex/2", image_url="https://ex/2.jpg", lat=45.704, lng=9.662),
    ]
    # A 94% match must be REJECTED!
    rejected_only, best_rej = filter_verified_reverse_matches(
        cands,
        [_RawSingleMatchAudit(candidate_number=1, is_exact_same_physical_place=True, identity_score=94)],
    )
    assert rejected_only == []
    assert best_rej == 94

    # A 97% match with is_exact_same_physical_place=True is ACCEPTED!
    accepted, best_acc = filter_verified_reverse_matches(
        cands,
        [
            _RawSingleMatchAudit(candidate_number=1, is_exact_same_physical_place=False, identity_score=88),
            _RawSingleMatchAudit(candidate_number=2, is_exact_same_physical_place=True, identity_score=97, extracted_location_name="Città Alta, Bergamo"),
        ],
    )
    assert len(accepted) == 1
    assert best_acc == 97
    assert accepted[0]["lat"] == 45.704

    # 3. Free keyless KartaView parsing
    kv_photos = KartaViewProvider.parse_kartaview_response(
        {
            "result": {
                "data": [
                    {
                        "id": "998877",
                        "sequenceId": "1122",
                        "sequenceIndex": "4",
                        "lat": "45.7041",
                        "lng": "9.6621",
                        "heading": "182.5",
                        "fileurlLTh": "//img.openstreetcam.org/998877.jpg",
                        "projection": "PLANE",
                    }
                ]
            }
        },
        center_lat=45.7040,
        center_lng=9.6620,
        radius_m=100,
    )
    assert len(kv_photos) == 1
    assert kv_photos[0].provider == "kartaview"
    assert kv_photos[0].image_url == "https://img.openstreetcam.org/998877.jpg"


def test_pistes_1_2_4_aerial_stitcher_osm_road_geometry_and_dem_horizon() -> None:
    """Mathematically validate Tracks 1 (Centered orthophoto), 2 (Azimuth + OSM curve) and 4 (3D DEM Horizon)."""
    import math

    from backend.tools.aerial_verifier import latlng_to_world_pixels, stitch_centered_orthophoto
    from backend.tools.dem_horizon import (
        ElevationRasterPatch,
        _latlng_to_tile_float,
        compute_skyline_signature,
        decode_terrarium_rgb,
    )
    from backend.tools.osm_geometry_matcher import match_polylines_by_geometry

    # --- Track 1: 560x560 orthophoto stitching centered to sub-pixel accuracy ---
    lat, lng, z = 45.7040, 9.6620, 18
    wx, wy = latlng_to_world_pixels(lat, lng, z)
    tx_c, ty_c = int(wx // 256), int(wy // 256)
    tile_bytes = _make_jpeg(256, 256)
    tiles = {
        (tx, ty): tile_bytes
        for tx in range(tx_c - 1, tx_c + 2)
        for ty in range(ty_c - 1, ty_c + 2)
    }
    ortho = stitch_centered_orthophoto(tiles, lat=lat, lng=lng, zoom=z, crop_size=560, road_azimuth_deg=35.0)
    assert ortho is not None
    with Image.open(io.BytesIO(ortho)) as ortho_img:
        assert ortho_img.size == (560, 560)

    # --- Track 2: OSM vector matcher (road heading due North ~0° curving RIGHT toward North-East + junction) ---
    osm_elements = [
        {
            "type": "way",
            "id": 101,
            "nodes": [1, 2, 3, 4],
            "tags": {"highway": "secondary", "ref": "D 42", "name": "Route de la Crête"},
            "geometry": [
                {"lat": 45.0000, "lon": 5.0000},
                {"lat": 45.0005, "lon": 5.0000},  # ~55 m due North (heading 0°)
                {"lat": 45.0010, "lon": 5.0003},  # begins curving right
                {"lat": 45.0014, "lon": 5.0010},  # clear right curve (~50° ENE)
            ],
        },
        {
            "type": "way",
            "id": 102,
            "nodes": [3, 99],  # shares node 3 -> creates a real junction!
            "tags": {"highway": "unclassified"},
            "geometry": [
                {"lat": 45.0010, "lon": 5.0003},
                {"lat": 45.0010, "lon": 4.9990},
            ],
        },
    ]
    matched_right = match_polylines_by_geometry(
        osm_elements,
        target_azimuth_deg=2.0,
        expected_curve="right",
        require_junction_ahead=True,
    )
    assert len(matched_right) == 1
    assert matched_right[0]["osm_id"] == "way/101"
    assert matched_right[0]["curve"] == "right"
    assert matched_right[0]["has_junction_ahead"] is True

    # If a left curve ('left') is required at heading 2°, this road must NOT match
    matched_left = match_polylines_by_geometry(
        osm_elements,
        target_azimuth_deg=2.0,
        expected_curve="left",
    )
    assert matched_left == []

    # --- Track 4: 3D horizon triangulation on a Terrarium DEM grid ---
    # (128 * 256 + 0 + 0) - 32768 = 0.0 m (sea level)
    assert math.isclose(decode_terrarium_rgb(128, 0, 0), 0.0, abs_tol=1e-3)
    # (133 * 256 + 220 + 0) - 32768 = 1500.0 m
    assert math.isclose(decode_terrarium_rgb(133, 220, 0), 1500.0, abs_tol=1e-3)

    obs_lat, obs_lng = 45.50, 6.50
    xf, yf = _latlng_to_tile_float(obs_lat, obs_lng, 11)
    tx0, ty0 = int(xf) - 1, int(yf) - 1
    w, h = 768, 768
    grid = [200.0] * (w * h)

    # Place a mountain peak rising to 2100 m exactly 3 km due North (heading 0°) of the observer
    peak_lat = obs_lat + (3.0 / 111.32)
    pxf, pyf = _latlng_to_tile_float(peak_lat, obs_lng, 11)
    p_cx, p_cy = int((pxf - tx0) * 256.0), int((pyf - ty0) * 256.0)
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            gx, gy = p_cx + dx, p_cy + dy
            if 0 <= gx < w and 0 <= gy < h:
                grid[gy * w + gx] = 2100.0

    patch = ElevationRasterPatch(zoom=11, tx_min=tx0, ty_min=ty0, width=w, height=h, grid_m=grid)
    sig_north = compute_skyline_signature(patch, obs_lat=obs_lat, obs_lng=obs_lng, heading_deg=0.0)
    sig_south = compute_skyline_signature(patch, obs_lat=obs_lat, obs_lng=obs_lng, heading_deg=180.0)
    assert sig_north is not None and sig_south is not None
    assert sig_north["max_elevation_angle_deg"] > 20.0
    assert sig_north["profile_shape"] == "central_peak"
    assert sig_south["max_elevation_angle_deg"] < 1.0
    assert sig_south["profile_shape"] == "flat"


@pytest.mark.asyncio
async def test_reverse_sample_user_confirmation_and_rejection_endpoint() -> None:
    """Verify the interactive API allowing the user to confirm or reject an AI-ranked reverse image sample."""
    from backend.schemas.investigation import ReverseImageSample

    settings = Settings(GEMINI_API_KEY="test-key")
    store = SessionStore(ttl_seconds=600)
    prep = prepare_investigation_image(_make_jpeg())
    session = store.create_session(
        filename="ternopil.jpg",
        config=settings.resolve_model_config(),
        original_bytes=prep.original_bytes,
        original_ext=prep.original_ext,
        original_media_type=prep.original_media_type,
        gemini_jpeg_bytes=prep.gemini_jpeg_bytes,
    )
    session.state.reverse_image_samples = [
        ReverseImageSample(
            id="rev_1_abc",
            cycle=1,
            source="wikimedia_commons",
            title="Gymnasium Kopernyka Ternopil",
            page_url="https://commons.wikimedia.org/wiki/File:Ternopil.jpg",
            image_url="https://upload.wikimedia.org/t.jpg",
            extracted_location="вулиця Коперника, Тернопіль",
            lat=49.5535,
            lng=25.5948,
            similarity_score=84,
            is_exact_match_95=False,
            ai_rationale="Same corner turret and yellow facade.",
        ),
        ReverseImageSample(
            id="rev_1_false",
            cycle=1,
            source="ddgs_images",
            title="Lviv lookalike",
            page_url="https://example.org/lviv",
            image_url="https://example.org/lviv.jpg",
            extracted_location="Lviv Center",
            lat=49.8397,
            lng=24.0297,
            similarity_score=52,
        ),
    ]

    app = create_app(settings=settings, session_store=store)
    inv_id = session.state.investigation_id
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_conf = await client.post(
            f"/api/investigations/{inv_id}/reverse-samples/rev_1_abc",
            json={"decision": "confirmed"},
        )
        assert r_conf.status_code == 200
        assert r_conf.json()["user_decision"] == "confirmed"

        r_rej = await client.post(
            f"/api/investigations/{inv_id}/reverse-samples/rev_1_false",
            json={"decision": "rejected"},
        )
        assert r_rej.status_code == 200
        assert r_rej.json()["user_decision"] == "rejected"
        assert len(session.state.excluded_locations) == 1


@pytest.mark.asyncio
async def test_multi_photo_upload_proximity_crud_and_agent_forwarding() -> None:
    """Verify uploading additional photos (exact same spot vs < 500 m) before Cycle 1, their CRUD, and forwarding to agents."""
    forensic_calls: list[tuple[int, str]] = []
    hypothesizer_calls: list[tuple[int, str]] = []

    class _MultiPhotoFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            schema = getattr(config, "response_schema", None)
            name = getattr(schema, "__name__", "")
            # Count the number of image Parts (inline_data) sent in contents
            if isinstance(contents, list):
                img_count = sum(1 for item in contents if getattr(item, "inline_data", None) is not None)
                text_parts = [item for item in contents if isinstance(item, str)]
                prompt_text = "\n".join(text_parts)
            else:
                img_count = 0
                prompt_text = str(contents)

            if name == "_RawForensicOutput":
                forensic_calls.append((img_count, prompt_text))
                data = {
                    "summary": "European cobblestone street observed from multiple angles.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["French"],
                    "ocr_strings": ["Boulangerie de la Croix"],
                    "initial_region_hints": ["Lyon, France"],
                    "clues": [
                        {
                            "category": "business_sign",
                            "label": "Boulangerie de la Croix",
                            "description": "Sign visible in Photo #2",
                            "ocr_text": "Boulangerie de la Croix",
                            "geo_implication": "France",
                            "confidence": 0.9,
                            "bbox_2d": [200, 200, 400, 500],
                        }
                    ],
                }
            elif name == "_RawHypothesesOutput":
                hypothesizer_calls.append((img_count, prompt_text))
                is_second = len(hypothesizer_calls) >= 2
                data = {
                    "funnel_zones": [
                        {
                            "level": "district" if is_second else "city",
                            "label": "Croix-Rousse, Lyon" if is_second else "Lyon, France",
                            "center_lat": 45.7742 if is_second else 45.7640,
                            "center_lng": 4.8278 if is_second else 4.8357,
                            "radius_km": 0.8 if is_second else 8.0,
                        }
                    ],
                    "candidates": [
                        {
                            "name": "Croix-Rousse, Lyon" if is_second else "Lyon (center)",
                            "country": "France",
                            "city": "Lyon",
                            "street_hint": "Grande Rue de la Croix-Rousse" if is_second else None,
                            "lat": 45.7742 if is_second else 45.7640,
                            "lng": 4.8278 if is_second else 4.8357,
                            "uncertainty_radius_m": 450.0 if is_second else 6000.0,
                            "prior_confidence": 0.86 if is_second else 0.78,
                            "rationale": "Multi-photo triangulation.",
                            "supporting_clues": ["clue_01"],
                            "source": "visual_reasoning",
                        }
                    ],
                    "planned_overpass_queries": [],
                }
            elif name == "_RawFinalVerdictOutput":
                is_second = len(hypothesizer_calls) >= 2
                data = {
                    "best_candidate_id": "c2_cand_01" if is_second else "c1_cand_01",
                    "lat": 45.7742 if is_second else 45.7640,
                    "lng": 4.8278 if is_second else 4.8357,
                    "estimated_error_m": 450.0 if is_second else 6000.0,
                    "confidence_score": 84 if is_second else 68,
                    "location_label": "Croix-Rousse, Lyon" if is_second else "Lyon, France",
                    "country": "France",
                    "city": "Lyon",
                    "address_or_street": "Grande Rue de la Croix-Rousse" if is_second else None,
                    "summary": "Location triangulated with additional photos.",
                    "key_evidence": ["Boulangerie de la Croix"],
                    "caveats": [],
                }
            else:
                data = {}
            return SimpleNamespace(text=json.dumps(data), parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="test-key", MAX_CYCLES=1)
    gw = GeminiGateway(settings=settings, client=SimpleNamespace(aio=SimpleNamespace(models=_MultiPhotoFakeModels())))
    store = SessionStore(ttl_seconds=600)
    app = create_app(
        settings=settings,
        gateway=gw,
        session_store=store,
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=ToolBundle(),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Initial upload with main photo + 2 additional photos (exact_spot and within_500m)
        resp = await client.post(
            "/api/investigate",
            files=[
                ("image", ("main.jpg", _make_jpeg(640, 480), "image/jpeg")),
                ("extra_images", ("opposite_angle.jpg", _make_jpeg(640, 480), "image/jpeg")),
                ("extra_images", ("nearby_intersection.jpg", _make_jpeg(640, 480), "image/jpeg")),
            ],
            data={
                "model_config": json.dumps({"thinking_level": "low", "max_cycles": 1, "time_budget_seconds": 60}),
                "extra_proximities": json.dumps(["exact_spot", "within_500m"]),
            },
        )
        assert resp.status_code == 202
        inv_id = resp.json()["investigation_id"]
        session = store.get(inv_id)
        assert session is not None and session.task is not None
        await session.task

        st1 = (await client.get(f"/api/investigations/{inv_id}")).json()
        assert st1["status"] == "completed"
        assert len(st1["additional_photos"]) == 2
        assert st1["additional_photos"][0]["proximity"] == "exact_spot"
        assert st1["additional_photos"][1]["proximity"] == "within_500m"

        # Verify additional images are served by the API
        extra0_url = st1["additional_photos"][0]["image_url"]
        r_img = await client.get(extra0_url)
        assert r_img.status_code == 200
        assert r_img.headers["content-type"].startswith("image/")

        # ForensicExtractor and GeoHypothesizer must have received all 3 images + proximity instructions
        assert len(forensic_calls) == 1
        assert forensic_calls[0][0] == 3
        assert "EXACT SAME SPOT" in forensic_calls[0][1]
        assert "WITHIN A 500 M RADIUS" in forensic_calls[0][1]

        assert len(hypothesizer_calls) == 1
        assert hypothesizer_calls[0][0] == 3
        assert "EXACT SAME SPOT" in hypothesizer_calls[0][1]
        assert "WITHIN A 500 M RADIUS" in hypothesizer_calls[0][1]

        # 2. Between-cycle CRUD: add a 3rd extra photo, update proximity, delete the 1st extra photo
        r_add = await client.post(
            f"/api/investigations/{inv_id}/extra-photos",
            files={"image": ("facade_detail.jpg", _make_jpeg(500, 400), "image/jpeg")},
            data={"proximity": "within_500m"},
        )
        assert r_add.status_code == 201
        added = r_add.json()
        assert added["proximity"] == "within_500m"

        r_patch = await client.patch(
            f"/api/investigations/{inv_id}/extra-photos/{added['id']}",
            json={"proximity": "exact_spot"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["proximity"] == "exact_spot"

        first_extra_id = st1["additional_photos"][0]["id"]
        r_del = await client.delete(f"/api/investigations/{inv_id}/extra-photos/{first_extra_id}")
        assert r_del.status_code == 200
        assert r_del.json()["removed"] is True
        assert len(session.state.additional_photos) == 2

        # 3. Trigger Cycle 2 (/drilldown) -> must forward the new photo with its updated proximity
        r_drill = await client.post(
            f"/api/investigations/{inv_id}/drilldown",
            json={
                "mode": "continue_zone",
                "target_stage": "district",
                "focus_label": "Lyon, France",
                "focus_lat": 45.7640,
                "focus_lng": 4.8357,
                "focus_radius_m": 6000,
                "thinking_level": "low",
                "time_budget_seconds": 60,
            },
        )
        assert r_drill.status_code == 202
        assert session.task is not None
        await session.task

        assert len(hypothesizer_calls) >= 2
        last_img_count, last_prompt = hypothesizer_calls[-1]
        assert last_img_count == 3  # main + nearby_intersection (within_500m) + facade_detail (exact_spot)
        assert "facade_detail.jpg" in last_prompt
        assert "opposite_angle.jpg" not in last_prompt
        assert "EXACT SAME SPOT" in last_prompt


@pytest.mark.asyncio
async def test_admin_boundaries_search_hover_cache_and_winding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify region & city search/hover (/api/geo/*), RFC 7946 CCW winding, and 0 ms spatial cache."""
    from backend.tools import admin_boundaries as ab

    ab.clear_admin_boundary_caches()

    # 1. RFC 7946 winding: a clockwise (CW) ring must be reversed to counter-clockwise (CCW) for MapLibre 3D Globe
    cw_square = {
        "type": "Polygon",
        "coordinates": [[[4.75, 45.70], [4.75, 45.82], [4.92, 45.82], [4.92, 45.70], [4.75, 45.70]]],
    }
    cleaned = ab.simplify_geojson_geometry(cw_square)
    assert cleaned is not None
    assert cleaned["type"] == "Polygon"
    assert ab._ring_signed_area(cleaned["coordinates"][0]) > 0.0  # noqa: SLF001
    assert ab.point_in_geojson(4.83, 45.76, cleaned) is True
    assert ab.point_in_geojson(2.35, 48.85, cleaned) is False

    # 2. Mock Nominatim HTTP to test /api/geo/search-areas and /api/geo/area-at + spatial cache
    http_calls = {"search": 0, "reverse": 0}

    async def _no_wait() -> None:
        return None

    monkeypatch.setattr(ab, "_acquire_nominatim_slot", _no_wait)

    class _FakeResp:
        def __init__(self, payload: object, status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def json(self) -> object:
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, params: dict | None = None):
            if "nominatim" in url and "search" in url:
                http_calls["search"] += 1
                return _FakeResp(
                    [
                        {
                            "osm_type": "relation",
                            "osm_id": 120965,
                            "class": "boundary",
                            "type": "administrative",
                            "addresstype": "city",
                            "place_rank": 16,
                            "name": "Lyon",
                            "display_name": "Lyon, Auvergne-Rhône-Alpes, France",
                            "lat": "45.757814",
                            "lon": "4.832011",
                            "boundingbox": ["45.7073", "45.8082", "4.7718", "4.8984"],
                            "address": {
                                "city": "Lyon",
                                "state": "Auvergne-Rhône-Alpes",
                                "country": "France",
                            },
                            "geojson": cw_square,
                        }
                    ]
                )
            if "nominatim" in url and "reverse" in url:
                http_calls["reverse"] += 1
                return _FakeResp(
                    {
                        "osm_type": "relation",
                        "osm_id": 3792877,
                        "class": "boundary",
                        "type": "administrative",
                        "addresstype": "state",
                        "place_rank": 8,
                        "name": "Auvergne-Rhône-Alpes",
                        "display_name": "Auvergne-Rhône-Alpes, France",
                        "lat": "45.5",
                        "lon": "4.5",
                        "boundingbox": ["44.1", "46.8", "2.1", "7.2"],
                        "address": {"state": "Auvergne-Rhône-Alpes", "country": "France"},
                        "geojson": {
                            "type": "Polygon",
                            "coordinates": [[[2.1, 44.1], [7.2, 44.1], [7.2, 46.8], [2.1, 46.8], [2.1, 44.1]]],
                        },
                    }
                )
            return _FakeResp({}, status_code=404)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(ab.httpx, "AsyncClient", _FakeAsyncClient)

    app = create_app(settings=Settings(GEMINI_API_KEY="test-key"))
    transport = httpx.ASGITransport(app=app)
    async with real_async_client(transport=transport, base_url="http://test") as client:
        r_search = await client.get("/api/geo/search-areas", params={"q": "Lyon", "scope": "city"})
        assert r_search.status_code == 200
        areas = r_search.json()["areas"]
        assert len(areas) == 1
        assert areas[0]["short_name"] == "Lyon"
        assert areas[0]["area_type"] == "city"
        assert areas[0]["geojson"]["type"] == "Polygon"

        # 1st hover in Auvergne-Rhône-Alpes -> Nominatim reverse lookup
        r_hover1 = await client.get(
            "/api/geo/area-at",
            params={"lat": 45.75, "lng": 4.83, "scope": "region", "zoom": 6.0},
        )
        assert r_hover1.status_code == 200
        area1 = r_hover1.json()["area"]
        assert area1 is not None and area1["short_name"] == "Auvergne-Rhône-Alpes"
        assert http_calls["reverse"] == 1

        # 2nd hover on another point in the SAME region -> must hit spatial cache (0 network calls!)
        r_hover2 = await client.get(
            "/api/geo/area-at",
            params={"lat": 45.20, "lng": 5.70, "scope": "region", "zoom": 6.0},
        )
        assert r_hover2.status_code == 200
        area2 = r_hover2.json()["area"]
        assert area2 is not None and area2["short_name"] == "Auvergne-Rhône-Alpes"
        assert area2["source"] == "cache"
        assert http_calls["reverse"] == 1

    ab.clear_admin_boundary_caches()


@pytest.mark.asyncio
async def test_specific_search_predefined_area_with_photo_stack_pipeline() -> None:
    """Verify that a Specific Search (predefined region or city + photo stack + unlimited time) natively starts at Cycle 2 (Venn) and proceeds to Cycle 3."""
    forensic_prompts: list[tuple[int, str]] = []
    venn_calls: list[str] = []
    hypothesizer_prompts: list[str] = []

    class _SpecificSearchFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            schema = getattr(config, "response_schema", None)
            name = getattr(schema, "__name__", "")
            if isinstance(contents, list):
                img_count = sum(1 for item in contents if getattr(item, "inline_data", None) is not None)
                prompt_text = "\n".join(item for item in contents if isinstance(item, str))
            else:
                img_count = 0
                prompt_text = str(contents)

            if name == "_RawForensicOutput":
                forensic_prompts.append((img_count, prompt_text))
                data = {
                    "summary": "Ochre facades and traboule typical of the region.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["French"],
                    "ocr_strings": ["Rue Saint-Jean"],
                    "initial_region_hints": ["Auvergne-Rhône-Alpes, France"],
                    "clues": [
                        {
                            "category": "architecture",
                            "label": "Ochre Renaissance facade",
                            "description": "Old Lyon architecture",
                            "ocr_text": None,
                            "geo_implication": "Vieux Lyon",
                            "confidence": 0.92,
                            "bbox_2d": [100, 100, 700, 600],
                        }
                    ],
                }
            elif name == "_RawCycle2ElementZonesOutput":
                venn_calls.append(prompt_text)
                data = {
                    "elements": [
                        {
                            "clue_id": "clue_01",
                            "label": "Ochre Renaissance facades",
                            "category": "architecture",
                            "specificity_weight": 0.9,
                            "rationale": "Historic Lyon district",
                            "lobes": [
                                {
                                    "center_lat": 45.7625,
                                    "center_lng": 4.8273,
                                    "semi_major_km": 18.0,
                                    "semi_minor_km": 12.0,
                                    "azimuth_deg": 10.0,
                                }
                            ],
                        }
                    ]
                }
            elif name == "_RawHypothesesOutput":
                hypothesizer_prompts.append(prompt_text)
                data = {
                    "funnel_zones": [
                        {
                            "level": "district",
                            "label": "Vieux Lyon, Lyon",
                            "center_lat": 45.7625,
                            "center_lng": 4.8273,
                            "radius_km": 0.9,
                        }
                    ],
                    "candidates": [
                        {
                            "name": "Vieux Lyon (5th arrondissement)",
                            "country": "France",
                            "region": "Auvergne-Rhône-Alpes",
                            "city": "Lyon",
                            "street_hint": "Rue Saint-Jean",
                            "lat": 45.7625,
                            "lng": 4.8273,
                            "uncertainty_radius_m": 650.0,
                            "prior_confidence": 0.89,
                            "rationale": "Targeted from Cycle 2 inside the predefined region.",
                            "supporting_clues": ["clue_01"],
                            "source": "zone_intersection",
                        }
                    ],
                    "planned_overpass_queries": [],
                }
            elif name == "_RawFinalVerdictOutput":
                data = {
                    "best_candidate_id": "c2_cand_01",
                    "lat": 45.7625,
                    "lng": 4.8273,
                    "estimated_error_m": 650.0,
                    "confidence_score": 87,
                    "location_label": "Vieux Lyon, Lyon",
                    "country": "France",
                    "region": "Auvergne-Rhône-Alpes",
                    "city": "Lyon",
                    "address_or_street": "Rue Saint-Jean",
                    "summary": "Located in Vieux Lyon via Specific Search (Cycle 2).",
                    "key_evidence": ["Ochre Renaissance facade"],
                    "caveats": [],
                }
            else:
                data = {}
            return SimpleNamespace(text=json.dumps(data), parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="test-key", MAX_CYCLES=1)
    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_SpecificSearchFakeModels())),
    )
    store = SessionStore(ttl_seconds=600)
    app = create_app(
        settings=settings,
        gateway=gw,
        session_store=store,
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=ToolBundle(),
    )

    # Explicitly test a REGION (radius > 100 km) in UNLIMITED time mode (time_budget_seconds=None):
    # must still start directly at Cycle 2 with the Venn diagram!
    predefined_region = {
        "id": "osm:relation:3792877",
        "label": "Auvergne-Rhône-Alpes, France",
        "short_name": "Auvergne-Rhône-Alpes",
        "area_type": "region",
        "country": "France",
        "region": "Auvergne-Rhône-Alpes",
        "city": None,
        "lat": 45.5,
        "lng": 4.8,
        "radius_m": 165000.0,
        "bbox": [2.1, 44.1, 7.2, 46.8],
        "geojson": {
            "type": "Polygon",
            "coordinates": [[[2.1, 44.1], [7.2, 44.1], [7.2, 46.8], [2.1, 46.8], [2.1, 44.1]]],
        },
    }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/investigate",
            files=[
                ("image", ("stack_1.jpg", _make_jpeg(640, 480), "image/jpeg")),
                ("extra_images", ("stack_2.jpg", _make_jpeg(640, 480), "image/jpeg")),
            ],
            data={
                "model_config": json.dumps({"thinking_level": "low", "max_cycles": 1, "time_budget_seconds": None}),
                "extra_proximities": json.dumps(["exact_spot"]),
                "predefined_area": json.dumps(predefined_region),
            },
        )
        assert resp.status_code == 202
        inv_id = resp.json()["investigation_id"]
        assert resp.json()["resolved_config"]["time_budget_seconds"] is None
        session = store.get(inv_id)
        assert session is not None and session.task is not None
        await session.task

        st = (await client.get(f"/api/investigations/{inv_id}")).json()
        assert st["status"] == "completed"
        assert st["current_cycle"] == 2  # Specific Search ALWAYS starts at Cycle 2!
        assert st["predefined_area"]["short_name"] == "Auvergne-Rhône-Alpes"
        assert st["predefined_area"]["area_type"] == "region"
        assert len(st["additional_photos"]) == 1
        assert all(c["cycle"] == 2 for c in st["candidates"])

        # Cannot roll back to Cycle 1 (Cycle 2 is the initial cycle for Specific Search)
        r_rb = await client.post(f"/api/investigations/{inv_id}/rollback-cycle")
        assert r_rb.status_code == 400

        # ForensicExtractor must have received both photos + the Predefined Region directive
        assert len(forensic_prompts) == 1
        assert forensic_prompts[0][0] == 2
        assert "PREDEFINED REGION / AREA" in forensic_prompts[0][1]
        assert "Auvergne-Rhône-Alpes, France" in forensic_prompts[0][1]

        # Specific Search => Cycle 2 Venn executed immediately inside the region!
        assert len(venn_calls) == 1
        assert "Auvergne-Rhône-Alpes, France" in venn_calls[0]
        assert len(hypothesizer_prompts) == 1
        assert "REGION TRIANGULATION DIRECTIVE" in hypothesizer_prompts[0]

        # Markdown export mentions the predefined area
        r_md = await client.get(f"/api/investigations/{inv_id}/export?format=markdown")
        assert r_md.status_code == 200
        assert "Auvergne-Rhône-Alpes, France" in r_md.text


@pytest.mark.asyncio
async def test_libre_mode_never_raises_budget_exceeded_error_across_fallback_chain() -> None:
    """Regression: in unlimited time mode (deadline_monotonic=None), even in prod (_injected_clients=None), no cycle time budget error occurs."""
    from backend.core.gemini_client import GeminiBudgetExceededError
    from backend.schemas.models import ModelConfigOverride

    seen_models: list[str] = []

    class _SlowPrimaryFastFallback:
        async def generate_content(self, *, model: str, contents, config):
            seen_models.append(model)
            if model == "gemini-4-hydrogen":
                raise asyncio.TimeoutError()
            return SimpleNamespace(text="ok-from-fallback", parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="test-key")
    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_SlowPrimaryFastFallback()))
    gw = GeminiGateway(
        settings=settings,
        call_timeout_seconds=0.1,
    )
    gw._resolve_client_pool = lambda api_keys=None: [(1, fake_client)]  # type: ignore[method-assign]
    cfg = settings.resolve_model_config(
        ModelConfigOverride(
            reasoning_model="gemini-4-hydrogen",
            fallback_model="gemini-3.8-flash",
            fast_model="gemini-3.5-flash-lite",
            thinking_level="high",
            time_budget_seconds=None,
        )
    )
    try:
        resp, model_used, _ = await gw._invoke_raw(  # noqa: SLF001
            contents="test unlimited mode",
            config=cfg,
            role="reasoning",
            thinking_level="high",
            deadline_monotonic=None,
        )
    except GeminiBudgetExceededError as exc:
        pytest.fail(f"Unlimited mode must NEVER raise GeminiBudgetExceededError: {exc}")

    assert resp.text == "ok-from-fallback"
    assert "gemini-3.8-flash" in model_used
    assert "gemini-4-hydrogen" in seen_models


@pytest.mark.asyncio
async def test_smart_role_split_reserves_reasoning_models_for_hypothesizer() -> None:
    """Track 3: forensic extraction and final verdict run on fast_model, reserving 100% of the strong model for GeoHypothesizer."""
    calls_by_schema: list[tuple[str, str]] = []

    class _RoleTrackingModels:
        async def generate_content(self, *, model: str, contents, config):
            schema = getattr(config, "response_schema", None)
            name = getattr(schema, "__name__", "text")
            calls_by_schema.append((name, model))
            if name == "_RawForensicOutput":
                data = {
                    "summary": "French urban street.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["French"],
                    "ocr_strings": ["Pharmacie"],
                    "initial_region_hints": ["Bordeaux, France"],
                    "clues": [
                        {
                            "category": "business_sign",
                            "label": "Pharmacie",
                            "description": "Green cross",
                            "ocr_text": "Pharmacie",
                            "geo_implication": "France",
                            "confidence": 0.9,
                            "bbox_2d": [100, 100, 300, 300],
                        }
                    ],
                }
            elif name == "_RawHypothesesOutput":
                data = {
                    "funnel_zones": [
                        {"level": "city", "label": "Bordeaux, France", "center_lat": 44.8378, "center_lng": -0.5792, "radius_km": 6.0}
                    ],
                    "candidates": [
                        {
                            "name": "Bordeaux Center",
                            "country": "France",
                            "city": "Bordeaux",
                            "lat": 44.8378,
                            "lng": -0.5792,
                            "uncertainty_radius_m": 4500.0,
                            "prior_confidence": 0.82,
                            "rationale": "Triangulation on strong model.",
                            "supporting_clues": ["clue_01"],
                            "source": "visual_reasoning",
                        }
                    ],
                    "planned_overpass_queries": [],
                }
            elif name == "_RawFinalVerdictOutput":
                data = {
                    "best_candidate_id": "c1_cand_01",
                    "lat": 44.8378,
                    "lng": -0.5792,
                    "estimated_error_m": 4500.0,
                    "confidence_score": 80,
                    "location_label": "Bordeaux, France",
                    "country": "France",
                    "city": "Bordeaux",
                    "summary": "Consolidated verdict.",
                    "key_evidence": ["Pharmacie"],
                    "caveats": [],
                }
            else:
                data = {}
            return SimpleNamespace(text=json.dumps(data), parsed=None, candidates=[], function_calls=[])

    settings = Settings(GEMINI_API_KEY="test-key", MAX_CYCLES=1)
    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_RoleTrackingModels())),
    )
    store = SessionStore(ttl_seconds=600)
    app = create_app(
        settings=settings,
        gateway=gw,
        session_store=store,
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=ToolBundle(),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/investigate",
            files={"image": ("street.jpg", _make_jpeg(600, 450), "image/jpeg")},
            data={"model_config": json.dumps({"thinking_level": "medium", "max_cycles": 1})},
        )
        assert resp.status_code == 202
        inv_id = resp.json()["investigation_id"]
        session = store.get(inv_id)
        assert session is not None and session.task is not None
        await session.task

    model_by_schema = dict(calls_by_schema)
    assert model_by_schema["_RawForensicOutput"] == "gemini-3.5-flash-lite"
    assert model_by_schema["_RawHypothesesOutput"] == "gemini-4-hydrogen"
    assert model_by_schema["_RawFinalVerdictOutput"] == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_openrouter_only_investigation_tool_calling_and_live_catalog() -> None:
    """Validate a full 100% OpenRouter investigation (0 Gemini keys), multi-turn tool calling, <think> stripping, and live catalog."""
    from google.genai import types as genai_types

    from backend.core.openrouter_client import clear_openrouter_models_cache

    clear_openrouter_models_cache()
    recorded_or_requests: list[dict[str, object]] = []
    tool_invocations: list[tuple[str, dict[str, object]]] = []
    secret_or_key = "or-dummy-unit-test-token-999"

    def _mock_openrouter_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "nvidia/nemotron-3.5-super-vl:free",
                            "name": "NVIDIA: Nemotron 3.5 Super VL (free)",
                            "architecture": {"input_modalities": ["text", "image"], "modality": "text+image->text"},
                            "pricing": {"prompt": "0", "completion": "0"},
                            "supported_parameters": ["reasoning", "tools", "response_format"],
                            "context_length": 131072,
                        },
                        {
                            "id": "text-only/no-vision:free",
                            "name": "Text Only Model",
                            "architecture": {"input_modalities": ["text"], "modality": "text->text"},
                            "pricing": {"prompt": "0", "completion": "0"},
                            "supported_parameters": ["reasoning"],
                            "context_length": 64000,
                        },
                    ]
                },
            )

        assert request.headers.get("authorization") == f"Bearer {secret_or_key}"
        payload = json.loads(request.content.decode("utf-8"))
        recorded_or_requests.append(payload)
        sys_txt = " ".join(
            str(m.get("content") or "") for m in payload.get("messages", []) if m.get("role") == "system"
        )
        has_tools_param = bool(payload.get("tools"))
        has_tool_result_msg = any(m.get("role") == "tool" for m in payload.get("messages", []))

        # 1. Forensic extraction (multimodal image_url)
        if "_RawForensicOutput" in sys_txt:
            user_msgs = [m for m in payload["messages"] if m.get("role") == "user"]
            assert isinstance(user_msgs[0]["content"], list)
            assert any(
                p.get("type") == "image_url" and str(p["image_url"]["url"]).startswith("data:image/jpeg;base64,")
                for p in user_msgs[0]["content"]
            )
            body_json = json.dumps(
                {
                    "summary": "Swiss alpine facade with clock tower and cobblestones.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["German"],
                    "ocr_strings": ["Zytglogge"],
                    "initial_region_hints": ["Bern, Switzerland"],
                    "clues": [
                        {
                            "category": "landmark",
                            "label": "Zytglogge clock tower",
                            "description": "Medieval tower",
                            "ocr_text": "Zytglogge",
                            "geo_implication": "Bern, Switzerland",
                            "confidence": 0.94,
                            "bbox_2d": [120, 220, 680, 560],
                        }
                    ],
                }
            )
            return httpx.Response(
                200,
                json={
                    "model": payload["model"],
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": f"<think>Alpine analysis</think>{body_json}"}}],
                },
            )

        # 2. OpenRouter Tool Calling Loop (Turn 1 -> calls geocode_place; Turn 2 -> concludes with JSON)
        if has_tools_param and not has_tool_result_msg:
            return httpx.Response(
                200,
                json={
                    "model": payload["model"],
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_or_geo_1",
                                        "type": "function",
                                        "function": {
                                            "name": "geocode_place",
                                            "arguments": json.dumps({"query": "Zytglogge, Bern, Switzerland"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )

        if has_tool_result_msg or "_RawHypothesesOutput" in sys_txt:
            if has_tool_result_msg:
                tool_msg = next(m for m in payload["messages"] if m.get("role") == "tool")
                assert tool_msg["tool_call_id"] == "call_or_geo_1"
            hyp_json = json.dumps(
                {
                    "funnel_zones": [
                        {"level": "city", "label": "Bern, Switzerland", "center_lat": 46.9480, "center_lng": 7.4478, "radius_km": 4.0}
                    ],
                    "candidates": [
                        {
                            "name": "Zytglogge, Bern",
                            "country": "Switzerland",
                            "city": "Bern",
                            "street_hint": "Kramgasse",
                            "lat": 46.9480,
                            "lng": 7.4478,
                            "uncertainty_radius_m": 250.0,
                            "prior_confidence": 0.92,
                            "rationale": "Zytglogge tower confirmed via geocode_place.",
                            "supporting_clues": ["clue_01"],
                            "source": "nominatim",
                        }
                    ],
                    "planned_overpass_queries": [],
                }
            )
            return httpx.Response(
                200,
                json={
                    "model": payload["model"],
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": hyp_json}}],
                },
            )

        # 3. Final verdict
        verdict_json = json.dumps(
            {
                "best_candidate_id": "c1_cand_01",
                "lat": 46.9480,
                "lng": 7.4478,
                "estimated_error_m": 250.0,
                "confidence_score": 91,
                "location_label": "Zytglogge, Bern, Switzerland",
                "country": "Switzerland",
                "city": "Bern",
                "address_or_street": "Kramgasse",
                "summary": "Located via OpenRouter Vision with geocode_place tool.",
                "key_evidence": ["Zytglogge"],
                "caveats": [],
            }
        )
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": verdict_json}}],
            },
        )

    async def _fake_geocode(args: dict[str, object], _ctx: object) -> dict[str, object]:
        tool_invocations.append(("geocode_place", dict(args)))
        return {"places": [{"name": "Zytglogge, Bern", "lat": 46.9480, "lng": 7.4478}]}

    fake_bundle = ToolBundle(
        declarations=[
            genai_types.FunctionDeclaration(
                name="geocode_place",
                description="Geocode a location",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            )
        ],
        handlers={"geocode_place": _fake_geocode},
    )

    or_mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_openrouter_handler))
    settings = Settings(GEMINI_API_KEY="", GEMINI_API_KEYS="", OPENROUTER_API_KEY="", MAX_CYCLES=1, _env_file=None)
    gw = GeminiGateway(settings=settings, openrouter_http_client=or_mock_client)
    store = SessionStore(ttl_seconds=600)
    app = create_app(
        settings=settings,
        gateway=gw,
        session_store=store,
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=fake_bundle,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Verify live OpenRouter Vision catalog (filters out text-only models)
        r_or_models = await client.get("/api/openrouter/models?refresh=true")
        assert r_or_models.status_code == 200
        or_ids = {m["id"] for m in r_or_models.json()["models"]}
        assert "nvidia/nemotron-3.5-super-vl:free" in or_ids
        assert "text-only/no-vision:free" not in or_ids

        # Run a full investigation WITH 0 Gemini keys and ONLY an OpenRouter key
        resp = await client.post(
            "/api/investigate",
            files={"image": ("bern.jpg", _make_jpeg(600, 450), "image/jpeg")},
            data={
                "model_config": json.dumps(
                    {
                        "reasoning_model": "nvidia/nemotron-3.5-super-vl:free",
                        "thinking_level": "medium",
                        "max_cycles": 1,
                        "openrouter_api_keys": [secret_or_key],
                    }
                )
            },
        )
        assert resp.status_code == 202
        inv_id = resp.json()["investigation_id"]
        session = store.get(inv_id)
        assert session is not None and session.task is not None
        await session.task

        state_resp = await client.get(f"/api/investigations/{inv_id}")
        assert state_resp.status_code == 200
        state_json = state_resp.text
        assert secret_or_key not in state_json
        state_data = state_resp.json()
        assert state_data["status"] == "completed"
        assert state_data["verdict"]["city"] == "Bern"

        exp_json = await client.get(f"/api/investigations/{inv_id}/export?format=json")
        exp_md = await client.get(f"/api/investigations/{inv_id}/export?format=markdown")
        assert secret_or_key not in exp_json.text
        assert secret_or_key not in exp_md.text

    await or_mock_client.aclose()
    assert len(tool_invocations) == 1
    assert tool_invocations[0][0] == "geocode_place"
    assert any(req["model"] == "nvidia/nemotron-3.5-super-vl:free" for req in recorded_or_requests)


@pytest.mark.asyncio
async def test_gemini_503_auto_falls_back_to_openrouter_strong_vision_before_flash_lite() -> None:
    """In hybrid mode (Gemini + OpenRouter), if Hydrogen and 3.8-Flash return 503, fall back to strong OpenRouter Vision BEFORE flash-lite."""
    from pydantic import BaseModel

    class _SimpleGeoSchema(BaseModel):
        city: str
        confidence: int

    gemini_models_called: list[str] = []
    openrouter_models_called: list[str] = []
    switches: list[tuple[str, str, str]] = []

    class _FailingStrongGeminiModels:
        async def generate_content(self, *, model: str, contents, config):
            gemini_models_called.append(model)
            if model in ("gemini-4-hydrogen", "gemini-3.8-flash"):
                raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")
            return SimpleNamespace(
                text=json.dumps({"city": "FlashLiteCity", "confidence": 40}),
                parsed=None,
                candidates=[],
                function_calls=[],
            )

    def _or_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        openrouter_models_called.append(str(payload["model"]))
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"city": "OpenRouterStrongCity", "confidence": 93}),
                        },
                    }
                ],
            },
        )

    or_mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_or_handler))
    settings = Settings(GEMINI_API_KEY="gem-key", OPENROUTER_API_KEY="or-dummy-hybrid-token", _env_file=None)
    gw = GeminiGateway(
        settings=settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_FailingStrongGeminiModels())),
        openrouter_http_client=or_mock_client,
        max_retries_per_model=1,
        base_backoff_seconds=0.01,
    )
    cfg = settings.resolve_model_config()

    # 1. 'reasoning' role: Hydrogen (503) -> 3.8-Flash (503) -> OpenRouter Nemotron Vision (SUCCESS, flash-lite never called!)
    parsed, model_used = await gw.generate_structured(
        contents="Analyze this scene",
        response_schema=_SimpleGeoSchema,
        config=cfg,
        role="reasoning",
        thinking_level="medium",
        on_model_switch=lambda f, t, r, _s, _ra: switches.append((f, t, r)),
    )
    assert parsed.city == "OpenRouterStrongCity"
    assert parsed.confidence == 93
    assert "nvidia/nemotron-3.5-super-vl:free" in model_used
    assert "OpenRouter" in model_used
    assert "gemini-3.5-flash-lite" not in gemini_models_called
    assert openrouter_models_called == ["nvidia/nemotron-3.5-super-vl:free"]

    # 2. 'fast' role (forensic Pass 1): stays on gemini-3.5-flash-lite to save OpenRouter quota!
    fast_parsed, fast_model = await gw.generate_structured(
        contents="Fast extraction",
        response_schema=_SimpleGeoSchema,
        config=cfg,
        role="fast",
        thinking_level="low",
    )
    assert fast_parsed.city == "FlashLiteCity"
    assert fast_model == "gemini-3.5-flash-lite"
    assert len(openrouter_models_called) == 1

    await or_mock_client.aclose()


@pytest.mark.asyncio
async def test_nemotron_timeout_jumps_to_horizontal_gemini_chain_and_sanitizes_thought_signature() -> None:
    """
    Regression from field tests:
      1. Only `nvidia/nemotron-3.5-super-vl:free` is attempted on OpenRouter (no drop to gemma/qwen/openrouter-free).
      2. On Nemotron timeout, immediately jumps to the horizontal Gemini chain starting from `gemini-4-hydrogen`
         (Key #1 -> Key #2), then `gemini-3.8-flash` (Key #1 -> Key #2).
      3. If turn 1 executed a tool call on OpenRouter (without `thought_signature`), resuming on Gemini at turn 2
         converts the unsigned history into a text summary so HTTP 400 `missing thought_signature` is NEVER triggered.
    """
    from google.genai import types as genai_types

    or_models_called: list[str] = []
    gemini_attempts: list[tuple[int, str]] = []
    or_call_counter = 0

    def _or_handler(request: httpx.Request) -> httpx.Response:
        nonlocal or_call_counter
        or_call_counter += 1
        payload = json.loads(request.content.decode("utf-8"))
        or_models_called.append(str(payload["model"]))
        # Verify reasoning effort on :free is capped at "medium" (never blocking "high")
        if "reasoning" in payload:
            assert payload["reasoning"]["effort"] in ("low", "medium")
        if or_call_counter == 1:
            # Turn 1: Nemotron replies with a tool call (without Google thought_signature)
            return httpx.Response(
                200,
                json={
                    "model": payload["model"],
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_nemotron_1",
                                        "type": "function",
                                        "function": {
                                            "name": "geocode_place",
                                            "arguments": json.dumps({"query": "Lauterbrunnen, Switzerland"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        # Turn 2: Nemotron times out -> must switch DIRECTLY to the horizontal Gemini chain!
        raise httpx.ReadTimeout("Simulated Nemotron read timeout")

    def _make_gemini_key_client(key_idx: int):
        class _KeyModels:
            async def generate_content(self, *, model: str, contents, config):
                gemini_attempts.append((key_idx, model))
                # Verify NO unsigned function_call Part is sent to Gemini (otherwise HTTP 400)
                if isinstance(contents, list):
                    for item in contents:
                        for part in getattr(item, "parts", None) or []:
                            fc = getattr(part, "function_call", None)
                            if fc is not None:
                                assert getattr(part, "thought_signature", None), (
                                    "Gemini must never receive a function_call without a thought_signature!"
                                )
                    serialized = " ".join(
                        str(getattr(p, "text", "") or "")
                        for item in contents
                        for p in (getattr(item, "parts", None) or [])
                    )
                    assert "Lauterbrunnen" in serialized
                # Key #1 on Hydrogen returns 429 -> horizontal rotation to Key #2 on Hydrogen!
                if model == "gemini-4-hydrogen" and key_idx == 1:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded on key 1")
                if model == "gemini-4-hydrogen" and key_idx == 2:
                    return SimpleNamespace(
                        text=json.dumps({"city": "Lauterbrunnen", "confidence": 94}),
                        parsed=None,
                        candidates=[],
                        function_calls=[],
                    )
                raise RuntimeError("503 UNAVAILABLE")

        return SimpleNamespace(aio=SimpleNamespace(models=_KeyModels()))

    or_mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_or_handler))
    settings = Settings(
        GEMINI_API_KEY="gem-k1",
        GEMINI_API_KEYS="gem-k2",
        OPENROUTER_API_KEY="or-dummy-nemotron-only",
        _env_file=None,
    )
    gw = GeminiGateway(
        settings=settings,
        clients_pool=[_make_gemini_key_client(1), _make_gemini_key_client(2)],
        openrouter_http_client=or_mock_client,
        max_retries_per_model=1,
        base_backoff_seconds=0.01,
    )
    cfg = settings.resolve_model_config().model_copy(
        update={"reasoning_model": "nvidia/nemotron-3.5-super-vl:free"}
    )

    async def _exec_tool(name: str, args: dict[str, object]) -> dict[str, object]:
        assert name == "geocode_place"
        return {"places": [{"name": "Lauterbrunnen, Canton of Bern", "lat": 46.5935, "lng": 7.9091}]}

    result = await gw.generate_with_tools(
        initial_contents=["Locate this alpine chalet"],
        config=cfg,
        system_instruction="GEOINT Expert",
        function_declarations=[
            genai_types.FunctionDeclaration(
                name="geocode_place",
                description="Geocode a location",
                parameters_json_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            )
        ],
        tool_executor=_exec_tool,
        thinking_level="high",
        max_tool_rounds=2,
    )

    await or_mock_client.aclose()

    # 1. No OpenRouter model other than Nemotron was called!
    assert set(or_models_called) == {"nvidia/nemotron-3.5-super-vl:free"}
    # 2. Immediate switch to the horizontal Gemini chain starting with Hydrogen Key #1 -> Key #2!
    assert gemini_attempts == [(1, "gemini-4-hydrogen"), (2, "gemini-4-hydrogen")]
    assert "gemini-4-hydrogen (Key #2)" == result.model_used
    assert "Lauterbrunnen" in result.text


@pytest.mark.asyncio
async def test_paid_gemini_api_option_neon_routing_isolation_and_no_secret_leak() -> None:
    """Verify the Paid Gemini API (Tier 1) + gemini-4-neon option: strict $0 isolation, hybrid mode, paid-only mode, 400 guard, and zero key leaks."""
    free_calls: list[tuple[str, str]] = []
    paid_calls: list[tuple[str, str]] = []

    def _build_fake_models(bucket: list[tuple[str, str]]):
        class _FakeModels:
            async def generate_content(self, *, model: str, contents, config):
                schema = getattr(config, "response_schema", None)
                schema_name = schema.__name__ if schema is not None else "text"
                bucket.append((model, schema_name))

                if schema_name == "_RawForensicOutput":
                    data = {
                        "summary": "Bernese chalet with wooden shutters and snow-capped mountain.",
                        "estimated_hemisphere": "north",
                        "driving_side": "right",
                        "detected_languages": ["German"],
                        "ocr_strings": ["Grindelwald"],
                        "initial_region_hints": ["Bernese Oberland, Switzerland"],
                        "clues": [
                            {
                                "category": "architecture",
                                "label": "Bernese chalet",
                                "description": "Carved larch balcony",
                                "ocr_text": None,
                                "geo_implication": "Canton of Bern, Switzerland",
                                "confidence": 0.92,
                                "bbox_2d": [100, 100, 600, 800],
                            }
                        ],
                    }
                elif schema_name == "_RawHypothesesOutput":
                    data = {
                        "funnel_zones": [
                            {
                                "level": "city",
                                "label": "Grindelwald, Switzerland",
                                "center_lat": 46.6242,
                                "center_lng": 8.0414,
                                "radius_km": 6.0,
                            }
                        ],
                        "candidates": [
                            {
                                "name": "Grindelwald",
                                "country": "Switzerland",
                                "region": "Canton of Bern",
                                "city": "Grindelwald",
                                "street_hint": "Dorfstrasse",
                                "lat": 46.6242,
                                "lng": 8.0414,
                                "uncertainty_radius_m": 1500.0,
                                "prior_confidence": 0.91,
                                "rationale": "High-precision targeting via Gemini 4 Neon Tier 1.",
                                "supporting_clues": ["clue_01"],
                                "source": "visual_reasoning",
                            }
                        ],
                        "planned_overpass_queries": [],
                    }
                elif schema_name == "_RawFinalVerdictOutput":
                    data = {
                        "best_candidate_id": "c1_cand_01",
                        "lat": 46.6242,
                        "lng": 8.0414,
                        "estimated_error_m": 1500.0,
                        "confidence_score": 91,
                        "location_label": "Grindelwald, Switzerland",
                        "country": "Switzerland",
                        "region": "Canton of Bern",
                        "city": "Grindelwald",
                        "address_or_street": "Dorfstrasse",
                        "summary": "Location confirmed in Grindelwald.",
                        "key_evidence": ["Bernese chalet"],
                        "caveats": [],
                    }
                else:
                    data = {}
                return SimpleNamespace(text=json.dumps(data), parsed=None, candidates=[], function_calls=[])

        return SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))

    secret_paid_token = "paid-dummy-secret-tier1-unit-test"

    # --- Scenarios 1 & 2: Free Tier + Paid Tier 1 coexist ---
    settings_hybrid = Settings(
        GEMINI_API_KEY="free-dummy-k1",
        GEMINI_PAID_API_KEY="",
        MAX_CYCLES=1,
        _env_file=None,
    )
    gw_hybrid = GeminiGateway(
        settings=settings_hybrid,
        clients_pool=[_build_fake_models(free_calls)],
        paid_client=_build_fake_models(paid_calls),
        max_retries_per_model=0,
        base_backoff_seconds=0.01,
    )
    store_hybrid = SessionStore(ttl_seconds=600)
    app_hybrid = create_app(
        settings=settings_hybrid,
        gateway=gw_hybrid,
        session_store=store_hybrid,
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=ToolBundle(),
    )

    transport_hybrid = httpx.ASGITransport(app=app_hybrid)
    async with httpx.AsyncClient(transport=transport_hybrid, base_url="http://test") as client:
        # 1) use_paid_api=False -> STRICT $0 ISOLATION: paid_client must NEVER be called!
        r_free = await client.post(
            "/api/investigate",
            files={"image": ("free.jpg", _make_jpeg(), "image/jpeg")},
            data={
                "model_config": json.dumps(
                    {
                        "use_paid_api": False,
                        "reasoning_model": "gemini-4-hydrogen",
                        "paid_api_key": secret_paid_token,
                        "max_cycles": 1,
                    }
                )
            },
        )
        assert r_free.status_code == 202
        s_free = store_hybrid.get(r_free.json()["investigation_id"])
        assert s_free is not None and s_free.task is not None
        await s_free.task
        assert paid_calls == [], f"Paid key must never be called when use_paid_api=False ({paid_calls})"
        assert ("gemini-4-hydrogen", "_RawHypothesesOutput") in free_calls
        assert ("gemini-3.5-flash-lite", "_RawForensicOutput") in free_calls

        # 2) use_paid_api=True (without explicit reasoning_model -> defaults to gemini-4-neon!)
        free_calls.clear()
        paid_calls.clear()
        r_paid = await client.post(
            "/api/investigate",
            files={"image": ("paid.jpg", _make_jpeg(), "image/jpeg")},
            data={
                "model_config": json.dumps(
                    {
                        "use_paid_api": True,
                        "paid_api_key": secret_paid_token,
                        "max_cycles": 1,
                    }
                )
            },
        )
        assert r_paid.status_code == 202
        paid_start = r_paid.json()
        assert paid_start["resolved_config"]["use_paid_api"] is True
        assert paid_start["resolved_config"]["reasoning_model"] == "gemini-4-neon"
        assert secret_paid_token not in json.dumps(paid_start)

        inv_paid = paid_start["investigation_id"]
        s_paid = store_hybrid.get(inv_paid)
        assert s_paid is not None and s_paid.task is not None
        await s_paid.task

        # Reasoning runs on paid_client with gemini-4-neon, NEVER on free_client!
        assert ("gemini-4-neon", "_RawHypothesesOutput") in paid_calls
        assert all(model != "gemini-4-neon" for model, _ in free_calls)
        # Fast tasks (Forensics, Verdict) stay on free_client at $0!
        assert ("gemini-3.5-flash-lite", "_RawForensicOutput") in free_calls
        assert ("gemini-3.5-flash-lite", "_RawFinalVerdictOutput") in free_calls
        assert all(schema not in ("_RawForensicOutput", "_RawFinalVerdictOutput") for _, schema in paid_calls)

        st_paid = (await client.get(f"/api/investigations/{inv_paid}")).json()
        assert st_paid["status"] == "completed"
        assert st_paid["active_reasoning_model"] == "gemini-4-neon (Paid · Tier 1)"
        assert secret_paid_token not in json.dumps(st_paid)

        r_json_exp = await client.get(f"/api/investigations/{inv_paid}/export?format=json")
        r_md_exp = await client.get(f"/api/investigations/{inv_paid}/export?format=markdown")
        assert r_json_exp.status_code == 200 and secret_paid_token not in r_json_exp.text
        assert r_md_exp.status_code == 200 and secret_paid_token not in r_md_exp.text

    # --- Scenario 3: HTTP 400 guard when Neon / use_paid_api is requested WITHOUT a paid key ---
    settings_no_paid = Settings(GEMINI_API_KEY="free-only-k1", GEMINI_PAID_API_KEY="", _env_file=None)
    gw_no_paid = GeminiGateway(
        settings=settings_no_paid,
        clients_pool=[_build_fake_models([])],
        max_retries_per_model=0,
    )
    app_no_paid = create_app(
        settings=settings_no_paid,
        gateway=gw_no_paid,
        session_store=SessionStore(ttl_seconds=600),
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=ToolBundle(),
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_no_paid), base_url="http://test") as client:
        r_err_neon = await client.post(
            "/api/investigate",
            files={"image": ("no_paid.jpg", _make_jpeg(), "image/jpeg")},
            data={"model_config": json.dumps({"reasoning_model": "gemini-4-neon"})},
        )
        assert r_err_neon.status_code == 400
        assert "paid Gemini API key" in r_err_neon.json()["detail"]

        r_err_toggle = await client.post(
            "/api/investigate",
            files={"image": ("no_paid2.jpg", _make_jpeg(), "image/jpeg")},
            data={"model_config": json.dumps({"use_paid_api": True})},
        )
        assert r_err_toggle.status_code == 400

    # --- Scenario 4: 100% paid key mode (0 Free Tier keys) ---
    paid_only_calls: list[tuple[str, str]] = []
    settings_paid_only = Settings(
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
        GEMINI_PAID_API_KEY="paid-only-dummy-key",
        OPENROUTER_API_KEY="",
        MAX_CYCLES=1,
        _env_file=None,
    )
    gw_paid_only = GeminiGateway(
        settings=settings_paid_only,
        paid_client=_build_fake_models(paid_only_calls),
        max_retries_per_model=0,
        base_backoff_seconds=0.01,
    )
    store_paid_only = SessionStore(ttl_seconds=600)
    app_paid_only = create_app(
        settings=settings_paid_only,
        gateway=gw_paid_only,
        session_store=store_paid_only,
        imagery_aggregator=StreetImageryAggregator(providers=[]),
        tool_bundle=ToolBundle(),
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_paid_only), base_url="http://test") as client:
        r_health = await client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["gemini_paid_configured"] is True

        r_prov = await client.get("/api/providers/status")
        assert r_prov.status_code == 200
        provs = r_prov.json()["providers"]
        assert len(provs) == 12
        gem_prov = next(p for p in provs if p["id"] == "gemini")
        assert gem_prov["status"] == "ready"
        assert "Tier 1" in gem_prov["detail"]

        r_run = await client.post(
            "/api/investigate",
            files={"image": ("paid_only.jpg", _make_jpeg(), "image/jpeg")},
            data={"model_config": json.dumps({"use_paid_api": True, "max_cycles": 1})},
        )
        assert r_run.status_code == 202
        s_only = store_paid_only.get(r_run.json()["investigation_id"])
        assert s_only is not None and s_only.task is not None
        await s_only.task
        assert ("gemini-4-neon", "_RawHypothesesOutput") in paid_only_calls
        assert ("gemini-3.5-flash-lite", "_RawForensicOutput") in paid_only_calls


@pytest.mark.asyncio
async def test_phase1_geospy_upgrades_overpass_stitch_rectilinear_solar_zoom_and_overlay() -> None:
    """Verify all critical Phase 1 fixes: Overpass ->.f1;, OSM stitching + azimuth None, 360° rectilinear 4 views, orthophoto without reticle, local solar timezone, and active zoom."""
    from datetime import datetime, timezone

    from backend.tools.aerial_verifier import latlng_to_world_pixels, stitch_centered_orthophoto
    from backend.tools.image_utils import crop_bbox_for_zoom, extract_multi_angle_views
    from backend.tools.osm_geometry_matcher import match_polylines_by_geometry
    from backend.tools.osm_geospatial import build_bellingcat_proximity_ql
    from backend.tools.overpass_validator import validate_overpass_ql
    from backend.tools.solar_calc import compute_solar_position, parse_exif_datetime
    from backend.tools.tool_registry import build_default_tool_bundle

    # 1. Overpass QL bug fix: must emit `->.f1;` (with the dot) and never `->f1;`!
    ql = build_bellingcat_proximity_ql(
        center_lat=48.8566,
        center_lng=2.3522,
        search_radius_m=1200,
        primary_tag="shop=bakery",
        nearby_tags=["railway=tram_stop", "amenity=fountain"],
        proximity_m=90,
    )
    assert "->.f0;" in ql
    assert "->.f1;" in ql
    assert "->.f2;" in ql
    assert "->f1;" not in ql
    assert "->f2;" not in ql
    assert validate_overpass_ql(ql) == ql

    # 2. Stitching 4 short OSM segments (~22 m each = 88 m) + `target_azimuth_deg=None` support (no due-North bias!)
    # East-West road (~90°) split into 4 segments of 22 m (< 35 m individually)
    short_ways = [
        {
            "type": "way",
            "id": 100 + i,
            "nodes": [1000 + i, 1000 + i + 1],
            "geometry": [
                {"lat": 48.8566, "lon": 2.3500 + i * 0.0003},
                {"lat": 48.8566, "lon": 2.3500 + (i + 1) * 0.0003},
            ],
            "tags": {"highway": "residential", "name": "Rue de Rivoli"},
        }
        for i in range(4)
    ]
    matches_no_az = match_polylines_by_geometry(
        short_ways,
        target_azimuth_deg=None,
        expected_curve="straight",
    )
    assert len(matches_no_az) == 1
    assert matches_no_az[0]["road_name"] == "Rue de Rivoli"
    assert abs(matches_no_az[0]["bearing_deg"] - 90.0) < 5.0 or abs(matches_no_az[0]["bearing_deg"] - 270.0) < 5.0

    # 3. 360° rectilinear projection into 4 cardinal views (including forward & rear road axes)
    pano = _make_jpeg(1024, 512)
    views = extract_multi_angle_views(pano, pano_heading_deg=45.0)
    assert len(views) == 4
    assert {tag for tag, _ in views} == {"road_ahead", "facade_right", "road_behind", "facade_left"}
    for _tag, vbytes in views:
        with Image.open(io.BytesIO(vbytes)) as vim:
            assert vim.width >= 320 and vim.height >= 240

    # 4. Orthophoto `draw_overlay=False`: no synthetic white reticle at the center!
    z = 18
    lat, lng = 48.8566, 2.3522
    wx, wy = latlng_to_world_pixels(lat, lng, z)
    tx_min = int((wx - 280) // 256)
    tx_max = int((wx + 280) // 256)
    ty_min = int((wy - 280) // 256)
    ty_max = int((wy + 280) // 256)
    dark_tile = io.BytesIO()
    Image.new("RGB", (256, 256), (30, 45, 32)).save(dark_tile, format="JPEG", quality=95)
    tiles = {
        (tx, ty): dark_tile.getvalue()
        for tx in range(tx_min, tx_max + 1)
        for ty in range(ty_min, ty_max + 1)
    }
    raw_ortho = stitch_centered_orthophoto(
        tiles, lat=lat, lng=lng, zoom=z, crop_size=560, road_azimuth_deg=0.0, draw_overlay=False
    )
    assert raw_ortho is not None
    with Image.open(io.BytesIO(raw_ortho)) as oim:
        # At the 26 px radius edge where the white reticle (255,255,255) used to be drawn, the pixel must stay dark (< 80)!
        r_px, g_px, b_px = oim.getpixel((280 + 26, 280))
        assert max(r_px, g_px, b_px) < 80

    # 5. Local solar timezone fix: 12:00 local time in Tokyo (139.7°E) -> high sun (> 70°), NEVER UTC night!
    dt_naive_tokyo = parse_exif_datetime("2026:06:21 12:00:00")
    assert dt_naive_tokyo is not None and dt_naive_tokyo.tzinfo is None
    _az_tk, el_tk = compute_solar_position(35.68, 139.76, dt_naive_tokyo)
    assert el_tk > 70.0
    # Timestamp with explicit OffsetTimeOriginal respected to the minute
    dt_aware = parse_exif_datetime("2026:06:21 14:00:00", offset_str="+02:00")
    assert dt_aware is not None and dt_aware.tzinfo is not None
    assert dt_aware.astimezone(timezone.utc) == datetime(2026, 6, 21, 12, 0, 0, tzinfo=timezone.utc)

    # 6. Active zoom tool `zoom_inspect_image` (HD crop + horizontal flip + OCR update)
    crop_bytes = crop_bbox_for_zoom(
        _make_jpeg(1200, 900), (200, 300, 420, 620), flip_horizontal=True, enhance_contrast=True
    )
    assert crop_bytes is not None and len(crop_bytes) > 500

    class _ZoomFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "exact_ocr_texts": ["BOULANGERIE DU PORT", "+33 4 91"],
                        "visual_details": "Blue sign reflected and un-mirrored horizontally",
                        "symbols_or_markings": ["Area code 04 91 (Marseille)"],
                        "geographic_hints": ["Marseille, France"],
                        "confidence": 0.93,
                    }
                ),
                parsed=None,
                candidates=[],
                function_calls=[],
            )

    zoom_settings = Settings(GEMINI_API_KEY="zoom-dummy-key", _env_file=None)
    zoom_gw = GeminiGateway(
        settings=zoom_settings,
        client=SimpleNamespace(aio=SimpleNamespace(models=_ZoomFakeModels())),
    )
    bundle = build_default_tool_bundle(zoom_settings)
    assert "zoom_inspect_image" in bundle.handlers
    assert any(getattr(d, "name", "") == "zoom_inspect_image" for d in bundle.declarations)

    from backend.agents.base import AgentContext
    from backend.core.sse import InvestigationEventBus
    from backend.schemas.investigation import ForensicReport, InvestigationState

    state = InvestigationState(
        investigation_id="inv_zoom_test",
        created_at=datetime.now(timezone.utc),
        filename="street.jpg",
        image_url="/api/investigations/inv_zoom_test/image",
        active_reasoning_model="gemini-4-hydrogen",
        config=zoom_settings.resolve_model_config(),
        forensic_report=ForensicReport(summary="Test", ocr_strings=[], model_used="gemini-3.5-flash-lite"),
    )
    ctx = AgentContext(
        state=state,
        event_bus=InvestigationEventBus(),
        gateway=zoom_gw,
        gemini_image_bytes=_make_jpeg(1000, 800),
        full_res_image_bytes=_make_jpeg(1400, 1000),
        imagery_aggregator=StreetImageryAggregator(providers=[]),
    )
    z_res = await bundle.handlers["zoom_inspect_image"](
        {
            "bbox": [200, 300, 420, 620],
            "focus_question": "Read the sign reflected in the shop window",
            "flip_horizontal": True,
            "enhance_contrast": True,
        },
        ctx,
    )
    assert z_res["zoomed"] is True
    assert "BOULANGERIE DU PORT" in z_res["exact_ocr_texts"]
    assert "BOULANGERIE DU PORT" in state.forensic_report.ocr_strings
    assert any(ws.source == "zoom_inspect" for ws in state.web_searches)


@pytest.mark.asyncio
async def test_16_key_pool_round_robin_reaches_all_keys_and_recovers_past_key6_503() -> None:
    """
    Regression test for 16-key Gemini pool saturation bug:
      1. `parse_api_key_list` / `Settings.all_gemini_api_keys` parses all 16 keys across commas, spaces, semicolons, and newlines.
      2. 16 sequential calls rotate evenly across Keys #1..#16 (no starvation of Keys #7..#16).
      3. Mixed 429 (Keys #1..#4) + 503 (Keys #5..#6) on a 16-key pool does NOT stop at Key #6:
         rotates horizontally to Key #7 and succeeds on `gemini-4-hydrogen (Key #7)`.
      4. When 4 distinct keys (#5..#8) confirm a 503 wave on Hydrogen after #1..#4 hit 429,
         failover to `gemini-3.8-flash` skips 429-hit Keys #1..#4 and lands on a fresh key,
         and Hydrogen's next call after overload clears resumes at Key #9 (not Key #1).
    """
    from backend.core.config import parse_api_key_list

    # 1. Robust parsing of 16 keys across mixed separators + duplicates
    raw_16 = (
        "k1, k2;k3\nk4  k5,'k6',\"k7\",k8\r\nk9,k10,k11,k12;k13 k14\nk15,k16,k2"
    )
    parsed_16 = parse_api_key_list(raw_16)
    assert parsed_16 == [f"k{i}" for i in range(1, 17)]
    settings_16 = Settings(
        GEMINI_API_KEY="k1",
        GEMINI_API_KEYS=",".join(f"k{i}" for i in range(2, 17)),
        _env_file=None,
    )
    assert len(settings_16.all_gemini_api_keys) == 16

    # 2. Even round-robin across all 16 healthy keys (Keys #1..#16 each used once, #17 wraps to #1)
    rr_used_keys: list[int] = []

    def _make_healthy_cli(k_num: int):
        class _Models:
            async def generate_content(self, *, model: str, contents, config):
                rr_used_keys.append(k_num)
                return SimpleNamespace(text=f'{{"key": {k_num}}}', parsed=None, candidates=[], function_calls=[])

        return SimpleNamespace(aio=SimpleNamespace(models=_Models()))

    gw_rr = GeminiGateway(
        settings=settings_16,
        clients_pool=[_make_healthy_cli(i) for i in range(1, 17)],
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    cfg_16 = settings_16.resolve_model_config()
    for step in range(17):
        _resp, used_lbl, _ = await gw_rr._invoke_raw(contents=f"req-{step}", config=cfg_16)  # noqa: SLF001
        expected_key = (step % 16) + 1
        assert used_lbl == f"gemini-4-hydrogen (Key #{expected_key})"
    assert rr_used_keys[:16] == list(range(1, 17))
    assert rr_used_keys[16] == 1

    # 3. Exact screenshot scenario: Keys #1..#4 return 429, Keys #5..#6 return 503, Key #7 is healthy!
    class _Err429(Exception):
        code = 429

    class _Err503(Exception):
        code = 503

    attempts_s3: list[tuple[int, str]] = []

    def _make_s3_cli(k_num: int):
        class _Models:
            async def generate_content(self, *, model: str, contents, config):
                attempts_s3.append((k_num, model))
                if model == "gemini-4-hydrogen":
                    if k_num <= 4:
                        raise _Err429("429 RESOURCE_EXHAUSTED: GenerateRequestsPerMinute")
                    if k_num in (5, 6):
                        raise _Err503("503 UNAVAILABLE: transient spike")
                return SimpleNamespace(text=f'{{"ok_key": {k_num}}}', parsed=None, candidates=[], function_calls=[])

        return SimpleNamespace(aio=SimpleNamespace(models=_Models()))

    gw_s3 = GeminiGateway(
        settings=settings_16,
        clients_pool=[_make_s3_cli(i) for i in range(1, 17)],
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp_s3, used_s3, _ = await gw_s3._invoke_raw(contents="recover-key7", config=cfg_16)  # noqa: SLF001
    assert resp_s3.text == '{"ok_key": 7}'
    assert used_s3 == "gemini-4-hydrogen (Key #7)"
    # Next call continues round-robin straight to Key #8!
    resp_s3_next, used_s3_next, _ = await gw_s3._invoke_raw(contents="next-key8", config=cfg_16)  # noqa: SLF001
    assert resp_s3_next.text == '{"ok_key": 8}'
    assert used_s3_next == "gemini-4-hydrogen (Key #8)"

    # 4. Full 503 wave on Hydrogen (#5..#8 after #1..#4 hit 429):
    #    - Jumps to gemini-3.8-flash SKIPPING 429-hit Keys #1..#4 (lands on fresh Key #5+)
    #    - Once Hydrogen overload clears, Hydrogen resumes at Key #9 (NOT Key #1)!
    attempts_s4: list[tuple[int, str]] = []
    hydrogen_outage = True

    def _make_s4_cli(k_num: int):
        class _Models:
            async def generate_content(self, *, model: str, contents, config):
                attempts_s4.append((k_num, model))
                if model == "gemini-4-hydrogen":
                    if k_num <= 4:
                        raise _Err429("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay")
                    if hydrogen_outage:
                        raise _Err503("503 UNAVAILABLE: overloaded")
                if model == "gemini-3.8-flash" and k_num <= 4:
                    raise _Err429("429 RESOURCE_EXHAUSTED: shared project quota")
                return SimpleNamespace(text=f'{{"model": "{model}", "key": {k_num}}}', parsed=None, candidates=[], function_calls=[])

        return SimpleNamespace(aio=SimpleNamespace(models=_Models()))

    gw_s4 = GeminiGateway(
        settings=settings_16,
        clients_pool=[_make_s4_cli(i) for i in range(1, 17)],
        max_retries_per_model=1,
        base_backoff_seconds=0.005,
    )
    resp_s4, used_s4, _ = await gw_s4._invoke_raw(contents="wave-503", config=cfg_16)  # noqa: SLF001
    assert used_s4 == "gemini-3.8-flash (Key #5)"
    assert json.loads(resp_s4.text) == {"model": "gemini-3.8-flash", "key": 5}
    # Keys #1..#4 (already 429 on Hydrogen) were NOT hammered again on 3.8-flash!
    assert not any(m == "gemini-3.8-flash" and k <= 4 for k, m in attempts_s4)

    # Clear Hydrogen overload cooldown and verify Hydrogen resumes cleanly at Key #9!
    hydrogen_outage = False
    gw_s4.circuit_breaker.reset(gw_s4._model_overload_cb_key("gemini-4-hydrogen"))  # noqa: SLF001
    resp_s4_resumed, used_s4_resumed, _ = await gw_s4._invoke_raw(contents="after-pause", config=cfg_16)  # noqa: SLF001
    assert used_s4_resumed == "gemini-4-hydrogen (Key #9)"
    assert json.loads(resp_s4_resumed.text) == {"model": "gemini-4-hydrogen", "key": 9}











