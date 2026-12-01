"""Tests d'intégration & cas limites (Phase 4) : multi-clés API + handoff contexte, drilldown, temps imparti, sans EXIF, sans couverture."""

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
    Vérifie le sondage parallèle par paliers :
      - Palier 1 (Hydrogen) envoyé en simultané à TOUTES les clés.
      - Clé #3 (Hydrogen rapide) classée #1, Clé #2 (Hydrogen lent) classée #2 -> NE SONT JAMAIS sondées sur les sous-modèles !
      - Palier 2 (3.8-flash) envoyé UNIQUEMENT aux clés restantes (#1 et #4) : Clé #1 répond -> classée #3 et court-circuitée.
      - Palier 3 (3.5-flash-lite) envoyé UNIQUEMENT à Clé #4 -> classée #4.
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
    # Parallélisme confirmé sur le Palier 1 (les 4 clés interrogées en simultané)
    assert max_concurrent_tier1 == 4

    # Classement : Clé #3 (Hydrogen rapide) -> Clé #2 (Hydrogen) -> Clé #1 (3.8-flash) -> Clé #4 (3.5-flash-lite)
    assert [(e.key_index, e.best_model) for e in plan.entries] == [
        (3, "gemini-4-hydrogen"),
        (2, "gemini-4-hydrogen"),
        (1, "gemini-3.8-flash"),
        (4, "gemini-3.5-flash-lite"),
    ]
    # Court-circuit strict vérifié : les clés ayant répondu sur Hydrogen ne testent AUCUN sous-modèle !
    assert probed_models_by_key[3] == ["gemini-4-hydrogen"]
    assert probed_models_by_key[2] == ["gemini-4-hydrogen"]
    assert probed_models_by_key[1] == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    assert probed_models_by_key[4] == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]


@pytest.mark.asyncio
async def test_horizontal_key_rotation_stays_on_hydrogen_then_drops_tier_with_handoff() -> None:
    """
    Vérifie la descente HORIZONTALE guidée par le sondage parallèle :
      - Sondage : Clé #3 (Hydrogen rapide) -> Clé #2 (Hydrogen) -> Clé #1 (3.8-flash, Hydrogen déjà 429).
      - Appel 1 : Clé #3 touche 429 sur Hydrogen -> passe HORIZONTALEMENT à Clé #2 EN RESTANT SUR HYDROGEN + handoff !
      - Appel 2 : Clé #2 touche aussi 429 sur Hydrogen -> aucune clé ne peut plus faire Hydrogen -> descend sur 3.8-flash
        en ciblant directement Clé #1 (déjà validée sur 3.8-flash lors du sondage) + handoff !
    """
    received_calls: list[tuple[int, str, str]] = []
    phase = "probe"

    class _RateLimit429(Exception):
        code = 429

    def _make_client(key_num: int, probe_delay_s: float):
        class _Models:
            async def generate_content(self, *, model: str, contents, config):
                if contents == "Réponds uniquement OK.":
                    await asyncio.sleep(probe_delay_s)
                    if key_num == 1 and model == "gemini-4-hydrogen":
                        raise _RateLimit429("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay")
                    return SimpleNamespace(text="OK", parsed=None, candidates=[], function_calls=[])

                sys_txt = str(getattr(config, "system_instruction", ""))
                received_calls.append((key_num, model, sys_txt))

                if phase == "call1":
                    # Clé #3 atteint 429 sur Hydrogen -> doit basculer sur Clé #2 Hydrogen !
                    if key_num == 3 and model == "gemini-4-hydrogen":
                        raise _RateLimit429("429 RESOURCE_EXHAUSTED: GenerateRequestsPerMinute")
                    return SimpleNamespace(text='{"status": "ok_k2_hydro"}', parsed=None, candidates=[], function_calls=[])

                # phase == "call2" : Clé #2 atteint aussi 429 sur Hydrogen -> descend sur 3.8-flash (Clé #1 d'abord !)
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

    # Appel 1 : Clé #3 (Hydrogen) -> 429 -> rotation HORIZONTALE vers Clé #2 (Hydrogen) avec handoff !
    phase = "call1"
    switches_1: list[tuple[str, str, str]] = []
    resp1, used1, _ = await gw._invoke_raw(  # noqa: SLF001
        contents="step1",
        config=settings.resolve_model_config(),
        system_instruction="Base system prompt.",
        handoff_context="Textes OCR déjà extraits : GYD sport, IL RITROVO, 45.",
        on_model_switch=lambda fr, to, reason, st, ra: switches_1.append((fr, to, reason)),
    )
    assert resp1.text == '{"status": "ok_k2_hydro"}'
    assert used1 == "gemini-4-hydrogen (Clé #2)"
    assert switches_1 == [("gemini-4-hydrogen (Clé #3)", "gemini-4-hydrogen (Clé #2)", "429_key_rotated")]
    assert "REPRISE DE CONTEXTE" in received_calls[-1][2]
    assert "GYD sport, IL RITROVO, 45" in received_calls[-1][2]

    # Appel 2 : Clé #2 (Hydrogen) -> 429 -> toutes les clés Hydrogen épuisées (Clé #1 déjà sautée sur Hydrogen !)
    # -> descend au palier gemini-3.8-flash en attaquant directement Clé #1 (validée au sondage) + handoff !
    phase = "call2"
    switches_2: list[tuple[str, str, str]] = []
    resp2, used2, _ = await gw._invoke_raw(  # noqa: SLF001
        contents="step2",
        config=settings.resolve_model_config(),
        system_instruction="Base system prompt.",
        handoff_context="Piste en cours : Via Michele Amari, Rome.",
        on_model_switch=lambda fr, to, reason, st, ra: switches_2.append((fr, to, reason)),
    )
    assert resp2.text == '{"status": "ok_k1_38"}'
    assert used2 == "gemini-3.8-flash (Clé #1)"
    # Clé #1 n'a JAMAIS été rappelée inutilement sur Hydrogen !
    assert not any(k == 1 and m == "gemini-4-hydrogen" for k, m, _ in received_calls)
    assert any(to == "gemini-3.8-flash (Clé #1)" for _, to, _ in switches_2)
    assert "REPRISE DE CONTEXTE" in received_calls[-1][2]
    assert "Via Michele Amari, Rome" in received_calls[-1][2]


@pytest.mark.asyncio
async def test_timeout_steps_down_thinking_level_on_same_key_without_tripping_quota() -> None:
    """
    Un simple timeout NE déclenche PAS la bascule quota : on baisse d'abord le niveau de réflexion
    sur la MÊME clé et le MÊME modèle (`high` -> `medium`), et le circuit-breaker quota reste fermé !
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
    # Le quota d'Hydrogen sur Clé #1 n'a PAS été grillé par le simple timeout !
    assert gw.circuit_breaker.is_open("gemini-4-hydrogen@key1") is False


@pytest.mark.asyncio
async def test_503_retries_politely_then_rotates_horizontally_across_distinct_keys() -> None:
    """
    Nouvelle stratégie anti-503 (sans auto-sabotage) :
      1. Un 503 transitoire isolé sur Hydrogen Clé #1 fait 1 retry poli -> réussit directement sur Hydrogen Clé #1.
      2. Si Clé #1 reste en 503 après retry, bascule horizontalement sur Hydrogen Clé #2 (sans bannir les autres clés !).
      3. Seulement si 3 projets/clés distincts échouent en 503 sur Hydrogen, applique une pause douce (60s) et relaie vers 3.8-flash.
    """

    class _Error503(Exception):
        code = 503

    # Cas 1 : 503 transitoire sur Clé #1 -> récupère au retry poli sur la même clé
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
    assert used_rec == "gemini-4-hydrogen (Clé #1)"
    assert transient_attempts == 2
    assert gw1._is_model_overloaded("gemini-4-hydrogen") is False  # noqa: SLF001

    # Cas 2 : Clé #1 en 503 persistant, Clé #2 saine -> reste sur Hydrogen via Clé #2 !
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
    assert used2 == "gemini-4-hydrogen (Clé #2)"
    assert switches2 == [("gemini-4-hydrogen (Clé #1)", "gemini-4-hydrogen (Clé #2)", "503_key_rotated")]
    assert gw2._is_model_overloaded("gemini-4-hydrogen") is False  # noqa: SLF001

    # Cas 3 : 2 clés distinctes sur Hydrogen en 503 persistant -> sortie rapide (pas de 2e retry sur Clé #2,
    # Clés #3/#4 non gaspillées) -> pause douce 60s et relais immédiat sur gemini-3.8-flash (Clé #1)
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
    assert used3 == "gemini-3.8-flash (Clé #1)"
    # Clé #1 (2 essais : initial + 1 retry poli) + Clé #2 (1 seul essai) -> confirme la vague 503 et passe à 3.8-flash !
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
    Vérifie les 3 optimisations anti-503 / anti-timeout sans perte de précision :
      1. `generate_content_stream` fusionne texte + `function_call` en préservant intégralement `thought_signature`,
         `grounding_metadata` et transmet `HttpOptions(timeout=...)` (`X-Server-Timeout`).
      2. `_select_declarations_for_stage` allège le Cycle 1 (5 outils macro au lieu de 11) tout en gardant 100 % des
         11 outils aux Cycles 2 (`district`) et 3 (`street`).
      3. `resize_jpeg_bytes_max_side` ramène les images > 1536 px à <= 1536 px pour la boucle d'outils multi-tours.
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
                # Chunk 1 : pensée interne (doit être ignorée du texte final) + début texte
                yield SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=genai_types.Content(
                                role="model",
                                parts=[
                                    genai_types.Part(text="raisonnement interne", thought=True),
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
                # Chunk 2 : suite texte + appel d'outil portant une thought_signature Google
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
        contents="Analyse streamée",
        config=settings.resolve_model_config(),
        timeout_override_s=45.0,
    )
    assert used_model == "gemini-4-hydrogen"
    assert resp.text == '{"city": "Bled"}'
    assert seen_http_timeouts == [45000]
    assert resp.function_calls is not None and len(resp.function_calls) == 1
    assert resp.function_calls[0].name == "geocode_place"
    # Vérifie que la thought_signature Google a été intégralement conservée sur la Part du candidat !
    fc_parts = [p for p in resp.candidates[0].content.parts if getattr(p, "function_call", None) is not None]
    assert len(fc_parts) == 1
    assert fc_parts[0].thought_signature == b"signed-bytes-xyz"
    assert resp.candidates[0].grounding_metadata.grounding_chunks[0].web.uri == "https://example.org/clue"

    # 2. Filtrage d'outils par étape (Cycle 1 = 5 outils macro, Cycles 2 & 3 = 11 outils complets)
    bundle = build_default_tool_bundle(settings)
    c1_tools = _select_declarations_for_stage(bundle.declarations, "region_city")
    c2_tools = _select_declarations_for_stage(bundle.declarations, "district")
    c3_tools = _select_declarations_for_stage(bundle.declarations, "street")
    assert len(c1_tools) == 5
    assert {t.name for t in c1_tools} == {
        "web_search",
        "wiki_lookup",
        "geocode_place",
        "osm_regional_brand_search",
        "reverse_image_search",
    }
    assert len(c2_tools) == len(bundle.declarations) == 11
    assert len(c3_tools) == len(bundle.declarations) == 11

    # 3. Redimensionnement <= 1536 px pour la boucle d'outils multi-tours
    big_jpg = _make_jpeg(2048, 1536)
    small_jpg = _make_jpeg(1024, 768)
    resized = resize_jpeg_bytes_max_side(big_jpg, max_side=1536)
    with Image.open(io.BytesIO(resized)) as im_res:
        assert max(im_res.size) == 1536
    assert resize_jpeg_bytes_max_side(small_jpg, max_side=1536) == small_jpg


@pytest.mark.asyncio
async def test_gemini_recovery_daily_429_false_positive_httpx2_hydrogen_empty_and_tool_schemas() -> None:
    """
    Vérifie tous les correctifs de restauration des modèles Gemini forts :
      1. `_is_daily_quota_error` ne classe PLUS un simple 429 RPM ('Quota exceeded for metric ... limit: 5') en quota 15 min.
      2. Le sondage burst `probe_and_rank_keys` est désactivé par défaut en production.
      3. `sub_deadline(..., libre_max_s=140)` renvoie `None` en mode Libre.
      4. Les exceptions `httpx2` (backend réel google-genai 3.6.1) sont rattrapées et déclenchent la bascule propre.
      5. Une réponse vide sur Hydrogen en thinking='low' ne désactive PAS thinking_config (évite la remontée en HIGH/8192).
      6. `convert_gemini_tools_to_openai` sérialise les vrais paramètres `types.Schema` de nos outils OSINT/OSM.
    """
    import httpx2
    from google.genai import types as genai_types

    from backend.core.gemini_client import _is_daily_quota_error
    from backend.core.openrouter_client import convert_gemini_tools_to_openai
    from backend.tools.tool_registry import build_default_tool_bundle

    # 1. Faux positif daily 429 corrigé
    rpm_err = RuntimeError(
        "429 RESOURCE_EXHAUSTED: Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 5. Please retry in 14.2s."
    )
    assert _is_daily_quota_error(rpm_err) is False
    assert _is_daily_quota_error(RuntimeError("429 Quota exceeded: GenerateRequestsPerDayPerProjectPerModel")) is True
    assert _is_daily_quota_error(RuntimeError("429 Quota exceeded for metric ..., limit: 0")) is True

    # 2. Sondage en rafale désactivé par défaut en production
    prod_gw = GeminiGateway(settings=Settings(GEMINI_API_KEY="k1", _env_file=None))
    assert prod_gw._enable_key_probing is False  # noqa: SLF001

    # 3. Mode Libre : sub_deadline renvoie toujours None même avec libre_max_s
    settings = Settings(GEMINI_API_KEY="k1", _env_file=None)
    store = SessionStore(ttl_seconds=600)
    prep = prepare_investigation_image(_make_jpeg())
    sess = store.create_session(
        filename="libre.jpg",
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

    # 4. Exceptions httpx2 (TimeoutException & TransportError) rattrapées proprement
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

    # 5. Réponse vide sur Hydrogen à thinking='low' ne doit PAS relancer Hydrogen sans thinking_config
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

    # 6. Conversion des schémas types.Schema pour OpenRouter (plus de properties vides {})
    bundle = build_default_tool_bundle(settings)
    converted_tools = convert_gemini_tools_to_openai([genai_types.Tool(function_declarations=bundle.declarations)])
    assert converted_tools is not None and len(converted_tools) == len(bundle.declarations)
    geo_tool = next(t for t in converted_tools if t["function"]["name"] == "geocode_place")
    assert geo_tool["function"]["parameters"]["type"] == "object"
    assert "query" in geo_tool["function"]["parameters"]["properties"]
    assert geo_tool["function"]["parameters"]["properties"]["query"]["type"] == "string"


@pytest.mark.asyncio
async def test_probe_runs_only_per_new_photo_and_not_between_cycles() -> None:
    """Vérifie que le sondage parallèle tourne au début de chaque nouvelle photo (Cycle 1), jamais sur /drilldown (Cycles 2+)."""
    probe_calls = 0

    class _ProbeAwareFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            nonlocal probe_calls
            if contents == "Réponds uniquement OK.":
                probe_calls += 1
                return SimpleNamespace(text="OK", parsed=None, candidates=[], function_calls=[])
            schema = getattr(config, "response_schema", None)
            name = schema.__name__ if schema is not None else "text"
            if name == "_RawForensicOutput":
                data = {
                    "summary": "Rue européenne.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["français"],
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
        # Photo #1 -> 1 sondage parallèle sur les 2 clés (2 requêtes Tier 1 qui court-circuitent)
        r1 = await client.post("/api/investigate", files={"image": ("p1.jpg", _make_jpeg(), "image/jpeg")})
        assert r1.status_code == 202
        inv1 = r1.json()["investigation_id"]
        s1 = store.get(inv1)
        assert s1 is not None and s1.task is not None
        await s1.task
        assert probe_calls == 2

        # Cycle 2 (drilldown) sur la MÊME photo -> AUCUN re-sondage !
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

        # Photo #2 (nouvelle analyse) -> re-sondage frais sur les 2 clés (+2 requêtes Tier 1 = 4) !
        r2 = await client.post("/api/investigate", files={"image": ("p2.jpg", _make_jpeg(), "image/jpeg")})
        assert r2.status_code == 202
        s2 = store.get(r2.json()["investigation_id"])
        assert s2 is not None and s2.task is not None
        await s2.task
        assert probe_calls == 4


@pytest.mark.asyncio
async def test_drilldown_endpoint_reuses_forensic_context_for_district_and_street() -> None:
    """Vérifie le workflow interactif complet : Enquête initiale (Ville) -> POST /drilldown (Quartier -> Rue) sans refaire le forensique."""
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
                    "summary": "Immeuble romain cortina, enseigne GYD sport 45 et IL RITROVO.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["italien"],
                    "ocr_strings": ["GYD sport", "IL RITROVO", "45"],
                    "initial_region_hints": ["Rome, Italie"],
                    "clues": [
                        {
                            "category": "business_sign",
                            "label": "GYD sport",
                            "description": "Magasin de sport",
                            "ocr_text": "GYD sport",
                            "geo_implication": "Commerce à Rome",
                            "confidence": 0.94,
                            "bbox_2d": [720, 510, 850, 820],
                        }
                    ],
                }
            elif name == "_RawHypothesesOutput":
                prompt_text = str(contents[-1]) if isinstance(contents, list) else str(contents)
                hypothesizer_prompts.append(prompt_text)
                is_street = "RUE ET L'ADRESSE EXACTE" in prompt_text
                data = {
                    "funnel_zones": [
                        {
                            "level": "street" if is_street else "city",
                            "label": "Via Michele Amari 45, Rome" if is_street else "Rome, Italie",
                            "center_lat": 41.8744 if is_street else 41.8933,
                            "center_lng": 12.5159 if is_street else 12.4829,
                            "radius_km": 0.05 if is_street else 12.0,
                        }
                    ],
                    "candidates": [
                        {
                            "name": "Via Michele Amari 45, Rome" if is_street else "Rome (centre)",
                            "country": "Italie",
                            "city": "Rome",
                            "street_hint": "Via Michele Amari 45" if is_street else None,
                            "lat": 41.8744 if is_street else 41.8933,
                            "lng": 12.5159 if is_street else 12.4829,
                            "uncertainty_radius_m": 25.0 if is_street else 10000.0,
                            "prior_confidence": 0.9 if is_street else 0.78,
                            "rationale": "Ciblage drilldown" if is_street else "Estimation initiale ville",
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
                    "location_label": "Via Michele Amari 45, Rome" if is_second else "Rome, Italie",
                    "country": "Italie",
                    "city": "Rome",
                    "address_or_street": "Via Michele Amari 45" if is_second else None,
                    "summary": "Localisation affinée par drilldown." if is_second else "Ville identifiée.",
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
        # 1. Enquête initiale sans EXIF, sans couverture street-level, avec temps imparti 90s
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
        assert st1["verdict"]["location_label"] == "Rome, Italie"
        assert forensic_calls == 1

        # 2. Drilldown interactif sur le quartier -> rue exacte avec thinking_level="xhigh" et budget 60s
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

        # 3. Retry en excluant les faux résultats puis verrouillage final (/finalize)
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

        # 4. Retour en arrière d'un cycle (/rollback-cycle) : déverrouille et revient de Cycle 3 -> 2 -> 1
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

        # Impossible de remonter avant le Cycle 1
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

    # À midi UTC le 21 juin à Rome, le soleil est haut au Sud (~180° ±20°, élévation > 65°)
    az, el = compute_solar_position(41.9, 12.5, datetime(2026, 6, 21, 11, 10, tzinfo=timezone.utc))
    assert 150.0 <= az <= 210.0
    assert el > 65.0


@pytest.mark.asyncio
async def test_empty_http_200_response_downgrades_thinking_then_rotates_slot() -> None:
    """Non-régression : une réponse HTTP 200 vide (MAX_TOKENS en pensée) abaisse thinking_level='low' puis bascule sur le fallback."""
    from backend.agents.forensic_extractor import _RawForensicOutput

    key1_configs: list[object] = []

    class _EmptyHydrogenModels:
        async def generate_content(self, *, model: str, contents, config):
            if model == "gemini-4-hydrogen":
                key1_configs.append(config)
                # Simule une réponse HTTP 200 dont tous les tokens sont passés en thought=True -> text=""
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
                "summary": "Enseigne GYD sport n°45 à Rome.",
                "estimated_hemisphere": "north",
                "driving_side": "right",
                "detected_languages": ["italien"],
                "ocr_strings": ["GYD sport", "45"],
                "initial_region_hints": ["Rome, Italie"],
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

    # 1) Plafond équilibré 16384 (assez large pour éviter MAX_TOKENS en pensée, sans réserver 65k tokens TPM Free Tier)
    assert getattr(key1_configs[0], "max_output_tokens", None) == 16384
    # 2) Une relance avec thinking_level="low" a bien été tentée sur Hydrogen avant de basculer
    assert len(key1_configs) == 2
    assert getattr(key1_configs[1].thinking_config, "thinking_level", None) in ("low", "LOW")
    # 3) Comme Hydrogen renvoyait toujours vide, bascule propre vers gemini-3.8-flash sans crash ValueError !
    assert used_model == "gemini-3.8-flash"
    assert parsed.summary == "Enseigne GYD sport n°45 à Rome."
    assert switches == [("gemini-4-hydrogen", "gemini-3.8-flash", "empty_response_fallback")]


def test_extract_retry_after_parses_google_rpc_retry_delay() -> None:
    from backend.core.gemini_client import _extract_retry_after

    err_rpc = Exception("429 RESOURCE_EXHAUSTED {'details': [{'@type': 'google.rpc.RetryInfo', 'retryDelay': '42s'}]}")
    assert _extract_retry_after(err_rpc) == 42.0
    err_msg = Exception("Please retry in 18.5s.")
    assert _extract_retry_after(err_msg) == 18.5


@pytest.mark.asyncio
async def test_google_search_grounding_429_auto_disables_grounding_and_succeeds_same_model() -> None:
    """Non-régression critique : si enable_search_grounding=True renvoie 429 (quota 0 Free Tier), retire GoogleSearch et réussit sur le même modèle !"""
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
    """Vérifie que l'intersection multi-zones écarte une fausse capitale et que la recherche inversée bloque tout score < 95 %."""
    from backend.providers.kartaview import KartaViewProvider
    from backend.schemas.investigation import ClueFootprintZone, VisualClue
    from backend.tools.reverse_image import (
        _CandidateVisualHit,
        _RawSingleMatchAudit,
        filter_verified_reverse_matches,
    )
    from backend.tools.spatial_intersection import compute_clue_zone_intersections

    # 1. Scénario Bergame / Préalpes lombardes vs faux positif Rome
    clues = [
        VisualClue(
            id="c1",
            category="architecture",
            label="Briques cortina",
            description="Façade italienne",
            geo_implication="Italie centrale ou du Nord",
            confidence=0.85,
            regional_zones=[
                ClueFootprintZone(label="Latium / Rome", center_lat=41.90, center_lng=12.49, radius_km=90, specificity_weight=0.6),
                ClueFootprintZone(label="Lombardie Est", center_lat=45.69, center_lng=9.67, radius_km=110, specificity_weight=0.6),
            ],
        ),
        VisualClue(
            id="c2",
            category="topography",
            label="Piémont préalpin calcaire au Nord",
            description="Relief préalpin abrupt",
            geo_implication="Préalpes lombardes / vénitiennes",
            confidence=0.92,
            regional_zones=[
                ClueFootprintZone(label="Préalpes Bergame-Brescia", center_lat=45.72, center_lng=9.70, radius_km=65, specificity_weight=0.95),
            ],
        ),
        VisualClue(
            id="c3",
            category="vegetation",
            label="Flore continentale humide préalpine",
            description="Châtaigniers et épicéas bas",
            geo_implication="Nord Italie",
            confidence=0.82,
            regional_zones=[
                ClueFootprintZone(label="Arc préalpin italien", center_lat=45.75, center_lng=9.80, radius_km=140, specificity_weight=0.85),
            ],
        ),
        VisualClue(
            id="c4",
            category="bollard",
            label="Borne SP provinciale lombarde",
            description="Délinéateur italien route provinciale",
            geo_implication="Province de Bergame",
            confidence=0.88,
            regional_zones=[
                ClueFootprintZone(label="Province de Bergame (BG)", center_lat=45.70, center_lng=9.68, radius_km=45, specificity_weight=0.95),
            ],
        ),
    ]

    hotspots = compute_clue_zone_intersections(clues, top_k=2)
    assert len(hotspots) >= 1
    top = hotspots[0]
    assert top.matched_clues_count == 4
    # Le pic #1 est bien centré sur Bergame (~45.7, ~9.7) et NON sur Rome (~41.9, ~12.5) !
    assert 45.2 <= top.center_lat <= 46.2
    assert 9.1 <= top.center_lng <= 10.3

    # 2. Garde-fou strict >= 95 % sur la recherche d'image inversée
    cands = [
        _CandidateVisualHit(source="ddgs_images", title="Sosie Milan 91%", page_url="https://ex/1", image_url="https://ex/1.jpg"),
        _CandidateVisualHit(source="wikimedia_commons", title="Église exacte Bergame", page_url="https://ex/2", image_url="https://ex/2.jpg", lat=45.704, lng=9.662),
    ]
    # Un match à 94 % doit être REJETÉ !
    rejected_only, best_rej = filter_verified_reverse_matches(
        cands,
        [_RawSingleMatchAudit(candidate_number=1, is_exact_same_physical_place=True, identity_score=94)],
    )
    assert rejected_only == []
    assert best_rej == 94

    # Un match à 97 % avec is_exact_same_physical_place=True est ACCEPTÉ !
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

    # 3. Parsing KartaView gratuit sans clé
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
    """Valide mathématiquement les Pistes 1 (Orthophoto centrée), 2 (Azimut + Virage OSM) et 4 (Horizon 3D MNT)."""
    import math

    from backend.tools.aerial_verifier import latlng_to_world_pixels, stitch_centered_orthophoto
    from backend.tools.dem_horizon import (
        ElevationRasterPatch,
        _latlng_to_tile_float,
        compute_skyline_signature,
        decode_terrarium_rgb,
    )
    from backend.tools.osm_geometry_matcher import match_polylines_by_geometry

    # --- Piste 1 : Assemblage orthophoto 560x560 centré au sous-pixel près ---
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

    # --- Piste 2 : Matcher vectoriel OSM (route plein Nord ~0° qui tourne à DROITE vers le Nord-Est + carrefour) ---
    osm_elements = [
        {
            "type": "way",
            "id": 101,
            "nodes": [1, 2, 3, 4],
            "tags": {"highway": "secondary", "ref": "D 42", "name": "Route de la Crête"},
            "geometry": [
                {"lat": 45.0000, "lon": 5.0000},
                {"lat": 45.0005, "lon": 5.0000},  # ~55 m plein Nord (cap 0°)
                {"lat": 45.0010, "lon": 5.0003},  # commence à tourner à droite
                {"lat": 45.0014, "lon": 5.0010},  # franc virage à droite (~50° ENE)
            ],
        },
        {
            "type": "way",
            "id": 102,
            "nodes": [3, 99],  # partage le noeud 3 -> crée un vrai carrefour !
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

    # Si l'on exige un virage à gauche ('left') au cap 2°, cette route ne doit PAS matcher
    matched_left = match_polylines_by_geometry(
        osm_elements,
        target_azimuth_deg=2.0,
        expected_curve="left",
    )
    assert matched_left == []

    # --- Piste 4 : Triangulation d'horizon 3D sur grille MNT Terrarium ---
    # (128 * 256 + 0 + 0) - 32768 = 0.0 m (niveau de la mer)
    assert math.isclose(decode_terrarium_rgb(128, 0, 0), 0.0, abs_tol=1e-3)
    # (133 * 256 + 220 + 0) - 32768 = 1500.0 m
    assert math.isclose(decode_terrarium_rgb(133, 220, 0), 1500.0, abs_tol=1e-3)

    obs_lat, obs_lng = 45.50, 6.50
    xf, yf = _latlng_to_tile_float(obs_lat, obs_lng, 11)
    tx0, ty0 = int(xf) - 1, int(yf) - 1
    w, h = 768, 768
    grid = [200.0] * (w * h)

    # Place un pic montagneux culminant à 2100 m exactement 3 km au Nord (cap 0°) de l'observateur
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
    """Vérifie l'API interactive permettant à l'utilisateur de confirmer ou rejeter un échantillon inversé trié par IA."""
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
            ai_rationale="Même tourelle d'angle et façade jaune.",
        ),
        ReverseImageSample(
            id="rev_1_false",
            cycle=1,
            source="ddgs_images",
            title="Sosie Lviv",
            page_url="https://example.org/lviv",
            image_url="https://example.org/lviv.jpg",
            extracted_location="Lviv Centre",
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
    """Vérifie l'ajout de photos supplémentaires (même endroit pile vs < 500 m) avant Cycle 1, leur CRUD et leur injection dans les agents."""
    forensic_calls: list[tuple[int, str]] = []
    hypothesizer_calls: list[tuple[int, str]] = []

    class _MultiPhotoFakeModels:
        async def generate_content(self, *, model: str, contents, config):
            schema = getattr(config, "response_schema", None)
            name = getattr(schema, "__name__", "")
            # Compte le nombre de Part image (inline_data) envoyés dans contents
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
                    "summary": "Rue pavée européenne observée sous plusieurs angles.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["français"],
                    "ocr_strings": ["Boulangerie de la Croix"],
                    "initial_region_hints": ["Lyon, France"],
                    "clues": [
                        {
                            "category": "business_sign",
                            "label": "Boulangerie de la Croix",
                            "description": "Enseigne visible sur Photo #2",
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
                            "name": "Croix-Rousse, Lyon" if is_second else "Lyon (centre)",
                            "country": "France",
                            "city": "Lyon",
                            "street_hint": "Grande Rue de la Croix-Rousse" if is_second else None,
                            "lat": 45.7742 if is_second else 45.7640,
                            "lng": 4.8278 if is_second else 4.8357,
                            "uncertainty_radius_m": 450.0 if is_second else 6000.0,
                            "prior_confidence": 0.86 if is_second else 0.78,
                            "rationale": "Triangulation multi-photos.",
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
                    "summary": "Localisation triangulée avec les photos supplémentaires.",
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
        # 1. Envoi initial avec photo principale + 2 photos supplémentaires (exact_spot et within_500m)
        resp = await client.post(
            "/api/investigate",
            files=[
                ("image", ("main.jpg", _make_jpeg(640, 480), "image/jpeg")),
                ("extra_images", ("angle_oppose.jpg", _make_jpeg(640, 480), "image/jpeg")),
                ("extra_images", ("carrefour_voisin.jpg", _make_jpeg(640, 480), "image/jpeg")),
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

        # Vérifie que les images supplémentaires sont bien servies par l'API
        extra0_url = st1["additional_photos"][0]["image_url"]
        r_img = await client.get(extra0_url)
        assert r_img.status_code == 200
        assert r_img.headers["content-type"].startswith("image/")

        # ForensicExtractor et GeoHypothesizer doivent avoir reçu les 3 images + les consignes de proximité
        assert len(forensic_calls) == 1
        assert forensic_calls[0][0] == 3
        assert "MÊME ENDROIT PILE" in forensic_calls[0][1]
        assert "MOINS DE 500 M" in forensic_calls[0][1]

        assert len(hypothesizer_calls) == 1
        assert hypothesizer_calls[0][0] == 3
        assert "MÊME ENDROIT PILE" in hypothesizer_calls[0][1]
        assert "MOINS DE 500 M" in hypothesizer_calls[0][1]

        # 2. CRUD entre cycles : ajout d'une 3e photo, changement de proximité, suppression de la 1re extra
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

        # 3. Relance Cycle 2 (/drilldown) -> doit transmettre la nouvelle photo avec sa proximité modifiée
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
        assert last_img_count == 3  # principale + carrefour_voisin (within_500m) + facade_detail (exact_spot)
        assert "facade_detail.jpg" in last_prompt
        assert "angle_oppose.jpg" not in last_prompt
        assert "MÊME ENDROIT PILE" in last_prompt


@pytest.mark.asyncio
async def test_admin_boundaries_search_hover_cache_and_winding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie la recherche/survol de régions & villes (/api/geo/*), l'orientation CCW RFC 7946 et le cache spatial 0 ms."""
    from backend.tools import admin_boundaries as ab

    ab.clear_admin_boundary_caches()

    # 1. Orientation RFC 7946 : un anneau horaire (CW) doit être inversé en anti-horaire (CCW) pour le Globe 3D MapLibre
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

    # 2. Mock HTTP Nominatim pour tester /api/geo/search-areas et /api/geo/area-at + cache spatial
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

        # 1er survol dans Auvergne-Rhône-Alpes -> appel Nominatim reverse
        r_hover1 = await client.get(
            "/api/geo/area-at",
            params={"lat": 45.75, "lng": 4.83, "scope": "region", "zoom": 6.0},
        )
        assert r_hover1.status_code == 200
        area1 = r_hover1.json()["area"]
        assert area1 is not None and area1["short_name"] == "Auvergne-Rhône-Alpes"
        assert http_calls["reverse"] == 1

        # 2e survol sur un autre point de la MÊME région -> doit taper le cache spatial (0 appel réseau !)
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
    """Vérifie qu'une Recherche Spécifique (région ou ville prédéfinie + pile + temps Libre) démarre nativement au Cycle 2 (Venn) et passe au Cycle 3 ensuite."""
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
                    "summary": "Façades ocre et traboule typique de la région.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["français"],
                    "ocr_strings": ["Rue Saint-Jean"],
                    "initial_region_hints": ["Auvergne-Rhône-Alpes, France"],
                    "clues": [
                        {
                            "category": "architecture",
                            "label": "Façade Renaissance ocre",
                            "description": "Architecture du Vieux Lyon",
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
                            "label": "Façades Renaissance ocre",
                            "category": "architecture",
                            "specificity_weight": 0.9,
                            "rationale": "Secteur historique lyonnais",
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
                            "name": "Vieux Lyon (5e arrondissement)",
                            "country": "France",
                            "region": "Auvergne-Rhône-Alpes",
                            "city": "Lyon",
                            "street_hint": "Rue Saint-Jean",
                            "lat": 45.7625,
                            "lng": 4.8273,
                            "uncertainty_radius_m": 650.0,
                            "prior_confidence": 0.89,
                            "rationale": "Ciblé dès le Cycle 2 dans la région prédéfinie.",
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
                    "summary": "Localisé dans le Vieux Lyon via Recherche Spécifique (Cycle 2).",
                    "key_evidence": ["Façade Renaissance ocre"],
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

    # Teste explicitement une RÉGION (rayon > 100 km) en temps LIBRE (time_budget_seconds=None) :
    # doit quand même démarrer directement au Cycle 2 avec le diagramme de Venn !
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
                ("image", ("pile_1.jpg", _make_jpeg(640, 480), "image/jpeg")),
                ("extra_images", ("pile_2.jpg", _make_jpeg(640, 480), "image/jpeg")),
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
        assert st["current_cycle"] == 2  # Recherche spécifique démarre TOUJOURS au Cycle 2 !
        assert st["predefined_area"]["short_name"] == "Auvergne-Rhône-Alpes"
        assert st["predefined_area"]["area_type"] == "region"
        assert len(st["additional_photos"]) == 1
        assert all(c["cycle"] == 2 for c in st["candidates"])

        # Impossible de revenir au Cycle 1 (le Cycle 2 est le cycle initial de la Recherche Spécifique)
        r_rb = await client.post(f"/api/investigations/{inv_id}/rollback-cycle")
        assert r_rb.status_code == 400

        # ForensicExtractor doit avoir reçu les 2 photos + la directive Région Prédéfinie
        assert len(forensic_prompts) == 1
        assert forensic_prompts[0][0] == 2
        assert "RÉGION / ZONE PRÉDÉFINIE" in forensic_prompts[0][1]
        assert "Auvergne-Rhône-Alpes, France" in forensic_prompts[0][1]

        # Recherche spécifique => Cycle 2 Venn exécuté immédiatement dans la région !
        assert len(venn_calls) == 1
        assert "Auvergne-Rhône-Alpes, France" in venn_calls[0]
        assert len(hypothesizer_prompts) == 1
        assert "DIRECTIVE TRIANGULATION RÉGION" in hypothesizer_prompts[0]

        # L'export Markdown mentionne la zone prédéfinie
        r_md = await client.get(f"/api/investigations/{inv_id}/export?format=markdown")
        assert r_md.status_code == 200
        assert "Auvergne-Rhône-Alpes, France" in r_md.text


@pytest.mark.asyncio
async def test_libre_mode_never_raises_budget_exceeded_error_across_fallback_chain() -> None:
    """Non-régression : en mode temps Libre (deadline_monotonic=None), même en prod (_injected_clients=None), aucune erreur 'Temps imparti du cycle atteint' ne survient."""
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
            contents="test libre mode",
            config=cfg,
            role="reasoning",
            thinking_level="high",
            deadline_monotonic=None,
        )
    except GeminiBudgetExceededError as exc:
        pytest.fail(f"Mode Libre ne doit JAMAIS lever GeminiBudgetExceededError : {exc}")

    assert resp.text == "ok-from-fallback"
    assert "gemini-3.8-flash" in model_used
    assert "gemini-4-hydrogen" in seen_models


@pytest.mark.asyncio
async def test_smart_role_split_reserves_reasoning_models_for_hypothesizer() -> None:
    """Piste 3 : l'extraction forensique et le verdict final tournent sur fast_model, réservant 100 % du modèle fort à GeoHypothesizer."""
    calls_by_schema: list[tuple[str, str]] = []

    class _RoleTrackingModels:
        async def generate_content(self, *, model: str, contents, config):
            schema = getattr(config, "response_schema", None)
            name = getattr(schema, "__name__", "text")
            calls_by_schema.append((name, model))
            if name == "_RawForensicOutput":
                data = {
                    "summary": "Rue urbaine française.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["français"],
                    "ocr_strings": ["Pharmacie"],
                    "initial_region_hints": ["Bordeaux, France"],
                    "clues": [
                        {
                            "category": "business_sign",
                            "label": "Pharmacie",
                            "description": "Croix verte",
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
                            "name": "Bordeaux Centre",
                            "country": "France",
                            "city": "Bordeaux",
                            "lat": 44.8378,
                            "lng": -0.5792,
                            "uncertainty_radius_m": 4500.0,
                            "prior_confidence": 0.82,
                            "rationale": "Triangulation sur modèle fort.",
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
                    "summary": "Verdict consolidé.",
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
    """Valide une enquête complète 100 % OpenRouter (0 clé Gemini), tool-calling multi-tours, <think> strip et catalogue live."""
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

        # 1. Extraction forensique (multimodale image_url)
        if "_RawForensicOutput" in sys_txt:
            user_msgs = [m for m in payload["messages"] if m.get("role") == "user"]
            assert isinstance(user_msgs[0]["content"], list)
            assert any(
                p.get("type") == "image_url" and str(p["image_url"]["url"]).startswith("data:image/jpeg;base64,")
                for p in user_msgs[0]["content"]
            )
            body_json = json.dumps(
                {
                    "summary": "Façade alpine suisse avec horloge et pavés.",
                    "estimated_hemisphere": "north",
                    "driving_side": "right",
                    "detected_languages": ["allemand"],
                    "ocr_strings": ["Zytglogge"],
                    "initial_region_hints": ["Berne, Suisse"],
                    "clues": [
                        {
                            "category": "landmark",
                            "label": "Tour horloge Zytglogge",
                            "description": "Tour médiévale",
                            "ocr_text": "Zytglogge",
                            "geo_implication": "Berne, Suisse",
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
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": f"<think>Analyse alpine</think>{body_json}"}}],
                },
            )

        # 2. Boucle Tool Calling OpenRouter (Tour 1 -> appelle geocode_place ; Tour 2 -> conclut en JSON)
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
                        {"level": "city", "label": "Berne, Suisse", "center_lat": 46.9480, "center_lng": 7.4478, "radius_km": 4.0}
                    ],
                    "candidates": [
                        {
                            "name": "Zytglogge, Berne",
                            "country": "Suisse",
                            "city": "Berne",
                            "street_hint": "Kramgasse",
                            "lat": 46.9480,
                            "lng": 7.4478,
                            "uncertainty_radius_m": 250.0,
                            "prior_confidence": 0.92,
                            "rationale": "Tour Zytglogge confirmée via geocode_place.",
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

        # 3. Verdict final
        verdict_json = json.dumps(
            {
                "best_candidate_id": "c1_cand_01",
                "lat": 46.9480,
                "lng": 7.4478,
                "estimated_error_m": 250.0,
                "confidence_score": 91,
                "location_label": "Zytglogge, Berne, Suisse",
                "country": "Suisse",
                "city": "Berne",
                "address_or_street": "Kramgasse",
                "summary": "Localisé sur OpenRouter Vision avec outil geocode_place.",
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
                description="Géocode un lieu",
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
        # Vérifie le catalogue live OpenRouter Vision (filtre les modèles texte-seul)
        r_or_models = await client.get("/api/openrouter/models?refresh=true")
        assert r_or_models.status_code == 200
        or_ids = {m["id"] for m in r_or_models.json()["models"]}
        assert "nvidia/nemotron-3.5-super-vl:free" in or_ids
        assert "text-only/no-vision:free" not in or_ids

        # Lance une enquête complète AVEC 0 clé Gemini et UNIQUEMENT une clé OpenRouter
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
        assert state_data["verdict"]["city"] == "Berne"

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
    """En mode hybride (Gemini + OpenRouter), si Hydrogen et 3.8-Flash renvoient 503, bascule sur OpenRouter Vision fort AVANT flash-lite."""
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

    # 1. Rôle 'reasoning' : Hydrogen (503) -> 3.8-Flash (503) -> OpenRouter Nemotron Vision (SUCCÈS, flash-lite jamais appelé!)
    parsed, model_used = await gw.generate_structured(
        contents="Analyse cette scène",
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

    # 2. Rôle 'fast' (forensic Pass 1) : reste sur gemini-3.5-flash-lite pour économiser le quota OpenRouter !
    fast_parsed, fast_model = await gw.generate_structured(
        contents="Extraction rapide",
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
    Non-régression des 2 tests terrain :
      1. Seul `nvidia/nemotron-3.5-super-vl:free` est tenté sur OpenRouter (aucune descente vers gemma/qwen/openrouter-free).
      2. En cas de timeout Nemotron, bascule immédiate sur la chaîne horizontale Gemini en partant de `gemini-4-hydrogen`
         (Clé #1 -> Clé #2), puis `gemini-3.8-flash` (Clé #1 -> Clé #2).
      3. Si le tour 1 a exécuté un tool call sur OpenRouter (sans `thought_signature`), la reprise sur Gemini au tour 2
         convertit l'historique non signé en résumé textuel afin de ne JAMAIS déclencher HTTP 400 `missing thought_signature`.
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
        # Vérifie que l'effort reasoning sur :free est plafonné à "medium" (jamais "high" bloquant)
        if "reasoning" in payload:
            assert payload["reasoning"]["effort"] in ("low", "medium")
        if or_call_counter == 1:
            # Tour 1 : Nemotron répond par un appel d'outil (sans thought_signature Google)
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
                                            "arguments": json.dumps({"query": "Lauterbrunnen, Suisse"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        # Tour 2 : Nemotron passe en timeout -> doit basculer DIRECTEMENT sur la chaîne horizontale Gemini !
        raise httpx.ReadTimeout("Simulated Nemotron read timeout")

    def _make_gemini_key_client(key_idx: int):
        class _KeyModels:
            async def generate_content(self, *, model: str, contents, config):
                gemini_attempts.append((key_idx, model))
                # Vérifie qu'AUCUNE Part function_call non signée n'est transmise à Gemini (sinon HTTP 400)
                if isinstance(contents, list):
                    for item in contents:
                        for part in getattr(item, "parts", None) or []:
                            fc = getattr(part, "function_call", None)
                            if fc is not None:
                                assert getattr(part, "thought_signature", None), (
                                    "Gemini ne doit jamais recevoir un function_call sans thought_signature !"
                                )
                    serialized = " ".join(
                        str(getattr(p, "text", "") or "")
                        for item in contents
                        for p in (getattr(item, "parts", None) or [])
                    )
                    assert "Lauterbrunnen" in serialized
                # Clé #1 sur Hydrogen renvoie 429 -> rotation horizontale vers Clé #2 sur Hydrogen !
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
        return {"places": [{"name": "Lauterbrunnen, Canton de Berne", "lat": 46.5935, "lng": 7.9091}]}

    result = await gw.generate_with_tools(
        initial_contents=["Localise ce chalet alpin"],
        config=cfg,
        system_instruction="Expert GEOINT",
        function_declarations=[
            genai_types.FunctionDeclaration(
                name="geocode_place",
                description="Géocode un lieu",
                parameters_json_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            )
        ],
        tool_executor=_exec_tool,
        thinking_level="high",
        max_tool_rounds=2,
    )

    await or_mock_client.aclose()

    # 1. Aucun autre modèle OpenRouter que Nemotron n'a été appelé !
    assert set(or_models_called) == {"nvidia/nemotron-3.5-super-vl:free"}
    # 2. Bascule immédiate sur la chaîne horizontale Gemini en commençant par Hydrogen Clé #1 -> Clé #2 !
    assert gemini_attempts == [(1, "gemini-4-hydrogen"), (2, "gemini-4-hydrogen")]
    assert "gemini-4-hydrogen (Clé #2)" == result.model_used
    assert "Lauterbrunnen" in result.text


@pytest.mark.asyncio
async def test_paid_gemini_api_option_neon_routing_isolation_and_no_secret_leak() -> None:
    """Vérifie l'option API Gemini Payante (Tier 1) + gemini-4-neon : isolation 0 € stricte, mode hybride, paid-only, garde 400 et 0 fuite de clé."""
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
                        "summary": "Chalet bernois avec volets en bois et montagne enneigée.",
                        "estimated_hemisphere": "north",
                        "driving_side": "right",
                        "detected_languages": ["allemand"],
                        "ocr_strings": ["Grindelwald"],
                        "initial_region_hints": ["Oberland bernois, Suisse"],
                        "clues": [
                            {
                                "category": "architecture",
                                "label": "Chalet bernois",
                                "description": "Balcon sculpté en mélèze",
                                "ocr_text": None,
                                "geo_implication": "Canton de Berne, Suisse",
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
                                "label": "Grindelwald, Suisse",
                                "center_lat": 46.6242,
                                "center_lng": 8.0414,
                                "radius_km": 6.0,
                            }
                        ],
                        "candidates": [
                            {
                                "name": "Grindelwald",
                                "country": "Suisse",
                                "region": "Canton de Berne",
                                "city": "Grindelwald",
                                "street_hint": "Dorfstrasse",
                                "lat": 46.6242,
                                "lng": 8.0414,
                                "uncertainty_radius_m": 1500.0,
                                "prior_confidence": 0.91,
                                "rationale": "Ciblage haute précision via Gemini 4 Neon Tier 1.",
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
                        "location_label": "Grindelwald, Suisse",
                        "country": "Suisse",
                        "region": "Canton de Berne",
                        "city": "Grindelwald",
                        "address_or_street": "Dorfstrasse",
                        "summary": "Localisation confirmée à Grindelwald.",
                        "key_evidence": ["Chalet bernois"],
                        "caveats": [],
                    }
                else:
                    data = {}
                return SimpleNamespace(text=json.dumps(data), parsed=None, candidates=[], function_calls=[])

        return SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))

    secret_paid_token = "paid-dummy-secret-tier1-unit-test"

    # --- Scénario 1 & 2 : Free Tier + Paid Tier 1 coexistent ---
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
        # 1) use_paid_api=False -> ISOLATION 0 € STRICTE : paid_client ne doit JAMAIS être appelé !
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
        assert paid_calls == [], f"La clé payante ne doit jamais être appelée quand use_paid_api=False ({paid_calls})"
        assert ("gemini-4-hydrogen", "_RawHypothesesOutput") in free_calls
        assert ("gemini-3.5-flash-lite", "_RawForensicOutput") in free_calls

        # 2) use_paid_api=True (sans reasoning_model explicite -> défaut gemini-4-neon !)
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

        # Le raisonnement tourne sur paid_client avec gemini-4-neon, JAMAIS sur free_client !
        assert ("gemini-4-neon", "_RawHypothesesOutput") in paid_calls
        assert all(model != "gemini-4-neon" for model, _ in free_calls)
        # Les tâches rapides (Forensics, Verdict) restent sur free_client à 0 € !
        assert ("gemini-3.5-flash-lite", "_RawForensicOutput") in free_calls
        assert ("gemini-3.5-flash-lite", "_RawFinalVerdictOutput") in free_calls
        assert all(schema not in ("_RawForensicOutput", "_RawFinalVerdictOutput") for _, schema in paid_calls)

        st_paid = (await client.get(f"/api/investigations/{inv_paid}")).json()
        assert st_paid["status"] == "completed"
        assert st_paid["active_reasoning_model"] == "gemini-4-neon (Payant · Tier 1)"
        assert secret_paid_token not in json.dumps(st_paid)

        r_json_exp = await client.get(f"/api/investigations/{inv_paid}/export?format=json")
        r_md_exp = await client.get(f"/api/investigations/{inv_paid}/export?format=markdown")
        assert r_json_exp.status_code == 200 and secret_paid_token not in r_json_exp.text
        assert r_md_exp.status_code == 200 and secret_paid_token not in r_md_exp.text

    # --- Scénario 3 : Garde HTTP 400 si Neon / use_paid_api demandé SANS clé payante ---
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
        assert "clé API Gemini payante" in r_err_neon.json()["detail"]

        r_err_toggle = await client.post(
            "/api/investigate",
            files={"image": ("no_paid2.jpg", _make_jpeg(), "image/jpeg")},
            data={"model_config": json.dumps({"use_paid_api": True})},
        )
        assert r_err_toggle.status_code == 400

    # --- Scénario 4 : Mode 100 % clé payante (0 clé Free Tier) ---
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
        assert len(provs) == 8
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









