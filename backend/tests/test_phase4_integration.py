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
async def test_multi_api_key_rotation_stays_on_hydrogen_and_passes_handoff_context() -> None:
    """Quand la Clé #1 touche un 429 sur gemini-4-hydrogen, bascule sur la Clé #2 EN GARDANT gemini-4-hydrogen + injecte le handoff."""
    received_sys_instructions: list[str] = []

    class _RateLimit429(Exception):
        code = 429

    class _Key1Models:
        async def generate_content(self, *, model: str, contents, config):
            raise _RateLimit429("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDay")

    class _Key2Models:
        async def generate_content(self, *, model: str, contents, config):
            received_sys_instructions.append(str(getattr(config, "system_instruction", "")))
            return SimpleNamespace(text='{"status": "ok"}', parsed=None, candidates=[], function_calls=[])

    pool = [
        SimpleNamespace(aio=SimpleNamespace(models=_Key1Models())),
        SimpleNamespace(aio=SimpleNamespace(models=_Key2Models())),
    ]
    settings = Settings(GEMINI_API_KEY="key1", GEMINI_API_KEYS="key2")
    gw = GeminiGateway(settings=settings, clients_pool=pool, max_retries_per_model=1, base_backoff_seconds=0.01)

    switches: list[tuple[str, str, str]] = []
    resp, used_slot, _ = await gw._invoke_raw(  # noqa: SLF001
        contents="test",
        config=settings.resolve_model_config(),
        system_instruction="Base system prompt.",
        handoff_context="Textes OCR déjà extraits : GYD sport, IL RITROVO, 45.",
        on_model_switch=lambda fr, to, reason, st, ra: switches.append((fr, to, reason)),
    )

    assert resp.text == '{"status": "ok"}'
    # Reste sur gemini-4-hydrogen en utilisant Clé #2 !
    assert used_slot == "gemini-4-hydrogen (Clé #2)"
    assert switches == [("gemini-4-hydrogen (Clé #1)", "gemini-4-hydrogen (Clé #2)", "429_key_rotated")]
    assert "REPRISE DE CONTEXTE" in received_sys_instructions[0]
    assert "GYD sport, IL RITROVO, 45" in received_sys_instructions[0]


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


