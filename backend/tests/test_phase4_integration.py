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


