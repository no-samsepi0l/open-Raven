"""Passerelle asynchrone Gemini (google-genai) : multi-clés API, rate-limit, backoff 429, timeout et fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from backend.core.config import Settings, get_settings
from backend.core.model_registry import clamp_thinking_level, get_model_spec
from backend.core.rate_limiter import ModelCircuitBreaker, SlidingWindowRateLimiter
from backend.schemas.models import ResolvedModelConfig, ThinkingLevel

logger = logging.getLogger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)

ModelSwitchCallback = Callable[[str, str, str, int | None, float | None], None]
ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]

DEFAULT_CALL_TIMEOUT_SECONDS = 90.0


class GeminiConfigError(RuntimeError):
    """Levée lorsque GEMINI_API_KEY / GEMINI_API_KEYS est absente ou invalide."""


class GeminiExhaustedError(RuntimeError):
    """Levée lorsque tous les couples (modèle, clé API) de la chaîne de fallback sont indisponibles."""


class GeminiBudgetExceededError(GeminiExhaustedError):
    """Levée lorsque le temps imparti choisi par l'utilisateur est atteint afin de conclure sans dépassement."""


@dataclass
class GeminiCallResult:
    text: str
    model_used: str
    thinking_level_used: str | None = None
    grounding_urls: list[str] | None = None


@dataclass
class KeyProbeEntry:
    """Résultat du sondage pour une clé API (indexée 1..N, sans jamais stocker le secret)."""

    key_index: int
    best_model: str | None
    best_model_tier: int
    latency_ms: float
    exhausted_models: set[str] = field(default_factory=set)
    timed_out_models: set[str] = field(default_factory=set)
    invalid_key: bool = False


@dataclass
class KeyRoutingPlan:
    """Plan de routage ciblé généré au début de chaque nouvelle photo (réutilisé sur les cycles suivants)."""

    pool_signature: tuple[tuple[int, int], ...]
    model_chain: list[str]
    entries: list[KeyProbeEntry]
    probed_at_monotonic: float = field(default_factory=time.monotonic)

    def describe_french(self) -> str:
        parts: list[str] = []
        for entry in self.entries:
            if entry.invalid_key:
                parts.append(f"Clé #{entry.key_index} (invalide)")
            elif entry.best_model:
                parts.append(f"Clé #{entry.key_index} → {entry.best_model} ({int(round(entry.latency_ms))}ms)")
            else:
                parts.append(f"Clé #{entry.key_index} (quota épuisé)")
        return " · ".join(parts)


_THINKING_STEP_ORDER: tuple[ThinkingLevel, ...] = ("low", "medium", "high", "xhigh")


def _step_down_thinking_level(
    model_id: str,
    current: ThinkingLevel | None,
    *,
    aggressive: bool = False,
) -> ThinkingLevel | None:
    """Descend le niveau de réflexion d'un cran (ou directement vers 'low' sous budget temps serré)."""
    if current is None:
        return None
    spec = get_model_spec(model_id)
    allowed = [lvl for lvl in _THINKING_STEP_ORDER if lvl in spec.allowed_thinking_levels]
    if not allowed or current not in allowed:
        return None
    idx = allowed.index(current)
    if idx <= 0:
        return None
    if aggressive:
        return allowed[0]
    return allowed[idx - 1]


def _extract_http_status(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    msg = str(exc)
    match = re.search(r"\b(429|504|503|502|500|400|403|404)\b", msg)
    return int(match.group(1)) if match else None


def _is_daily_quota_error(exc: Exception) -> bool:
    text = str(exc).lower()
    markers = (
        "perday",
        "per_day",
        "daily",
        "requestsperday",
        "limit: 0",
        "quota exceeded for metric",
    )
    return any(m in text for m in markers)


def _extract_retry_after(exc: Exception) -> float | None:
    text = str(exc)
    match = re.search(
        r"(?:retry(?:\s+in|\s+after|delay)?['\"\s:=]+)(\d+(?:\.\d+)?)\s*s",
        text,
        re.IGNORECASE,
    )
    if match:
        return min(62.0, float(match.group(1)))
    return None


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [idx for idx in (start_obj, start_arr) if idx != -1]
    if not starts:
        return text.strip()
    start = min(starts)
    end_char = "}" if text[start] == "{" else "]"
    end = text.rfind(end_char)
    return text[start : end + 1].strip() if end > start else text[start:].strip()


def _extract_response_text(response: Any) -> str:
    """Extrait de façon défensive le texte utile (hors blocs internes `thought=True`)."""
    try:
        direct = getattr(response, "text", None)
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
    except Exception:
        pass

    candidates = getattr(response, "candidates", None) or []
    chunks: list[str] = []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            if getattr(part, "thought", False):
                continue
            txt = getattr(part, "text", None)
            if isinstance(txt, str) and txt:
                chunks.append(txt)
    return "".join(chunks).strip()


def _describe_empty_response(response: Any) -> str:
    """Construit un diagnostic lisible lorsqu'un appel HTTP 200 Gemini ne renvoie aucun texte."""
    details: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        fr = getattr(candidates[0], "finish_reason", None)
        if fr is not None:
            details.append(f"finish_reason={fr}")
    else:
        details.append("candidates=0")

    pf = getattr(response, "prompt_feedback", None)
    block_reason = getattr(pf, "block_reason", None)
    if block_reason is not None:
        details.append(f"block_reason={block_reason}")

    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        thoughts = getattr(usage, "thoughts_token_count", None)
        out_toks = getattr(usage, "candidates_token_count", None)
        if thoughts is not None or out_toks is not None:
            details.append(f"thoughts_tokens={thoughts}, output_tokens={out_toks}")

    return ", ".join(details) if details else "empty_payload"


class GeminiGateway:
    """Point d'entrée unique vers Gemini : sondage parallèle multi-clés, descente horizontale par modèle, timeout strict."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        clients_pool: list[Any] | None = None,
        max_retries_per_model: int = 2,
        base_backoff_seconds: float = 2.0,
        call_timeout_seconds: float = DEFAULT_CALL_TIMEOUT_SECONDS,
        enable_key_probing: bool | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._injected_clients: list[Any] | None = (
            list(clients_pool) if clients_pool is not None else ([client] if client is not None else None)
        )
        self._clients_by_key: dict[str, Any] = {}
        self._semaphore = asyncio.Semaphore(self._settings.max_concurrent_gemini)
        self._min_spacing = 0.0 if self._injected_clients is not None else 2.2
        self._rpm_limiter = SlidingWindowRateLimiter(
            rpm=self._settings.rate_limit_rpm,
            min_interval_seconds=self._min_spacing,
        )
        self._rpm_limiters_by_key: dict[int, SlidingWindowRateLimiter] = {}
        self._circuit_breaker = ModelCircuitBreaker()
        self._routing_plans: dict[tuple[tuple[int, int], ...], KeyRoutingPlan] = {}
        self._enable_key_probing = (
            (self._injected_clients is None) if enable_key_probing is None else enable_key_probing
        )
        self._grounding_quota_unavailable = False
        self._max_retries = max_retries_per_model
        self._base_backoff = base_backoff_seconds
        self._call_timeout = call_timeout_seconds

    @property
    def circuit_breaker(self) -> ModelCircuitBreaker:
        return self._circuit_breaker

    def _get_key_rpm_limiter(self, key_index: int) -> SlidingWindowRateLimiter:
        limiter = self._rpm_limiters_by_key.get(key_index)
        if limiter is None:
            limiter = SlidingWindowRateLimiter(
                rpm=self._settings.rate_limit_rpm,
                min_interval_seconds=self._min_spacing,
            )
            self._rpm_limiters_by_key[key_index] = limiter
        return limiter

    @staticmethod
    def _pool_signature(pool: list[tuple[int, Any]]) -> tuple[tuple[int, int], ...]:
        """Empreinte opaque en mémoire du pool de clients (aucun secret stocké)."""
        return tuple((k_idx, id(cli)) for k_idx, cli in pool)

    def get_active_routing_plan(self, api_keys: list[str] | None = None) -> KeyRoutingPlan | None:
        try:
            pool = self._resolve_client_pool(api_keys)
        except Exception:
            return None
        return self._routing_plans.get(self._pool_signature(pool))

    async def probe_and_rank_keys(
        self,
        *,
        config: ResolvedModelConfig,
        api_keys: list[str] | None = None,
        deadline_monotonic: float | None = None,
        probe_timeout_s: float = 8.0,
    ) -> KeyRoutingPlan | None:
        """
        Sondage parallèle par paliers au début de chaque nouvelle analyse photo :
          1. Envoie en simultané une micro-requête avec le modèle le plus fort (`reasoning_model`, ex. Hydrogen)
             à TOUTES les clés API. Les clés qui répondent sont classées en tête (les plus rapides d'abord)
             et immédiatement sorties du sondage (pas besoin de tester les sous-modèles sur ces clés !).
          2. Pour les clés restantes uniquement, passe au sous-modèle suivant (`3.8-flash`, `3.7-flash`, ...)
             en simultané, en court-circuitant chaque clé dès qu'elle répond.
          3. Réinitialise les cooldowns obsolètes d'anciennes enquêtes puis enregistre le plan ciblé
             qui sera réutilisé sans re-sondage durant tous les cycles (1, 2, 3...) de cette photo.
        """
        if not self._enable_key_probing:
            return None

        pool = self._resolve_client_pool(api_keys)
        chain = self._build_fallback_chain(config, role="reasoning")
        signature = self._pool_signature(pool)

        # Nouvelle analyse photo : purge les anciens cooldowns des clés sondées pour repartir d'un état frais
        for k_idx, _ in pool:
            for model_id in chain:
                self._circuit_breaker.reset(f"{model_id}@key{k_idx}")

        entries_by_key: dict[int, KeyProbeEntry] = {
            k_idx: KeyProbeEntry(
                key_index=k_idx,
                best_model=None,
                best_model_tier=999,
                latency_ms=float("inf"),
            )
            for k_idx, _ in pool
        }
        remaining: list[tuple[int, Any]] = list(pool)

        async def _probe_single(
            key_idx: int,
            cli: Any,
            model_id: str,
            timeout_s: float,
        ) -> tuple[int, str, float, Exception | None]:
            t0 = time.monotonic()
            clamped = clamp_thinking_level(model_id, "low")
            include_thinking = clamped is not None

            for attempt_idx in range(2):
                cfg_kwargs: dict[str, Any] = {
                    "max_output_tokens": 256 if include_thinking else 16,
                }
                if include_thinking and clamped is not None:
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=clamped)
                probe_cfg = types.GenerateContentConfig(**cfg_kwargs)
                try:
                    await asyncio.wait_for(
                        cli.aio.models.generate_content(
                            model=model_id,
                            contents="Réponds uniquement OK.",
                            config=probe_cfg,
                        ),
                        timeout=timeout_s,
                    )
                    return key_idx, "ok", (time.monotonic() - t0) * 1000.0, None
                except asyncio.CancelledError:
                    raise
                except asyncio.TimeoutError:
                    return key_idx, "timeout", (time.monotonic() - t0) * 1000.0, None
                except Exception as exc:
                    status = _extract_http_status(exc)
                    msg_lower = str(exc).lower()
                    if attempt_idx == 0 and status == 400 and include_thinking and "thinking" in msg_lower:
                        include_thinking = False
                        continue
                    if status in (401, 403) and any(
                        tok in msg_lower for tok in ("api key", "unauthenticated", "permission", "invalid", "key")
                    ):
                        return key_idx, "invalid_key", (time.monotonic() - t0) * 1000.0, exc
                    if status == 429 or "resource_exhausted" in msg_lower:
                        return key_idx, "quota", (time.monotonic() - t0) * 1000.0, exc
                    if status == 404 or "not found" in msg_lower:
                        return key_idx, "unavailable_model", (time.monotonic() - t0) * 1000.0, exc
                    return key_idx, "transient", (time.monotonic() - t0) * 1000.0, exc

            return key_idx, "transient", (time.monotonic() - t0) * 1000.0, None

        for tier_idx, model_id in enumerate(chain):
            if not remaining:
                break
            if deadline_monotonic is not None:
                rem = deadline_monotonic - time.monotonic()
                if rem < 12.0:
                    break
                base_tier_t = probe_timeout_s if tier_idx == 0 else min(probe_timeout_s, 5.5)
                tier_timeout = min(base_tier_t, max(2.5, (rem - 10.0) * 0.25))
            else:
                tier_timeout = probe_timeout_s if tier_idx == 0 else min(probe_timeout_s, 5.5)

            # Envoi STRICTEMENT SIMULTANÉ à toutes les clés encore non classées sur ce palier modèle
            probe_results = await asyncio.gather(
                *(_probe_single(k_idx, cli, model_id, tier_timeout) for k_idx, cli in remaining)
            )

            next_remaining: list[tuple[int, Any]] = []
            cli_by_key = dict(remaining)
            for k_idx, outcome, elapsed_ms, exc in probe_results:
                entry = entries_by_key[k_idx]
                if outcome == "ok":
                    entry.best_model = model_id
                    entry.best_model_tier = tier_idx
                    entry.latency_ms = elapsed_ms
                    # Court-circuit : cette clé répond sur ce palier, inutile de tester les modèles inférieurs !
                elif outcome == "invalid_key":
                    entry.invalid_key = True
                elif outcome in ("quota", "unavailable_model"):
                    entry.exhausted_models.add(model_id)
                    daily = (outcome == "unavailable_model") or (exc is not None and _is_daily_quota_error(exc))
                    self._circuit_breaker.trip(
                        f"{model_id}@key{k_idx}",
                        cooldown_seconds=900.0 if daily else 55.0,
                        reason=f"probe_{outcome}",
                    )
                    next_remaining.append((k_idx, cli_by_key[k_idx]))
                else:
                    # Simple timeout ou erreur transitoire : NE marque PAS le quota comme épuisé !
                    if outcome == "timeout":
                        entry.timed_out_models.add(model_id)
                    next_remaining.append((k_idx, cli_by_key[k_idx]))

            remaining = next_remaining

        ranked_entries = sorted(
            entries_by_key.values(),
            key=lambda e: (1 if e.invalid_key else 0, e.best_model_tier, e.latency_ms, e.key_index),
        )
        plan = KeyRoutingPlan(
            pool_signature=signature,
            model_chain=list(chain),
            entries=ranked_entries,
        )
        self._routing_plans[signature] = plan
        logger.info("Sondage parallèle multi-clés terminé : %s", plan.describe_french())
        return plan

    def _build_ordered_slots(
        self,
        *,
        pool: list[tuple[int, Any]],
        chain: list[str],
        role: str,
    ) -> tuple[list[tuple[str, int, Any]], dict[int, KeyProbeEntry]]:
        """
        Construit la séquence de slots en DESCENTE HORIZONTALE (par palier de modèle) :
          1. Épuise d'abord TOUTES les clés disponibles sur le modèle le plus fort (`gemini-4-hydrogen`),
             classées de la plus rapide à la plus lente d'après le sondage parallèle (en sautant les clés
             déjà connues à 429 sur ce palier).
          2. Seulement quand aucune clé ne peut plus répondre sur ce modèle, descend au palier inférieur
             (`gemini-3.8-flash` -> `3.7-flash` -> ...), en priorisant sur chaque palier les clés déjà
             vérifiées vivantes dessus, puis les autres clés non épuisées.
          -> Maintient la puissance maximale (Hydrogen) et laisse les fenêtres RPM/TPM (60s) se recharger !
        """
        plan = self._routing_plans.get(self._pool_signature(pool))
        pool_by_idx = dict(pool)
        entries_map: dict[int, KeyProbeEntry] = {}

        base_keys: list[tuple[int, Any, KeyProbeEntry | None]] = []
        if plan is not None:
            seen_keys: set[int] = set()
            valid_entries = [e for e in plan.entries if not e.invalid_key] or list(plan.entries)
            for entry in valid_entries:
                if entry.key_index in pool_by_idx and entry.key_index not in seen_keys:
                    base_keys.append((entry.key_index, pool_by_idx[entry.key_index], entry))
                    entries_map[entry.key_index] = entry
                    seen_keys.add(entry.key_index)
            for k_idx, cli in pool:
                if k_idx not in seen_keys:
                    base_keys.append((k_idx, cli, None))
        else:
            base_keys = [(k_idx, cli, None) for k_idx, cli in pool]

        slots: list[tuple[str, int, Any]] = []
        for model_id in chain:
            # Sur chaque palier modèle, priorise les clés vérifiées directement sur ce modèle (plus rapides d'abord),
            # puis les clés classées sur un palier supérieur (court-circuitées au sondage -> probablement fraîches ici).
            def _tier_sort_key(item: tuple[int, Any, KeyProbeEntry | None]) -> tuple[int, int, float, int]:
                k_idx, _cli, entry = item
                if entry is None:
                    return (1, 999, float("inf"), k_idx)
                exact_hit = 0 if entry.best_model == model_id else 1
                return (exact_hit, entry.best_model_tier, entry.latency_ms, k_idx)

            tier_keys = sorted(base_keys, key=_tier_sort_key) if plan is not None else base_keys
            for k_idx, cli, entry in tier_keys:
                if (
                    entry is not None
                    and model_id in entry.exhausted_models
                    and self._circuit_breaker.is_open(f"{model_id}@key{k_idx}")
                ):
                    continue
                slots.append((model_id, k_idx, cli))

        if not slots:
            slots = [(model_id, k_idx, cli) for model_id in chain for k_idx, cli, _ in base_keys]
        return slots, entries_map

    def _resolve_client_pool(self, override_api_keys: list[str] | None = None) -> list[tuple[int, Any]]:
        """Retourne [(key_index_1based, client), ...] sans jamais exposer les clés dans les logs."""
        if self._injected_clients is not None:
            return [(idx + 1, cli) for idx, cli in enumerate(self._injected_clients)]

        merged_keys: list[str] = []
        for raw in list(override_api_keys or []) + self._settings.all_gemini_api_keys:
            k = raw.strip()
            if k and k != "your_gemini_api_key_here" and k not in merged_keys:
                merged_keys.append(k)

        if not merged_keys:
            raise GeminiConfigError(
                "Aucune clé API Gemini configurée. Renseignez GEMINI_API_KEY (ou GEMINI_API_KEYS) dans .env "
                "ou ajoutez vos clés dans Paramètres IA."
            )

        pool: list[tuple[int, Any]] = []
        for idx, key in enumerate(merged_keys, start=1):
            if key not in self._clients_by_key:
                # Désactive les 5 retries cachés tenacity du SDK google-genai pour garder la bascule instantanée !
                self._clients_by_key[key] = genai.Client(
                    api_key=key,
                    http_options=types.HttpOptions(
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )
            pool.append((idx, self._clients_by_key[key]))
        return pool

    def _build_fallback_chain(self, config: ResolvedModelConfig, role: str) -> list[str]:
        # Chaque modèle Free Tier Google AI Studio possède son propre quota journalier (RPD ~20/jour) et RPM indépendant !
        extra_reasoning_relays = (
            ["gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite"]
            if self._injected_clients is None
            else []
        )
        extra_fast_relays = (
            ["gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash"]
            if self._injected_clients is None
            else []
        )
        if role == "fast":
            ordered = [config.fast_model, *extra_fast_relays, config.fallback_model, config.reasoning_model]
        else:
            ordered = [
                config.reasoning_model,
                config.fallback_model,
                *extra_reasoning_relays[:-1],
                config.fast_model,
                *extra_reasoning_relays[-1:],
            ]
        deduped: list[str] = []
        for model_id in ordered:
            m = model_id.strip()
            if m and m not in deduped:
                deduped.append(m)
        return deduped

    def _build_generate_config(
        self,
        *,
        model_id: str,
        system_instruction: str | None,
        thinking_level: ThinkingLevel | None,
        response_schema: type[BaseModel] | None,
        tools: list[types.Tool] | None,
        max_output_tokens: int | None,
        temperature: float | None,
        include_thinking: bool = True,
    ) -> tuple[types.GenerateContentConfig, str | None]:
        spec = get_model_spec(model_id)
        kwargs: dict[str, Any] = {}

        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        # Règle impérative : NE JAMAIS passer temperature ni top_p à gemini-4-hydrogen
        if not spec.disallow_sampling_params and temperature is not None:
            kwargs["temperature"] = temperature

        effective_thinking: str | None = None
        if include_thinking:
            clamped = clamp_thinking_level(model_id, thinking_level)
            if clamped is not None:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=clamped)
                effective_thinking = clamped

        # Sur les modèles à réflexion (Hydrogen, 3.8-flash...), max_output_tokens inclut thoughts_token_count :
        # 16384 laisse ~13k tokens de réflexion + ~3k tokens JSON sans réserver 65k tokens sur le quota TPM Free Tier !
        if effective_thinking is not None:
            kwargs["max_output_tokens"] = max(max_output_tokens or 16384, 16384)
        elif max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens
        else:
            kwargs["max_output_tokens"] = 8192

        if response_schema is not None and not tools:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_schema"] = response_schema

        if tools:
            kwargs["tools"] = tools
            kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)

        return types.GenerateContentConfig(**kwargs), effective_thinking

    @staticmethod
    def _format_slot_label(model_id: str, key_index: int, total_keys: int) -> str:
        return f"{model_id} (Clé #{key_index})" if total_keys > 1 else model_id

    async def _invoke_raw(
        self,
        *,
        contents: Any,
        config: ResolvedModelConfig,
        role: str = "reasoning",
        system_instruction: str | None = None,
        thinking_level: ThinkingLevel | None = None,
        response_schema: type[BaseModel] | None = None,
        tools: list[types.Tool] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        api_keys: list[str] | None = None,
        timeout_override_s: float | None = None,
        deadline_monotonic: float | None = None,
        handoff_context: str | None = None,
        require_non_empty: bool = True,
        on_model_switch: ModelSwitchCallback | None = None,
    ) -> tuple[Any, str, str | None]:
        pool = self._resolve_client_pool(api_keys)
        total_keys = len(pool)
        chain = self._build_fallback_chain(config, role=role)

        # Séquence en DESCENTE HORIZONTALE (par palier de modèle) guidée par le sondage parallèle :
        # toutes les clés vivantes sur le modèle le plus fort (ex. Hydrogen), puis le palier inférieur (3.8-flash...),
        # afin de garder une puissance moyenne maximale et laisser les quotas RPM/TPM (60s) se recharger !
        slots, entries_by_key = self._build_ordered_slots(pool=pool, chain=chain, role=role)
        last_error: Exception | None = None
        switched_from_first = False
        skipped_by_cb = False
        timeout_floor = 0.05 if self._injected_clients is not None else 8.0
        effective_timeout = max(timeout_floor, min(self._call_timeout, timeout_override_s or self._call_timeout))

        def _budget_remaining() -> float | None:
            if deadline_monotonic is None:
                return None
            return deadline_monotonic - time.monotonic()

        for slot_pos, (model_id, key_idx, client) in enumerate(slots):
            rem_before_slot = _budget_remaining()
            if rem_before_slot is not None and rem_before_slot <= 2.5:
                raise GeminiBudgetExceededError(
                    "Temps imparti du cycle atteint — arrêt des tentatives Gemini pour conclure dans le délai choisi."
                )

            cb_key = f"{model_id}@key{key_idx}"
            key_entry = entries_by_key.get(key_idx)
            key_rpm_limiter = self._get_key_rpm_limiter(key_idx)
            next_slot = slots[slot_pos + 1] if slot_pos + 1 < len(slots) else None
            current_label = self._format_slot_label(model_id, key_idx, total_keys)
            next_label = (
                self._format_slot_label(next_slot[0], next_slot[1], total_keys) if next_slot else None
            )

            if self._circuit_breaker.is_open(cb_key) and next_slot is not None:
                reason = self._circuit_breaker.open_reason(cb_key) or "circuit_breaker_open"
                logger.debug("Slot %s en cooldown (%s) -> saut vers %s", current_label, reason, next_label)
                switched_from_first = True
                skipped_by_cb = True
                continue

            if skipped_by_cb and on_model_switch:
                skipped_by_cb = False
                first_label = self._format_slot_label(slots[0][0], slots[0][1], total_keys)
                on_model_switch(first_label, current_label, "circuit_breaker_relay", 429, None)

            # En cas de bascule sur un sous-modèle (même clé) ou une autre clé, injecte le résumé de continuité !
            effective_sys = system_instruction or ""
            if switched_from_first and handoff_context:
                effective_sys = (
                    f"{effective_sys}\n\n=== REPRISE DE CONTEXTE APRÈS BASCULE API / MODÈLE ===\n"
                    f"{handoff_context}\n"
                    "Poursuis exactement là où le modèle/la clé précédente s'est arrêté sans refaire le travail déjà validé."
                ).strip()

            include_thinking = True
            slot_thinking: ThinkingLevel | None = thinking_level
            downgraded_for_empty = False
            timeout_downgrades = 0
            base_slot_cap = (
                min(effective_timeout, 20.0 if deadline_monotonic is not None else 35.0)
                if (slot_pos >= 1 and next_slot is not None)
                else effective_timeout
            )
            slot_tools: list[types.Tool] | None = (
                [t for t in tools if getattr(t, "google_search", None) is None] or None
                if (tools and self._grounding_quota_unavailable)
                else tools
            )
            max_slot_attempts = max(4, self._max_retries + 3)

            for attempt in range(max_slot_attempts):
                rem_attempt = _budget_remaining()
                if rem_attempt is not None and rem_attempt <= 2.5:
                    raise GeminiBudgetExceededError(
                        "Temps imparti du cycle atteint — arrêt des tentatives Gemini."
                    )
                if rem_attempt is not None:
                    # Lorsqu'un modèle de relais rapide existe derrière (ex. gemini-3.8-flash),
                    # un slot lent ne peut JAMAIS engloutir plus de 52 % du temps restant :
                    # ainsi le relais rapide dispose toujours d'assez de temps pour répondre !
                    if next_slot is not None and rem_attempt > 10.0:
                        fair_share = max(5.5, rem_attempt * (0.52 if slot_pos == 0 else 0.45))
                        slot_timeout = min(base_slot_cap, fair_share)
                    else:
                        slot_timeout = min(base_slot_cap, max(4.0, rem_attempt - 1.2))
                else:
                    slot_timeout = base_slot_cap

                gen_config, effective_thinking = self._build_generate_config(
                    model_id=model_id,
                    system_instruction=effective_sys or None,
                    thinking_level=slot_thinking,
                    response_schema=response_schema,
                    tools=slot_tools,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                    include_thinking=include_thinking,
                )

                try:
                    if rem_attempt is not None:
                        await asyncio.wait_for(
                            key_rpm_limiter.acquire(),
                            timeout=max(1.0, rem_attempt - 2.0),
                        )
                    else:
                        await key_rpm_limiter.acquire()

                    rem_call = _budget_remaining()
                    if rem_call is not None and rem_call <= 2.0:
                        raise GeminiBudgetExceededError("Temps imparti du cycle atteint.")
                    call_timeout = (
                        min(slot_timeout, max(3.5, rem_call - 1.0))
                        if rem_call is not None
                        else slot_timeout
                    )

                    async with self._semaphore:
                        response = await asyncio.wait_for(
                            client.aio.models.generate_content(
                                model=model_id,
                                contents=contents,
                                config=gen_config,
                            ),
                            timeout=call_timeout,
                        )

                    if require_non_empty:
                        parsed_obj = getattr(response, "parsed", None)
                        has_valid_parsed = (
                            response_schema is not None and isinstance(parsed_obj, response_schema)
                        )
                        has_tool_calls = bool(getattr(response, "function_calls", None))
                        has_text = True if (has_valid_parsed or has_tool_calls) else bool(_extract_response_text(response))

                        if not (has_valid_parsed or has_text or has_tool_calls):
                            diag = _describe_empty_response(response)
                            last_error = ValueError(
                                f"Réponse vide renvoyée par {current_label} ({diag})"
                            )
                            logger.warning(
                                "Réponse HTTP 200 vide sur %s (%s) — tentative %d/%d",
                                current_label,
                                diag,
                                attempt + 1,
                                max_slot_attempts,
                            )
                            # 1) Premier réflexe sur le même modèle : abaisser thinking_level -> 'low' (évite MAX_TOKENS en pensée)
                            if not downgraded_for_empty and effective_thinking is not None:
                                downgraded_for_empty = True
                                if effective_thinking != "low":
                                    slot_thinking = "low"
                                    logger.info(
                                        "Relance immédiate sur %s avec thinking_level=low suite à réponse vide (%s)",
                                        current_label,
                                        diag,
                                    )
                                    continue
                                include_thinking = False
                                logger.info(
                                    "Relance immédiate sur %s sans thinking_config suite à réponse vide (%s)",
                                    current_label,
                                    diag,
                                )
                                continue

                            # 2) Sinon bascule automatique sur le sous-modèle / la clé suivante
                            if next_slot is not None and next_label:
                                switched_from_first = True
                                logger.warning(
                                    "Réponse vide persistante sur %s -> bascule vers %s",
                                    current_label,
                                    next_label,
                                )
                                if on_model_switch:
                                    on_model_switch(
                                        current_label,
                                        next_label,
                                        "empty_response_fallback",
                                        None,
                                        None,
                                    )
                                break
                            raise GeminiExhaustedError(
                                f"Réponse vide sur toute la chaîne Gemini ({diag})."
                            ) from last_error

                    return response, current_label, effective_thinking
                except asyncio.CancelledError:
                    raise
                except asyncio.TimeoutError as exc:
                    last_error = exc
                    rem_after_timeout = _budget_remaining()
                    lower_thinking = _step_down_thinking_level(
                        model_id,
                        effective_thinking,  # type: ignore[arg-type]
                        aggressive=(deadline_monotonic is not None),
                    )
                    # Un simple timeout N'EST PAS une limite de quota :
                    # 1) On descend d'abord le niveau de réflexion sur la MÊME clé et le MÊME modèle !
                    can_step_down = (
                        lower_thinking is not None
                        and timeout_downgrades < 2
                        and attempt + 1 < max_slot_attempts
                        and (rem_after_timeout is None or rem_after_timeout >= 12.0)
                    )
                    if can_step_down:
                        timeout_downgrades += 1
                        slot_thinking = lower_thinking
                        logger.warning(
                            "Timeout (%.1fs) sur %s (thinking=%s) -> abaissement de la réflexion vers '%s' "
                            "sur la même clé (quota conservé)",
                            slot_timeout,
                            current_label,
                            effective_thinking,
                            lower_thinking,
                        )
                        continue

                    # 2) Si déjà au niveau minimal ou budget temps trop court : relais ponctuel pour CET appel uniquement,
                    #    SANS griller le circuit-breaker quota du modèle sur cette clé !
                    logger.warning(
                        "Timeout (%.1fs) sur %s (thinking=%s) -> relais ponctuel sans marquer le quota épuisé",
                        slot_timeout,
                        current_label,
                        effective_thinking,
                    )
                    if next_slot is not None and next_label:
                        switched_from_first = True
                        if on_model_switch:
                            on_model_switch(current_label, next_label, "timeout_temporary_fallback", 504, None)
                        break
                    raise GeminiExhaustedError(f"Timeout sur toute la chaîne Gemini ({effective_timeout:.0f}s).") from exc
                except Exception as exc:
                    last_error = exc
                    status = _extract_http_status(exc)
                    msg_lower = str(exc).lower()

                    if status == 400 and include_thinking and "thinking" in msg_lower:
                        logger.info("Slot %s rejette thinking_level — retry sans thinking_config", current_label)
                        include_thinking = False
                        continue

                    # Google Search Grounding a un quota 0 sur de nombreux comptes Free Tier (renvoie HTTP 429 ou 400 sur TOUS les modèles) :
                    # on retire immédiatement GoogleSearch() sans pénaliser le modèle actif et on poursuit avec nos outils OSINT gratuits !
                    has_google_search_tool = bool(
                        slot_tools and any(getattr(t, "google_search", None) is not None for t in slot_tools)
                    )
                    if has_google_search_tool and (status in (400, 429) or "resource_exhausted" in msg_lower):
                        self._grounding_quota_unavailable = True
                        slot_tools = [t for t in (slot_tools or []) if getattr(t, "google_search", None) is None] or None
                        logger.warning(
                            "Google Search Grounding indisponible sur %s (HTTP %s — non inclus dans le quota Free Tier) "
                            "-> désactivation automatique de GoogleSearch et relance immédiate avec DuckDuckGo/OSM",
                            current_label,
                            status or 429,
                        )
                        continue

                    is_rate_limit = status == 429 or "resource_exhausted" in msg_lower
                    is_transient = (
                        status in (500, 502, 503, 504)
                        or "unavailable" in msg_lower
                        or "deadline_exceeded" in msg_lower
                    )

                    if is_rate_limit:
                        daily = _is_daily_quota_error(exc)
                        retry_after = _extract_retry_after(exc)
                        cooldown = 900.0 if daily else 55.0
                        if key_entry is not None:
                            key_entry.exhausted_models.add(model_id)

                        # Descente horizontale sur quota 429 :
                        # 1) S'il reste une autre clé sur le MÊME modèle (ex. Hydrogen Clé #1 -> Hydrogen Clé #2),
                        #    bascule immédiatement dessus en gardant le modèle le plus fort + le contexte !
                        # 2) Seulement quand toutes les clés sont à court de quota sur ce modèle, descend au palier inférieur.
                        if next_slot is not None and next_label:
                            same_model_next_key = next_slot[0] == model_id and next_slot[1] != key_idx
                            if same_model_next_key:
                                reason = "429_key_rotated"
                            elif daily:
                                reason = "429_daily_quota_exhausted"
                            else:
                                reason = "429_model_tier_downgrade"
                            self._circuit_breaker.trip(cb_key, cooldown_seconds=cooldown, reason=reason)
                            switched_from_first = True
                            if same_model_next_key:
                                logger.warning(
                                    "Quota 429 sur %s -> rotation horizontale vers %s (même modèle, contexte conservé)",
                                    current_label,
                                    next_label,
                                )
                            else:
                                logger.warning(
                                    "Plus aucune clé disponible sur %s -> descente au palier inférieur %s (contexte conservé)",
                                    model_id,
                                    next_label,
                                )
                            if on_model_switch:
                                on_model_switch(current_label, next_label, reason, 429, retry_after)
                            break

                        # Dernier slot de toute la chaîne (toutes clés & tous modèles épuisés) : attend si budget suffisant !
                        if not daily and attempt < self._max_retries:
                            min_window_wait = 16.0 * (attempt + 1) if self._injected_clients is None else self._base_backoff
                            backoff = (
                                max(retry_after, min_window_wait)
                                if retry_after is not None
                                else min(38.0, min_window_wait + random.uniform(0.3, 1.2))
                            )
                            rem_sleep = _budget_remaining()
                            if rem_sleep is not None:
                                if rem_sleep <= 10.0 or backoff >= rem_sleep - 6.0:
                                    raise GeminiBudgetExceededError(
                                        "Quota 429 atteint avec temps imparti insuffisant pour patienter — "
                                        "conclusion immédiate dans le délai fixé."
                                    ) from exc
                                backoff = min(backoff, max(1.0, rem_sleep - 8.0))
                            logger.warning(
                                "HTTP 429 sur le dernier modèle de secours %s (tentative %d/%d) — attente fenêtre quota %.1fs",
                                current_label,
                                attempt + 1,
                                self._max_retries,
                                backoff,
                            )
                            await asyncio.sleep(backoff)
                            continue

                        self._circuit_breaker.trip(cb_key, cooldown_seconds=cooldown, reason="429_retries_exceeded")
                        raise GeminiExhaustedError(
                            "Quota Gemini Free Tier atteint sur toutes les clés et tous les modèles configurés. "
                            "Patientez ~60 secondes puis cliquez sur « Relancer le Cycle », ou ajoutez une clé issue d'un autre projet Google AI Studio."
                        ) from exc

                    if is_transient:
                        is_server_timeout = status == 504 or "deadline_exceeded" in msg_lower
                        if is_server_timeout:
                            rem_after_to = _budget_remaining()
                            lower_t = _step_down_thinking_level(
                                model_id,
                                effective_thinking,  # type: ignore[arg-type]
                                aggressive=(deadline_monotonic is not None),
                            )
                            if (
                                lower_t is not None
                                and timeout_downgrades < 2
                                and attempt + 1 < max_slot_attempts
                                and (rem_after_to is None or rem_after_to >= 12.0)
                            ):
                                timeout_downgrades += 1
                                slot_thinking = lower_t
                                logger.warning(
                                    "Timeout serveur %s sur %s (thinking=%s) -> abaissement vers '%s' sur la même clé",
                                    status or 504,
                                    current_label,
                                    effective_thinking,
                                    lower_t,
                                )
                                continue

                        # En production avec plusieurs relais disponibles, bascule sans bloquer sur 503/504
                        # (et sans griller le quota en cas de simple 504 deadline_exceeded !)
                        if self._injected_clients is None and next_slot is not None and next_label:
                            reason = "timeout_temporary_fallback" if is_server_timeout else f"http_{status or 503}_unavailable"
                            if not is_server_timeout:
                                self._circuit_breaker.trip(cb_key, cooldown_seconds=35.0, reason=reason)
                            switched_from_first = True
                            logger.warning(
                                "Indisponibilité %s sur %s -> bascule vers %s",
                                status or 503,
                                current_label,
                                next_label,
                            )
                            if on_model_switch:
                                on_model_switch(current_label, next_label, reason, status, None)
                            break

                        if attempt < self._max_retries:
                            backoff = min(14.0, self._base_backoff * (2**attempt) + random.uniform(0.1, 0.4))
                            rem_sleep = _budget_remaining()
                            if rem_sleep is not None:
                                if rem_sleep <= 8.0:
                                    raise GeminiBudgetExceededError(
                                        "Service indisponible et budget temps écoulé."
                                    ) from exc
                                backoff = min(backoff, max(0.5, rem_sleep - 6.0))
                            logger.warning("Erreur transitoire %s sur %s — backoff %.2fs", status, current_label, backoff)
                            await asyncio.sleep(backoff)
                            continue
                        reason = "timeout_temporary_fallback" if is_server_timeout else f"http_{status or 503}_unavailable"
                        if not is_server_timeout:
                            self._circuit_breaker.trip(cb_key, cooldown_seconds=90.0, reason=reason)
                        if next_slot is not None and next_label:
                            switched_from_first = True
                            if on_model_switch:
                                on_model_switch(current_label, next_label, reason, status, None)
                            break
                        raise GeminiExhaustedError(f"Service Gemini indisponible : {exc}") from exc

                    if status in (401, 403, 404) and next_slot is not None and next_label:
                        reason = f"http_{status}_key_or_model_error"
                        if key_entry is not None:
                            if status in (401, 403):
                                key_entry.invalid_key = True
                            else:
                                key_entry.exhausted_models.add(model_id)
                        self._circuit_breaker.trip(cb_key, cooldown_seconds=600.0, reason=reason)
                        switched_from_first = True
                        if on_model_switch:
                            on_model_switch(current_label, next_label, reason, status, None)
                        break

                    if isinstance(exc, genai_errors.APIError):
                        raise
                    raise

        raise GeminiExhaustedError(f"Aucun couple (modèle, clé API) disponible dans {chain} : {last_error}")

    async def generate_structured(
        self,
        *,
        contents: Any,
        response_schema: type[TModel],
        config: ResolvedModelConfig,
        role: str = "reasoning",
        system_instruction: str | None = None,
        thinking_level: ThinkingLevel | None = None,
        max_output_tokens: int | None = None,
        api_keys: list[str] | None = None,
        timeout_override_s: float | None = None,
        deadline_monotonic: float | None = None,
        handoff_context: str | None = None,
        on_model_switch: ModelSwitchCallback | None = None,
    ) -> tuple[TModel, str]:
        """Génère une réponse JSON structurée validée par Pydantic v2 (avec réparation + fallback multi-modèles)."""
        response, model_used, _ = await self._invoke_raw(
            contents=contents,
            config=config,
            role=role,
            system_instruction=system_instruction,
            thinking_level=thinking_level,
            response_schema=response_schema,
            max_output_tokens=max_output_tokens,
            api_keys=api_keys,
            timeout_override_s=timeout_override_s,
            deadline_monotonic=deadline_monotonic,
            handoff_context=handoff_context,
            require_non_empty=True,
            on_model_switch=on_model_switch,
        )

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed, model_used

        raw_text = _extract_response_text(response)
        if not raw_text:
            raise ValueError(f"Réponse vide renvoyée par {model_used} pour {response_schema.__name__}")

        cleaned = _strip_json_fences(raw_text)
        try:
            return response_schema.model_validate_json(cleaned), model_used
        except Exception as parse_err:
            if deadline_monotonic is not None and (deadline_monotonic - time.monotonic()) <= 7.0:
                raise GeminiBudgetExceededError(
                    f"Budget temps insuffisant pour réparer le JSON {response_schema.__name__}"
                ) from parse_err
            logger.warning("Réparation JSON requise pour %s (%s)", response_schema.__name__, parse_err)
            repair_prompt = (
                "Corrige et reformate strictement le JSON suivant afin qu'il respecte le schéma attendu. "
                "Ne modifie aucune valeur factuelle et retourne uniquement du JSON valide.\n\n"
                f"{raw_text}"
            )
            try:
                repaired_resp, _, _ = await self._invoke_raw(
                    contents=repair_prompt,
                    config=config,
                    role="fast",
                    thinking_level="low",
                    response_schema=response_schema,
                    max_output_tokens=max_output_tokens,
                    api_keys=api_keys,
                    timeout_override_s=timeout_override_s,
                    deadline_monotonic=deadline_monotonic,
                    require_non_empty=True,
                    on_model_switch=on_model_switch,
                )
                repaired_parsed = getattr(repaired_resp, "parsed", None)
                if isinstance(repaired_parsed, response_schema):
                    return repaired_parsed, model_used
                repaired_clean = _strip_json_fences(_extract_response_text(repaired_resp))
                return response_schema.model_validate_json(repaired_clean), model_used
            except Exception as repair_err:
                if deadline_monotonic is not None and (deadline_monotonic - time.monotonic()) <= 8.0:
                    raise GeminiBudgetExceededError(
                        f"Budget temps atteint pendant la réparation JSON {response_schema.__name__}"
                    ) from repair_err
                # Ultime filet de sécurité : regénère directement sur le modèle fallback avec thinking_level="low"
                logger.warning(
                    "Échec réparation JSON (%s) -> regénération directe sur modèle fallback %s",
                    repair_err,
                    config.fallback_model,
                )
                fallback_cfg = config.model_copy(update={"reasoning_model": config.fallback_model})
                fb_resp, fb_model, _ = await self._invoke_raw(
                    contents=contents,
                    config=fallback_cfg,
                    role="reasoning",
                    system_instruction=system_instruction,
                    thinking_level="low",
                    response_schema=response_schema,
                    max_output_tokens=max_output_tokens,
                    api_keys=api_keys,
                    timeout_override_s=timeout_override_s,
                    deadline_monotonic=deadline_monotonic,
                    handoff_context=handoff_context,
                    require_non_empty=True,
                    on_model_switch=on_model_switch,
                )
                fb_parsed = getattr(fb_resp, "parsed", None)
                if isinstance(fb_parsed, response_schema):
                    return fb_parsed, fb_model
                fb_clean = _strip_json_fences(_extract_response_text(fb_resp))
                return response_schema.model_validate_json(fb_clean), fb_model

    async def generate_with_tools(
        self,
        *,
        initial_contents: list[Any],
        config: ResolvedModelConfig,
        system_instruction: str,
        function_declarations: list[types.FunctionDeclaration],
        tool_executor: ToolExecutor,
        thinking_level: ThinkingLevel | None = None,
        max_tool_rounds: int = 4,
        max_output_tokens: int | None = None,
        api_keys: list[str] | None = None,
        timeout_override_s: float | None = None,
        deadline_monotonic: float | None = None,
        handoff_context: str | None = None,
        on_model_switch: ModelSwitchCallback | None = None,
    ) -> GeminiCallResult:
        """Boucle asynchrone de Tool Calling bornée strictement par `deadline_monotonic`."""
        conversation: list[Any] = list(initial_contents)
        model_used = config.reasoning_model
        thinking_used: str | None = None
        grounding_urls: list[str] = []

        for _round in range(max_tool_rounds + 1):
            rem = (deadline_monotonic - time.monotonic()) if deadline_monotonic is not None else None
            if rem is not None and rem <= 3.0:
                break

            force_conclude = rem is not None and rem <= 16.0
            allow_grounding = config.enable_search_grounding and not self._grounding_quota_unavailable
            if _round < max_tool_rounds and not force_conclude:
                active_tools: list[types.Tool] | None = []
                if function_declarations:
                    active_tools.append(types.Tool(function_declarations=function_declarations))
                if allow_grounding:
                    active_tools.append(types.Tool(google_search=types.GoogleSearch()))
                active_tools = active_tools or None
            else:
                active_tools = [types.Tool(google_search=types.GoogleSearch())] if (allow_grounding and not force_conclude) else None
                if force_conclude and _round > 0:
                    conversation.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text=(
                                        "TEMPS IMPARTI PRESQUE ÉCOULÉ : n'appelle plus aucun outil. "
                                        "Conclus immédiatement avec l'objet JSON strict final (`funnel_zones`, `candidates`)."
                                    )
                                )
                            ],
                        )
                    )

            round_thinking: ThinkingLevel | None = "low" if force_conclude else thinking_level
            response, model_used, thinking_used = await self._invoke_raw(
                contents=conversation,
                config=config,
                role="reasoning",
                system_instruction=system_instruction,
                thinking_level=round_thinking,
                tools=active_tools,
                max_output_tokens=max_output_tokens,
                api_keys=api_keys,
                timeout_override_s=timeout_override_s,
                deadline_monotonic=deadline_monotonic,
                handoff_context=handoff_context,
                on_model_switch=on_model_switch,
            )

            candidates = getattr(response, "candidates", None) or []
            if candidates:
                gm = getattr(candidates[0], "grounding_metadata", None)
                chunks = getattr(gm, "grounding_chunks", None) or []
                for chunk in chunks:
                    web = getattr(chunk, "web", None)
                    uri = getattr(web, "uri", None)
                    if uri and uri not in grounding_urls:
                        grounding_urls.append(uri)

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                return GeminiCallResult(
                    text=_extract_response_text(response),
                    model_used=model_used,
                    thinking_level_used=thinking_used,
                    grounding_urls=grounding_urls,
                )

            if candidates and getattr(candidates[0], "content", None) is not None:
                conversation.append(candidates[0].content)

            response_parts: list[types.Part] = []
            for call in function_calls:
                rem_tool = (deadline_monotonic - time.monotonic()) if deadline_monotonic is not None else None
                if rem_tool is not None and rem_tool <= 10.0:
                    response_parts.append(
                        types.Part.from_function_response(
                            name=getattr(call, "name", ""),
                            response={"result": {"skipped": "budget_temps_atteint_conclure_maintenant"}},
                        )
                    )
                    continue
                tool_name = getattr(call, "name", "")
                raw_args = getattr(call, "args", None) or {}
                tool_args = dict(raw_args) if isinstance(raw_args, dict) else {}
                tool_timeout = min(14.0, max(3.0, rem_tool - 8.0)) if rem_tool is not None else 20.0
                try:
                    result = await asyncio.wait_for(tool_executor(tool_name, tool_args), timeout=tool_timeout)
                except asyncio.CancelledError:
                    raise
                except asyncio.TimeoutError:
                    result = {"error": f"Outil {tool_name} interrompu après {tool_timeout:.0f}s pour respecter le temps imparti."}
                except Exception as tool_exc:
                    result = {"error": str(tool_exc)}

                response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"result": json.loads(json.dumps(result, default=str))},
                    )
                )

            conversation.append(types.Content(role="user", parts=response_parts))

        return GeminiCallResult(
            text="",
            model_used=model_used,
            thinking_level_used=thinking_used,
            grounding_urls=grounding_urls,
        )
