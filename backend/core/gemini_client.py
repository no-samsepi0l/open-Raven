"""Hybrid async Gemini + OpenRouter Vision gateway: multi-key pool, rate limiting, 429 backoff, timeouts, and fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, TypeVar

import httpx
try:
    import httpx2 as _httpx2  # native HTTP backend of google-genai >= 3.x
except ImportError:  # pragma: no cover
    _httpx2 = None
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

_TIMEOUT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    (asyncio.TimeoutError, httpx.TimeoutException, _httpx2.TimeoutException)
    if _httpx2 is not None
    else (asyncio.TimeoutError, httpx.TimeoutException)
)
_TRANSPORT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    (httpx.TransportError, _httpx2.TransportError)
    if _httpx2 is not None
    else (httpx.TransportError,)
)

from backend.core.config import Settings, get_settings, parse_api_key_list
from backend.core.model_registry import clamp_thinking_level, get_model_spec
from backend.core.openrouter_client import (
    DEFAULT_OPENROUTER_FREE_FALLBACKS,
    OpenRouterAPIError,
    call_openrouter_chat,
    convert_gemini_contents_to_messages,
    convert_gemini_tools_to_openai,
    is_openrouter_model,
)
from backend.core.rate_limiter import ModelCircuitBreaker, SlidingWindowRateLimiter
from backend.schemas.models import ResolvedModelConfig, ThinkingLevel

logger = logging.getLogger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)

ModelSwitchCallback = Callable[[str, str, str, int | None, float | None], None]
ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]

DEFAULT_CALL_TIMEOUT_SECONDS = 90.0


class GeminiConfigError(RuntimeError):
    """Raised when GEMINI_API_KEY / GEMINI_API_KEYS is missing or invalid."""


class GeminiExhaustedError(RuntimeError):
    """Raised when all (model, API key) pairs in the fallback chain are unavailable."""


class GeminiBudgetExceededError(GeminiExhaustedError):
    """Raised when the user-selected time budget is reached so the cycle concludes on time."""


@dataclass
class GeminiCallResult:
    text: str
    model_used: str
    thinking_level_used: str | None = None
    grounding_urls: list[str] | None = None


@dataclass
class KeyProbeEntry:
    """Probe result for a single API key (1..N indexed, never storing the secret)."""

    key_index: int
    best_model: str | None
    best_model_tier: int
    latency_ms: float
    exhausted_models: set[str] = field(default_factory=set)
    timed_out_models: set[str] = field(default_factory=set)
    invalid_key: bool = False


@dataclass
class KeyRoutingPlan:
    """Targeted routing plan generated at the start of each new photo (reused on subsequent cycles)."""

    pool_signature: tuple[tuple[int, int], ...]
    model_chain: list[str]
    entries: list[KeyProbeEntry]
    overloaded_models: set[str] = field(default_factory=set)
    probed_at_monotonic: float = field(default_factory=time.monotonic)

    def describe_french(self) -> str:
        """Return a human-readable summary of the multi-key routing plan."""
        parts: list[str] = []
        for entry in self.entries:
            if entry.invalid_key:
                parts.append(f"Key #{entry.key_index} (invalid)")
            elif entry.best_model:
                parts.append(f"Key #{entry.key_index} → {entry.best_model} ({int(round(entry.latency_ms))}ms)")
            else:
                parts.append(f"Key #{entry.key_index} (quota exhausted)")
        summary = " · ".join(parts)
        if self.overloaded_models:
            summary += f" | 503 sidelined: {', '.join(sorted(self.overloaded_models))}"
        return summary


_THINKING_STEP_ORDER: tuple[ThinkingLevel, ...] = ("minimal", "low", "medium", "high", "xhigh")


def _step_down_thinking_level(
    model_id: str,
    current: ThinkingLevel | None,
    *,
    aggressive: bool = False,
) -> ThinkingLevel | None:
    """Step down thinking level by one notch (or directly to 'low' under a tight time budget)."""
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


def _is_project_zero_quota_error(exc: Exception) -> bool:
    """Detect a project/region permanent zero-quota block (`limit: 0` or `quota_limit_value: '0'`)."""
    text = str(exc).lower()
    if "limit: 0" in text:
        return True
    return bool(re.search(r"quota_limit_value['\"\s:=]+0\b", text))


def _is_daily_quota_error(exc: Exception) -> bool:
    """
    Detect ONLY a true daily quota limit (RPD) or a permanent zero quota (`limit: 0` /
    `quota_limit_value: '0'`).
    Must NEVER match `"quota exceeded for metric"`, which appears on ALL Google per-minute
    RPM/TPM errors (otherwise a simple 5 RPM cap would ban the key for 15 minutes!).
    """
    if _is_project_zero_quota_error(exc):
        return True
    text = str(exc).lower()
    markers = (
        "perday",
        "per_day",
        "daily",
        "requestsperday",
        "requests_per_day",
    )
    return any(m in text for m in markers)


def _extract_retry_after(exc: Exception) -> float | None:
    direct = getattr(exc, "retry_after", None)
    if isinstance(direct, (int, float)) and direct > 0:
        return min(62.0, float(direct))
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
    """Defensively extract usable response text (excluding internal `thought=True` blocks)."""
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


def _is_max_tokens_finish_reason(response: Any) -> bool:
    """Return True when the model's first candidate finished due to MAX_TOKENS / output length truncation."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return False
    fr = getattr(candidates[0], "finish_reason", None)
    if fr is None:
        return False
    fr_name = str(getattr(fr, "name", None) or getattr(fr, "value", None) or fr).strip().upper()
    return "MAX_TOKENS" in fr_name or fr_name in ("LENGTH", "MAX_OUTPUT_TOKENS")


def _describe_empty_response(response: Any) -> str:
    """Build a readable diagnostic string when an HTTP 200 Gemini call returns no text."""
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


def _sanitize_contents_for_gemini(contents: Any) -> Any:
    """
    Protect Gemini against HTTP 400 `Function call is missing a thought_signature in functionCall parts`
    when a tool loop started on OpenRouter (which does not emit Google `thought_signature` tokens)
    and then falls back to the horizontal Gemini chain mid-conversation.
    """
    if not isinstance(contents, list):
        return contents

    has_unsigned_fc = False
    for item in contents:
        parts = getattr(item, "parts", None)
        if not parts:
            continue
        for p in parts:
            if getattr(p, "function_call", None) is not None and not getattr(p, "thought_signature", None):
                has_unsigned_fc = True
                break
        if has_unsigned_fc:
            break

    if not has_unsigned_fc:
        return contents

    cleaned: list[Any] = []
    tool_trace_lines: list[str] = []

    for item in contents:
        parts = getattr(item, "parts", None)
        role = getattr(item, "role", None)
        if parts is None or not isinstance(role, str):
            cleaned.append(item)
            continue

        kept_parts: list[Any] = []
        for p in parts:
            fc = getattr(p, "function_call", None)
            if fc is not None and getattr(fc, "name", None):
                args_str = json.dumps(getattr(fc, "args", None) or {}, ensure_ascii=False, default=str)
                tool_trace_lines.append(f"- Already executed tool call: `{fc.name}({args_str[:500]})`")
                continue
            fr = getattr(p, "function_response", None)
            if fr is not None and getattr(fr, "name", None):
                resp_str = json.dumps(getattr(fr, "response", None) or {}, ensure_ascii=False, default=str)
                tool_trace_lines.append(f"- Tool result `{fr.name}`: {resp_str[:1800]}")
                continue
            kept_parts.append(p)

        if kept_parts:
            cleaned.append(types.Content(role=role, parts=kept_parts))

    if tool_trace_lines:
        summary_text = (
            "=== MULTI-PROVIDER CONTINUITY: ALREADY EXECUTED TOOLS ===\n"
            + "\n".join(tool_trace_lines)
            + "\nContinue directly from these already obtained results without repeating those calls."
        )
        cleaned.append(types.Content(role="user", parts=[types.Part.from_text(text=summary_text)]))

    return cleaned


async def _consume_gemini_stream(stream_iter: Any) -> Any:
    """
    Consume a `generate_content_stream` async iterator and reconstruct a complete response strictly
    equivalent to `generate_content` (preserving every `Part`, `function_call`, `thought_signature`,
    `grounding_metadata`, `finish_reason`, and `usage_metadata`). Streaming keeps the HTTP connection
    alive during internal reasoning on `gemini-4-hydrogen`, preventing silent proxy drops around ~55-60s.
    """
    text_chunks: list[str] = []
    merged_parts: list[Any] = []
    pending_text_buf: list[str] = []
    fn_calls: list[Any] = []
    grounding_chunks: list[Any] = []
    seen_grounding_uris: set[str] = set()
    last_finish_reason: Any = None
    last_prompt_feedback: Any = None
    last_usage_metadata: Any = None

    def _flush_text_part() -> None:
        if pending_text_buf:
            merged_parts.append(types.Part.from_text(text="".join(pending_text_buf)))
            pending_text_buf.clear()

    async for chunk in stream_iter:
        pf = getattr(chunk, "prompt_feedback", None)
        if pf is not None:
            last_prompt_feedback = pf
        um = getattr(chunk, "usage_metadata", None)
        if um is not None:
            last_usage_metadata = um

        cands = getattr(chunk, "candidates", None) or []
        chunk_had_part_fc = False
        if cands:
            cand0 = cands[0]
            fr = getattr(cand0, "finish_reason", None)
            if fr is not None:
                last_finish_reason = fr
            gm = getattr(cand0, "grounding_metadata", None)
            for gc in (getattr(gm, "grounding_chunks", None) or []):
                web = getattr(gc, "web", None)
                uri = getattr(web, "uri", None)
                if uri and uri not in seen_grounding_uris:
                    seen_grounding_uris.add(uri)
                    grounding_chunks.append(gc)

            content = getattr(cand0, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                is_thought = bool(getattr(part, "thought", False))
                fc = getattr(part, "function_call", None)
                has_sig = bool(getattr(part, "thought_signature", None))
                txt = getattr(part, "text", None)

                if fc is not None:
                    _flush_text_part()
                    merged_parts.append(part)
                    fn_calls.append(fc)
                    chunk_had_part_fc = True
                elif is_thought:
                    if has_sig:
                        _flush_text_part()
                        merged_parts.append(part)
                elif isinstance(txt, str) and txt:
                    text_chunks.append(txt)
                    if has_sig:
                        _flush_text_part()
                        merged_parts.append(part)
                    else:
                        pending_text_buf.append(txt)
                elif has_sig:
                    _flush_text_part()
                    merged_parts.append(part)

        if not chunk_had_part_fc:
            direct_fcs = getattr(chunk, "function_calls", None) or []
            if direct_fcs and not cands:
                for fc in direct_fcs:
                    _flush_text_part()
                    merged_parts.append(types.Part(function_call=fc))
                    fn_calls.append(fc)
            elif not cands:
                try:
                    direct_txt = getattr(chunk, "text", None)
                except Exception:
                    direct_txt = None
                if isinstance(direct_txt, str) and direct_txt:
                    text_chunks.append(direct_txt)
                    pending_text_buf.append(direct_txt)

    _flush_text_part()
    full_text = "".join(text_chunks).strip()
    merged_content = types.Content(role="model", parts=merged_parts) if merged_parts else None
    merged_gm = SimpleNamespace(grounding_chunks=grounding_chunks) if grounding_chunks else None
    candidates = (
        [
            SimpleNamespace(
                content=merged_content,
                finish_reason=last_finish_reason,
                grounding_metadata=merged_gm,
            )
        ]
        if (merged_content is not None or last_finish_reason is not None or merged_gm is not None)
        else []
    )
    return SimpleNamespace(
        text=full_text,
        parsed=None,
        function_calls=fn_calls or None,
        candidates=candidates,
        prompt_feedback=last_prompt_feedback,
        usage_metadata=last_usage_metadata,
    )


def _is_paid_only_gemini_model(model_id: str) -> bool:
    """Return True for Gemini models restricted to the paid tier (e.g. gemini-4-neon, carbon, argon)."""
    spec = get_model_spec(model_id)
    return spec.provider == "gemini" and spec.tier == "paid"


class GeminiGateway:
    """Unified gateway to Gemini (Free Tier + Paid Tier 1) & OpenRouter: horizontal failover, streaming, strict timeouts."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        clients_pool: list[Any] | None = None,
        paid_client: Any | None = None,
        openrouter_http_client: httpx.AsyncClient | None = None,
        max_retries_per_model: int = 2,
        base_backoff_seconds: float = 2.0,
        call_timeout_seconds: float = DEFAULT_CALL_TIMEOUT_SECONDS,
        enable_key_probing: bool | None = None,
        hedge_delay_seconds: float = 7.5,
    ) -> None:
        self._settings = settings or get_settings()
        self._injected_clients: list[Any] | None = (
            list(clients_pool) if clients_pool is not None else ([client] if client is not None else None)
        )
        self._injected_paid_client: Any | None = paid_client
        self._openrouter_http_client: httpx.AsyncClient | None = openrouter_http_client
        self._clients_by_key: dict[str, Any] = {}
        self._semaphore = asyncio.Semaphore(self._settings.max_concurrent_gemini)
        self._min_spacing = 0.0 if self._injected_clients is not None else 2.2
        self._global_spacing_limiter = SlidingWindowRateLimiter(
            rpm=60,
            min_interval_seconds=0.0 if self._injected_clients is not None else 0.75,
        )
        self._paid_rpm_limiter = SlidingWindowRateLimiter(
            rpm=60,
            min_interval_seconds=0.0 if (self._injected_clients is not None or self._injected_paid_client is not None) else 0.25,
        )
        self._rpm_limiter = SlidingWindowRateLimiter(
            rpm=self._settings.rate_limit_rpm,
            min_interval_seconds=self._min_spacing,
        )
        self._rpm_limiters_by_key: dict[int, SlidingWindowRateLimiter] = {}
        self._openrouter_rpm_limiters_by_key: dict[int, SlidingWindowRateLimiter] = {}
        self._circuit_breaker = ModelCircuitBreaker()
        self._model_overload_strikes: dict[str, int] = {}
        self._model_timeout_strikes: dict[str, int] = {}
        self._routing_plans: dict[tuple[tuple[int, int], ...], KeyRoutingPlan] = {}
        # Round-robin cursor keyed by (provider, model_id) so large multi-key pools (e.g. 16 keys)
        # spread load evenly across Keys #1..#N instead of repeatedly hammering Keys #1..#6.
        self._rr_cursor_by_model: dict[tuple[str, str], int] = {}
        # Last monotonic timestamp when a Gemini key hit 429 on ANY model (used to softly deprioritize
        # recently rate-limited keys behind untouched keys when failing over across model tiers).
        self._key_last_429_monotonic: dict[int, float] = {}
        # Consecutive 429 count per (model, key) slot without an intervening success.
        self._consecutive_429_by_slot: dict[str, int] = {}
        # Disabled by default in production: burst probing consumed precious RPD on
        # Hydrogen and sidelined thinking models whenever a cold start exceeded 5-7s.
        self._enable_key_probing = bool(enable_key_probing)
        self._grounding_quota_unavailable = False
        self._max_retries = max_retries_per_model
        self._base_backoff = base_backoff_seconds
        self._call_timeout = call_timeout_seconds
        self._hedge_delay = max(0.02, float(hedge_delay_seconds))

    @property
    def circuit_breaker(self) -> ModelCircuitBreaker:
        return self._circuit_breaker

    @staticmethod
    def _model_overload_cb_key(model_id: str) -> str:
        return f"model_overload:{model_id}"

    def _is_model_overloaded(self, model_id: str) -> bool:
        return self._circuit_breaker.is_open(self._model_overload_cb_key(model_id))

    def _trip_model_overload(
        self,
        model_id: str,
        *,
        reason: str,
        base_cooldown_s: float = 60.0,
    ) -> float:
        """
        Apply a moderate cooldown (60s -> max 120s, never 4-7 min) when a model
        repeatedly returns 503 across multiple distinct projects/keys (or 600s on HTTP 404).
        """
        strikes = self._model_overload_strikes.get(model_id, 0) + 1
        self._model_overload_strikes[model_id] = strikes
        cap = max(base_cooldown_s, 120.0)
        cooldown = base_cooldown_s if strikes == 1 else min(cap, base_cooldown_s * 1.5)
        self._circuit_breaker.trip(self._model_overload_cb_key(model_id), cooldown_seconds=cooldown, reason=reason)
        logger.warning(
            "Model cooldown %s (%s, incident #%d) -> pause %.0fs",
            model_id,
            reason,
            strikes,
            cooldown,
        )
        return cooldown

    def _clear_model_overload(self, model_id: str) -> None:
        self._model_overload_strikes.pop(model_id, None)
        self._model_timeout_strikes.pop(model_id, None)

    def _advance_rr_cursor(self, provider: str, model_id: str, key_index: int, pool_size: int) -> None:
        """Advance the round-robin start offset for (provider, model_id) past `key_index` (1-based)."""
        if pool_size <= 1 or key_index <= 0:
            return
        self._rr_cursor_by_model[(provider, model_id)] = key_index % pool_size

    def _rotate_pool_by_cursor(self, items: list[Any], provider: str, model_id: str) -> list[Any]:
        """Rotate `items` so the key at `_rr_cursor_by_model[(provider, model_id)]` comes first."""
        n = len(items)
        if n <= 1:
            return list(items)
        start = self._rr_cursor_by_model.get((provider, model_id), 0) % n
        if start == 0:
            return list(items)
        return list(items[start:]) + list(items[:start])

    def _is_key_recently_rate_limited(self, key_index: int, window_s: float = 90.0) -> bool:
        ts = self._key_last_429_monotonic.get(key_index)
        if ts is None:
            return False
        if (time.monotonic() - ts) >= window_s:
            self._key_last_429_monotonic.pop(key_index, None)
            return False
        return True

    @staticmethod
    def _max_503_keys_for_pool(pool_size: int) -> int:
        """Scale distinct-key 503 threshold with pool size while preventing multi-minute stalls."""
        if pool_size >= 12:
            return 4
        if pool_size >= 6:
            return 3
        return 2

    def _get_key_rpm_limiter(self, key_index: int) -> SlidingWindowRateLimiter:
        limiter = self._rpm_limiters_by_key.get(key_index)
        if limiter is None:
            limiter = SlidingWindowRateLimiter(
                rpm=self._settings.rate_limit_rpm,
                min_interval_seconds=self._min_spacing,
            )
            self._rpm_limiters_by_key[key_index] = limiter
        return limiter

    def _get_openrouter_rpm_limiter(self, key_index: int) -> SlidingWindowRateLimiter:
        limiter = self._openrouter_rpm_limiters_by_key.get(key_index)
        if limiter is None:
            min_gap = 0.0 if (self._injected_clients is not None or self._openrouter_http_client is not None) else 1.2
            limiter = SlidingWindowRateLimiter(rpm=18, min_interval_seconds=min_gap)
            self._openrouter_rpm_limiters_by_key[key_index] = limiter
        return limiter

    def _resolve_openrouter_key_pool(self, override_openrouter_keys: list[str] | None = None) -> list[tuple[int, str]]:
        """Return [(key_index_1based, api_key), ...] for OpenRouter without ever logging secrets."""
        merged = parse_api_key_list(
            list(override_openrouter_keys or []) + self._settings.all_openrouter_api_keys,
            placeholder="your_openrouter_api_key_here",
        )
        return [(idx, key) for idx, key in enumerate(merged, start=1)]

    @staticmethod
    def _pool_signature(pool: list[tuple[int, Any]]) -> tuple[tuple[int, int], ...]:
        """Opaque in-memory fingerprint of the client pool (no secret stored)."""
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
        openrouter_api_keys: list[str] | None = None,
        deadline_monotonic: float | None = None,
        probe_timeout_s: float = 7.0,
    ) -> KeyRoutingPlan | None:
        """
        Tiered parallel probing at the start of each new photo analysis (Gemini keys only —
        NEVER consumes OpenRouter free daily quota with 'OK' probe requests):
          1. If the primary model is an OpenRouter model or no Gemini key exists, returns None in 0 ms.
          2. Sends a micro-request with the primary Gemini model simultaneously to ALL Gemini keys.
          3. If an OpenRouter key is also configured as relay, restricts Gemini probing to strong models
             (e.g. Hydrogen + 3.8-Flash) to jump to OpenRouter Vision in 0 ms when Google returns 503!
        """
        if not self._enable_key_probing:
            return None

        if is_openrouter_model(config.reasoning_model):
            return None

        try:
            pool = self._resolve_client_pool(api_keys)
        except GeminiConfigError:
            return None
        if not pool:
            return None

        or_pool = self._resolve_openrouter_key_pool(openrouter_api_keys)
        has_or = bool(or_pool)
        full_chain = self._build_fallback_chain(
            config,
            role="reasoning",
            has_gemini_keys=True,
            has_openrouter_keys=has_or,
        )
        # Only probe Gemini models (never OpenRouter); if OpenRouter is configured as a relay,
        # skip probing small Google Flash/Lite models and only check strong Google models before OpenRouter.
        if has_or:
            chain: list[str] = []
            for m in full_chain:
                if is_openrouter_model(m):
                    break
                chain.append(m)
            if not chain:
                return None
        else:
            chain = [m for m in full_chain if not is_openrouter_model(m)]
            if not chain:
                return None

        signature = self._pool_signature(pool)

        # New photo analysis: clear prior cooldowns to re-evaluate Google's live state right now
        for model_id in full_chain:
            self._circuit_breaker.reset(self._model_overload_cb_key(model_id))
            self._model_overload_strikes.pop(model_id, None)
            if is_openrouter_model(model_id):
                for or_idx, _ in or_pool:
                    self._circuit_breaker.reset(f"{model_id}@or_key{or_idx}")
            else:
                for k_idx, _ in pool:
                    self._circuit_breaker.reset(f"{model_id}@key{k_idx}")

        probe_hard_deadline = time.monotonic() + 16.0
        if deadline_monotonic is not None:
            rem_total = deadline_monotonic - time.monotonic()
            probe_hard_deadline = min(probe_hard_deadline, time.monotonic() + max(4.0, (rem_total - 10.0) * 0.30))

        entries_by_key: dict[int, KeyProbeEntry] = {
            k_idx: KeyProbeEntry(
                key_index=k_idx,
                best_model=None,
                best_model_tier=999,
                latency_ms=float("inf"),
            )
            for k_idx, _ in pool
        }
        overloaded_models: set[str] = set()
        remaining: list[tuple[int, Any]] = list(pool)

        async def _probe_single(
            key_idx: int,
            cli: Any,
            model_id: str,
            timeout_s: float,
        ) -> tuple[int, str, float, Exception | None]:
            t0 = time.monotonic()
            clamped = clamp_thinking_level(model_id, "minimal")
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
                            contents="Reply ONLY OK.",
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
                    if status in (500, 502, 503) or "unavailable" in msg_lower or "overloaded" in msg_lower:
                        return key_idx, "overloaded_503", (time.monotonic() - t0) * 1000.0, exc
                    return key_idx, "transient", (time.monotonic() - t0) * 1000.0, exc

            return key_idx, "transient", (time.monotonic() - t0) * 1000.0, None

        for tier_idx, model_id in enumerate(chain):
            if not remaining:
                break
            rem_probe = probe_hard_deadline - time.monotonic()
            if rem_probe < 1.8:
                break
            if deadline_monotonic is not None and (deadline_monotonic - time.monotonic()) < 12.0:
                break
            base_tier_t = probe_timeout_s if tier_idx == 0 else min(probe_timeout_s, 5.0)
            tier_timeout = min(base_tier_t, max(1.8, rem_probe))

            # STRICTLY SIMULTANEOUS probe across all unranked keys at this model tier
            probe_results = await asyncio.gather(
                *(_probe_single(k_idx, cli, model_id, tier_timeout) for k_idx, cli in remaining)
            )

            next_remaining: list[tuple[int, Any]] = []
            cli_by_key = dict(remaining)
            ok_count = 0
            overloaded_count = 0
            timeout_count = 0

            for k_idx, outcome, elapsed_ms, exc in probe_results:
                entry = entries_by_key[k_idx]
                if outcome == "ok":
                    ok_count += 1
                    entry.best_model = model_id
                    entry.best_model_tier = tier_idx
                    entry.latency_ms = elapsed_ms
                    # Short-circuit: this key succeeded at this tier, no need to probe lower models!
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
                elif outcome == "overloaded_503":
                    overloaded_count += 1
                    next_remaining.append((k_idx, cli_by_key[k_idx]))
                else:
                    if outcome == "timeout":
                        timeout_count += 1
                        entry.timed_out_models.add(model_id)
                    next_remaining.append((k_idx, cli_by_key[k_idx]))

            # If NO key returned OK and Google returned 503/overloaded (or 100% timeouts),
            # sideline this model GLOBALLY so the first agent doesn't waste 3 minutes on it!
            if ok_count == 0 and overloaded_count >= 1:
                overloaded_models.add(model_id)
                self._trip_model_overload(model_id, reason="probe_503_unavailable", base_cooldown_s=240.0)
            elif ok_count == 0 and timeout_count > 0 and timeout_count == len(probe_results):
                overloaded_models.add(model_id)
                self._trip_model_overload(model_id, reason="probe_all_timeout", base_cooldown_s=90.0)

            remaining = next_remaining

        ranked_entries = sorted(
            entries_by_key.values(),
            key=lambda e: (1 if e.invalid_key else 0, e.best_model_tier, e.latency_ms, e.key_index),
        )
        plan = KeyRoutingPlan(
            pool_signature=signature,
            model_chain=list(chain),
            entries=ranked_entries,
            overloaded_models=overloaded_models,
        )
        self._routing_plans[signature] = plan
        logger.info("Parallel multi-key probe completed: %s", plan.describe_french())
        return plan

    def _build_ordered_slots(
        self,
        *,
        gemini_pool: list[tuple[int, Any]],
        openrouter_pool: list[tuple[int, str]],
        chain: list[str],
        role: str,
        paid_client: Any | None = None,
        use_paid_for_reasoning: bool = False,
        primary_reasoning_model: str = "",
    ) -> tuple[list[tuple[str, int, Any, str]], dict[int, KeyProbeEntry]]:
        """
        Build the hybrid slot sequence (Paid Tier 1 + Gemini Free Tier + OpenRouter) in HORIZONTAL FAILOVER order:
          - Paid-only models (e.g. `gemini-4-neon`) NEVER run on Free Tier keys.
          - When `use_paid_for_reasoning` is active, the Paid Tier 1 key takes priority on `role="reasoning"`,
            while `role="fast"` stays strictly on Free Tier keys (`$0`) whenever a free key exists.
        """
        plan = self._routing_plans.get(self._pool_signature(gemini_pool)) if gemini_pool else None
        pool_by_idx = dict(gemini_pool)
        entries_map: dict[int, KeyProbeEntry] = {}

        base_gemini_keys: list[tuple[int, Any, KeyProbeEntry | None]] = []
        if plan is not None:
            seen_keys: set[int] = set()
            valid_entries = [e for e in plan.entries if not e.invalid_key] or list(plan.entries)
            for entry in valid_entries:
                if entry.key_index in pool_by_idx and entry.key_index not in seen_keys:
                    base_gemini_keys.append((entry.key_index, pool_by_idx[entry.key_index], entry))
                    entries_map[entry.key_index] = entry
                    seen_keys.add(entry.key_index)
            for k_idx, cli in gemini_pool:
                if k_idx not in seen_keys:
                    base_gemini_keys.append((k_idx, cli, None))
        else:
            base_gemini_keys = [(k_idx, cli, None) for k_idx, cli in gemini_pool]

        paid_priority_models = {primary_reasoning_model, "gemini-helium", "gemini-4-hydrogen", "gemini-3.8-flash"}
        healthy_models = [
            m
            for m in chain
            if not self._is_model_overloaded(m)
            or (
                paid_client is not None
                and (
                    _is_paid_only_gemini_model(m)
                    or (role == "reasoning" and use_paid_for_reasoning and m in paid_priority_models)
                    or not base_gemini_keys
                )
            )
        ]
        active_chain = healthy_models if healthy_models else chain

        slots: list[tuple[str, int, Any, str]] = []
        for model_id in active_chain:
            if is_openrouter_model(model_id):
                rotated_or = self._rotate_pool_by_cursor(openrouter_pool, "openrouter", model_id)
                for or_idx, or_key in rotated_or:
                    if self._circuit_breaker.is_open(f"{model_id}@or_key{or_idx}"):
                        continue
                    slots.append((model_id, or_idx, or_key, "openrouter"))
                continue

            if _is_paid_only_gemini_model(model_id):
                if paid_client is not None:
                    slots.append((model_id, 0, paid_client, "gemini_paid"))
                continue

            # On standard Gemini models:
            # - With Paid API mode enabled on `role="reasoning"`, top priority goes to the Tier 1 key (zero Free Tier 503s)
            # - On `role="fast"`, the paid key is used ONLY if no Free Tier key is configured!
            if paid_client is not None:
                if role == "reasoning" and (
                    (use_paid_for_reasoning and model_id in paid_priority_models)
                    or not base_gemini_keys
                ):
                    slots.append((model_id, 0, paid_client, "gemini_paid"))
                elif role == "fast" and not base_gemini_keys:
                    slots.append((model_id, 0, paid_client, "gemini_paid"))

            if not base_gemini_keys:
                continue

            if plan is not None:
                def _tier_sort_key(item: tuple[int, Any, KeyProbeEntry | None]) -> tuple[int, int, float, int]:
                    k_idx, _cli, entry = item
                    if entry is None:
                        return (1, 999, float("inf"), k_idx)
                    exact_hit = 0 if entry.best_model == model_id else 1
                    return (exact_hit, entry.best_model_tier, entry.latency_ms, k_idx)

                tier_keys = sorted(base_gemini_keys, key=_tier_sort_key)
                for k_idx, cli, _entry in tier_keys:
                    if self._circuit_breaker.is_open(f"__project_zero_quota__@key{k_idx}"):
                        continue
                    if self._circuit_breaker.is_open(f"{model_id}@key{k_idx}"):
                        continue
                    slots.append((model_id, k_idx, cli, "gemini"))
            else:
                rotated_keys = self._rotate_pool_by_cursor(base_gemini_keys, "gemini", model_id)
                fresh_keys: list[tuple[int, Any]] = []
                soft_429_keys: list[tuple[int, Any]] = []
                for k_idx, cli, _entry in rotated_keys:
                    if self._circuit_breaker.is_open(f"__project_zero_quota__@key{k_idx}"):
                        continue
                    if self._circuit_breaker.is_open(f"{model_id}@key{k_idx}"):
                        continue
                    if self._is_key_recently_rate_limited(k_idx):
                        soft_429_keys.append((k_idx, cli))
                    else:
                        fresh_keys.append((k_idx, cli))
                for k_idx, cli in fresh_keys + soft_429_keys:
                    slots.append((model_id, k_idx, cli, "gemini"))

        if not slots:
            for model_id in active_chain:
                if is_openrouter_model(model_id):
                    for or_idx, or_key in self._rotate_pool_by_cursor(openrouter_pool, "openrouter", model_id):
                        slots.append((model_id, or_idx, or_key, "openrouter"))
                elif _is_paid_only_gemini_model(model_id) and paid_client is not None:
                    slots.append((model_id, 0, paid_client, "gemini_paid"))
                else:
                    if paid_client is not None and not base_gemini_keys:
                        slots.append((model_id, 0, paid_client, "gemini_paid"))
                    for k_idx, cli, _ in self._rotate_pool_by_cursor(base_gemini_keys, "gemini", model_id):
                        slots.append((model_id, k_idx, cli, "gemini"))
        return slots, entries_map

    def _resolve_paid_gemini_client(self, override_paid_key: str | None = None) -> Any | None:
        """Return the dedicated `genai.Client` for the paid Gemini key (Tier 1), or None if not configured."""
        if self._injected_paid_client is not None:
            return self._injected_paid_client

        raw = (override_paid_key or "").strip() or self._settings.paid_gemini_api_key
        if not raw or raw == "your_gemini_paid_api_key_here":
            return None

        if raw not in self._clients_by_key:
            self._clients_by_key[raw] = genai.Client(
                api_key=raw,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._clients_by_key[raw]

    def _try_resolve_gemini_pool(self, override_api_keys: list[str] | None = None) -> list[tuple[int, Any]]:
        """Return [(key_index_1based, client), ...] for Gemini, or [] if no Gemini key is configured."""
        if self._injected_clients is not None:
            return [(idx + 1, cli) for idx, cli in enumerate(self._injected_clients)]

        merged_keys = parse_api_key_list(
            list(override_api_keys or []) + self._settings.all_gemini_api_keys,
            placeholder="your_gemini_api_key_here",
        )

        if not merged_keys:
            return []

        pool: list[tuple[int, Any]] = []
        for idx, key in enumerate(merged_keys, start=1):
            if key not in self._clients_by_key:
                # Disable the 5 hidden tenacity retries in the google-genai SDK to keep failover instant!
                self._clients_by_key[key] = genai.Client(
                    api_key=key,
                    http_options=types.HttpOptions(
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )
            pool.append((idx, self._clients_by_key[key]))
        return pool

    def _resolve_client_pool(self, override_api_keys: list[str] | None = None) -> list[tuple[int, Any]]:
        """Return [(key_index_1based, client), ...] without ever exposing keys in logs."""
        pool = self._try_resolve_gemini_pool(override_api_keys)
        if not pool:
            raise GeminiConfigError(
                "No Gemini API key configured. Set GEMINI_API_KEY (or GEMINI_API_KEYS) in .env "
                "or add your Gemini / OpenRouter keys in AI Settings."
            )
        return pool

    def _build_fallback_chain(
        self,
        config: ResolvedModelConfig,
        role: str,
        *,
        has_gemini_keys: bool = True,
        has_paid_gemini_key: bool = False,
        has_openrouter_keys: bool = False,
    ) -> list[str]:
        # Actively supported Google AI Studio Free Tier models (Helium -> Hydrogen -> 3.8-flash -> 3.6-flash -> 3.5-flash-lite -> 3.1-flash-lite)
        extra_reasoning_relays = (
            ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
            if (self._injected_clients is None and self._injected_paid_client is None)
            else []
        )
        extra_fast_relays = (
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]
            if (self._injected_clients is None and self._injected_paid_client is None)
            else []
        )
        or_reasoning_relays = list(DEFAULT_OPENROUTER_FREE_FALLBACKS)
        or_fast_relays = list(DEFAULT_OPENROUTER_FREE_FALLBACKS)
        has_any_gemini = has_gemini_keys or has_paid_gemini_key

        if role == "fast":
            if has_any_gemini and not is_openrouter_model(config.fast_model):
                ordered = [
                    config.fast_model,
                    *extra_fast_relays,
                    config.fallback_model,
                    *([] if _is_paid_only_gemini_model(config.reasoning_model) else [config.reasoning_model]),
                    *(or_fast_relays if has_openrouter_keys else []),
                ]
            elif has_openrouter_keys:
                ordered = [
                    config.fast_model,
                    *or_fast_relays,
                    config.fallback_model,
                    config.reasoning_model,
                    *(extra_fast_relays if has_any_gemini else []),
                ]
            else:
                ordered = [config.fast_model, *extra_fast_relays, config.fallback_model, config.reasoning_model]
        else:
            paid_relay_top = (
                ["gemini-helium", "gemini-4-hydrogen"]
                if (_is_paid_only_gemini_model(config.reasoning_model) and has_any_gemini)
                else (
                    ["gemini-4-hydrogen"]
                    if (
                        config.reasoning_model.strip().lower() == "gemini-helium"
                        and has_any_gemini
                        and self._injected_clients is None
                        and self._injected_paid_client is None
                    )
                    else []
                )
            )
            if has_openrouter_keys:
                if is_openrouter_model(config.reasoning_model):
                    # Primary OpenRouter mode (Nemotron only): on timeout / 429 / 503,
                    # fall back directly to the horizontal Gemini chain (Helium -> Hydrogen -> 3.8-Flash -> 3.6-Flash -> Lite)
                    default_gem_top = self._settings.gemini_reasoning_model.strip() or "gemini-helium"
                    gem_top = [default_gem_top] if not is_openrouter_model(default_gem_top) else ["gemini-helium"]
                    gem_fb = [config.fallback_model] if not is_openrouter_model(config.fallback_model) else []
                    ordered = [
                        config.reasoning_model,
                        *gem_top,
                        *gem_fb,
                        *extra_reasoning_relays[:-1],
                        config.fast_model,
                        *extra_reasoning_relays[-1:],
                    ]
                else:
                    # Hybrid mode (primary Gemini + OpenRouter configured):
                    # prefer strong Gemini models (e.g. Neon -> Helium -> Hydrogen -> 3.8-Flash -> 3.6-Flash),
                    # then Nemotron (OpenRouter), BEFORE ever degrading to flash-lite!
                    ordered = [
                        config.reasoning_model,
                        *paid_relay_top,
                        config.fallback_model,
                        *extra_reasoning_relays[:-1],
                        *or_reasoning_relays,
                        config.fast_model,
                        *extra_reasoning_relays[-1:],
                    ]
            else:
                ordered = [
                    config.reasoning_model,
                    *paid_relay_top,
                    config.fallback_model,
                    *extra_reasoning_relays[:-1],
                    config.fast_model,
                    *extra_reasoning_relays[-1:],
                ]

        deduped: list[str] = []
        for model_id in ordered:
            m = model_id.strip()
            if not m or m in deduped:
                continue
            if is_openrouter_model(m) and not has_openrouter_keys:
                continue
            if not is_openrouter_model(m) and not has_any_gemini:
                continue
            if _is_paid_only_gemini_model(m) and not has_paid_gemini_key:
                continue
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
        request_timeout_s: float | None = None,
    ) -> tuple[types.GenerateContentConfig, str | None]:
        spec = get_model_spec(model_id)
        kwargs: dict[str, Any] = {}

        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        # Hard rule: NEVER pass temperature or top_p to gemini-helium / gemini-4-hydrogen
        if not spec.disallow_sampling_params and temperature is not None:
            kwargs["temperature"] = temperature

        effective_thinking: str | None = None
        if include_thinking:
            clamped = clamp_thinking_level(model_id, thinking_level)
            if clamped is not None:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=clamped)
                effective_thinking = clamped

        # On thinking models (Helium, Hydrogen, 3.8-flash), max_output_tokens includes thoughts_token_count:
        # 24576 on high/xhigh (16384 on minimal/low/medium) prevents thought-starved empty MAX_TOKENS responses
        # without reserving 65k tokens against Free Tier TPM quota!
        if effective_thinking is not None:
            min_budget = 24576 if effective_thinking in ("high", "xhigh") else 16384
            kwargs["max_output_tokens"] = max(max_output_tokens or min_budget, min_budget)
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

        # Sync X-Server-Timeout with our client timeout so Google actually cancels server compute if exceeded
        if request_timeout_s is not None and request_timeout_s >= 1.0:
            kwargs["http_options"] = types.HttpOptions(
                timeout=max(5000, int(round(request_timeout_s * 1000.0)))
            )

        return types.GenerateContentConfig(**kwargs), effective_thinking

    @staticmethod
    def _format_slot_label(
        model_id: str,
        key_index: int,
        total_keys: int,
        provider: str = "gemini",
    ) -> str:
        if provider == "gemini_paid":
            return f"{model_id} (Paid · Tier 1)"
        if provider == "openrouter":
            return f"{model_id} (OpenRouter · Key #{key_index})" if total_keys > 1 else f"{model_id} (OpenRouter)"
        return f"{model_id} (Key #{key_index})" if total_keys > 1 else model_id

    @staticmethod
    def _cb_key_for_slot(model_id: str, key_index: int, provider: str) -> str:
        if provider == "gemini_paid":
            return f"{model_id}@paid"
        return f"{model_id}@or_key{key_index}" if provider == "openrouter" else f"{model_id}@key{key_index}"

    @staticmethod
    def _wrap_openrouter_response(or_resp: Any) -> Any:
        fn_calls = [
            types.FunctionCall(id=tc.id, name=tc.name, args=tc.args)
            for tc in (or_resp.tool_calls or [])
        ]
        assistant_parts: list[types.Part] = []
        if or_resp.text:
            assistant_parts.append(types.Part.from_text(text=or_resp.text))
        for fc in fn_calls:
            assistant_parts.append(types.Part(function_call=fc))
        cand_content = types.Content(role="model", parts=assistant_parts) if assistant_parts else None
        candidates = (
            [
                SimpleNamespace(
                    content=cand_content,
                    finish_reason=or_resp.finish_reason,
                    grounding_metadata=None,
                )
            ]
            if cand_content is not None
            else []
        )
        return SimpleNamespace(
            text=or_resp.text,
            parsed=None,
            function_calls=fn_calls or None,
            candidates=candidates,
            prompt_feedback=None,
            usage_metadata=None,
            _openrouter_actual_model=or_resp.actual_model,
        )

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
        paid_api_key: str | None = None,
        openrouter_api_keys: list[str] | None = None,
        timeout_override_s: float | None = None,
        deadline_monotonic: float | None = None,
        handoff_context: str | None = None,
        require_non_empty: bool = True,
        on_model_switch: ModelSwitchCallback | None = None,
    ) -> tuple[Any, str, str | None]:
        try:
            gemini_pool = self._resolve_client_pool(api_keys)
        except GeminiConfigError:
            gemini_pool = []
        paid_client = self._resolve_paid_gemini_client(paid_api_key)
        openrouter_pool = self._resolve_openrouter_key_pool(openrouter_api_keys)
        if not gemini_pool and paid_client is None and not openrouter_pool:
            raise GeminiConfigError(
                "No Gemini (free or paid) or OpenRouter API key configured. "
                "Set GEMINI_API_KEY, GEMINI_PAID_API_KEY, or OPENROUTER_API_KEY in .env, "
                "or add your keys in AI Settings."
            )

        total_gemini_keys = len(gemini_pool)
        total_or_keys = len(openrouter_pool)
        use_paid_for_reasoning = paid_client is not None and (
            config.use_paid_api or _is_paid_only_gemini_model(config.reasoning_model)
        )
        chain = self._build_fallback_chain(
            config,
            role=role,
            has_gemini_keys=bool(gemini_pool),
            has_paid_gemini_key=paid_client is not None,
            has_openrouter_keys=bool(openrouter_pool),
        )
        if not chain:
            raise GeminiConfigError(
                "The selected model requires an API key for its provider (Paid Tier 1, Gemini, or OpenRouter). "
                "Add the key in AI Settings."
            )

        def _slot_label(s_model: str, s_key_idx: int, s_provider: str) -> str:
            tot = total_or_keys if s_provider == "openrouter" else total_gemini_keys
            return self._format_slot_label(s_model, s_key_idx, tot, provider=s_provider)

        # Hybrid sequence (Paid Tier 1 + Gemini Free Tier + OpenRouter) in HORIZONTAL FAILOVER order
        slots, entries_by_key = self._build_ordered_slots(
            gemini_pool=gemini_pool,
            openrouter_pool=openrouter_pool,
            chain=chain,
            role=role,
            paid_client=paid_client,
            use_paid_for_reasoning=use_paid_for_reasoning,
            primary_reasoning_model=config.reasoning_model,
        )
        is_mocked = (
            self._injected_clients is not None
            or self._injected_paid_client is not None
            or self._openrouter_http_client is not None
        )
        last_error: Exception | None = None
        has_probe_plan = bool(entries_by_key)
        switched_from_first = bool(slots and slots[0][0] != chain[0])
        skipped_by_cb = False
        attempted_slots = 0
        consecutive_503_by_model: dict[str, int] = {}
        elapsed_503_by_model: dict[str, float] = {}
        skipped_models_this_call: set[str] = set()
        keys_429_this_call: set[int] = set()
        timeout_floor = 0.05 if is_mocked else 6.0
        effective_timeout = max(timeout_floor, min(self._call_timeout, timeout_override_s or self._call_timeout))
        # In "Unlimited" mode (deadline_monotonic is None), NO synthetic cap should ever raise
        # GeminiBudgetExceededError ("Cycle time budget reached").
        effective_deadline = deadline_monotonic

        def _budget_remaining() -> float | None:
            if effective_deadline is None:
                return None
            return effective_deadline - time.monotonic()

        def _provider_pool_size(s_provider: str) -> int:
            if s_provider == "openrouter":
                return total_or_keys
            if s_provider == "gemini":
                return total_gemini_keys
            return 1

        def _is_slot_blocked(s_model: str, s_key: int, s_prov: str) -> bool:
            if s_model in skipped_models_this_call:
                return True
            if s_prov != "gemini_paid" and self._is_model_overloaded(s_model):
                return True
            return self._circuit_breaker.is_open(self._cb_key_for_slot(s_model, s_key, s_prov))

        def _reprioritize_model_slots_from(start_pos: int, target_model: str) -> None:
            """Stably place fresh Gemini keys ahead of keys that already hit 429 during this call."""
            if has_probe_plan or not keys_429_this_call:
                return
            block_start: int | None = None
            block_end = start_pos
            for idx in range(start_pos, len(slots)):
                cand_m, _cand_k, _cand_cli, cand_prov = slots[idx]
                if cand_m == target_model and cand_prov == "gemini":
                    if block_start is None:
                        block_start = idx
                    block_end = idx + 1
                elif block_start is not None:
                    break
            if block_start is None or (block_end - block_start) <= 1:
                return
            block = slots[block_start:block_end]
            fresh_block = [s for s in block if s[1] not in keys_429_this_call]
            soft_block = [s for s in block if s[1] in keys_429_this_call]
            if fresh_block and soft_block:
                slots[block_start:block_end] = fresh_block + soft_block

        def _find_next_distinct_model_slot(
            from_pos: int,
            cur_model: str,
            *,
            allow_reprioritize: bool = True,
        ) -> tuple[str, int, Any, str] | None:
            seen_reprioritized: set[str] = set()
            idx = from_pos + 1
            while idx < len(slots):
                cand_m, cand_k, cand_cli, cand_prov = slots[idx]
                if cand_m == cur_model:
                    idx += 1
                    continue
                if allow_reprioritize and cand_prov == "gemini" and cand_m not in seen_reprioritized:
                    seen_reprioritized.add(cand_m)
                    _reprioritize_model_slots_from(idx, cand_m)
                    cand_m, cand_k, cand_cli, cand_prov = slots[idx]
                if _is_slot_blocked(cand_m, cand_k, cand_prov):
                    idx += 1
                    continue
                return cand_m, cand_k, cand_cli, cand_prov
            return None

        def _find_next_available_slot(
            from_pos: int,
            cur_model: str,
            *,
            allow_reprioritize: bool = True,
        ) -> tuple[str, int, Any, str] | None:
            for idx in range(from_pos + 1, len(slots)):
                cand_m, cand_k, cand_cli, cand_prov = slots[idx]
                if cand_m != cur_model:
                    break
                if not _is_slot_blocked(cand_m, cand_k, cand_prov):
                    return cand_m, cand_k, cand_cli, cand_prov
            return _find_next_distinct_model_slot(
                from_pos,
                cur_model,
                allow_reprioritize=allow_reprioritize,
            )

        for slot_pos in range(len(slots)):
            model_id, key_idx, client_or_key, provider = slots[slot_pos]
            rem_before_slot = _budget_remaining()
            if rem_before_slot is not None and rem_before_slot <= 2.5:
                raise GeminiBudgetExceededError(
                    "Cycle time budget reached — stopping AI attempts to conclude within the chosen limit."
                )

            cb_key = self._cb_key_for_slot(model_id, key_idx, provider)
            key_entry = entries_by_key.get(key_idx) if provider == "gemini" else None
            key_rpm_limiter = (
                self._paid_rpm_limiter
                if provider == "gemini_paid"
                else (
                    self._get_openrouter_rpm_limiter(key_idx)
                    if provider == "openrouter"
                    else self._get_key_rpm_limiter(key_idx)
                )
            )
            peek_next_slot = _find_next_available_slot(slot_pos, model_id, allow_reprioritize=False)
            current_label = _slot_label(model_id, key_idx, provider)
            peek_next_label = (
                _slot_label(peek_next_slot[0], peek_next_slot[1], peek_next_slot[3])
                if peek_next_slot
                else None
            )

            # Skip in 0 ms any model explicitly sidelined for this call or in global cooldown (Free Tier isolated from Tier 1)
            if (
                model_id in skipped_models_this_call
                or (provider != "gemini_paid" and self._is_model_overloaded(model_id))
            ) and peek_next_slot is not None:
                switched_from_first = True
                continue

            if self._circuit_breaker.is_open(cb_key) and peek_next_slot is not None:
                reason = self._circuit_breaker.open_reason(cb_key) or "circuit_breaker_open"
                logger.debug("Slot %s in cooldown (%s) -> skipping to %s", current_label, reason, peek_next_label)
                switched_from_first = True
                skipped_by_cb = True
                continue

            if skipped_by_cb and on_model_switch:
                skipped_by_cb = False
                first_label = _slot_label(slots[0][0], slots[0][1], slots[0][3])
                on_model_switch(first_label, current_label, "circuit_breaker_relay", 429, None)

            current_attempt_rank = attempted_slots
            attempted_slots += 1
            slot_started_at = time.monotonic()

            # When switching to a fallback model or another key, inject the continuity summary!
            effective_sys = system_instruction or ""
            if switched_from_first and handoff_context:
                effective_sys = (
                    f"{effective_sys}\n\n=== CONTEXT HANDOFF AFTER API / MODEL SWITCH ===\n"
                    f"{handoff_context}\n"
                    "Continue exactly where the previous model/key left off without redoing already validated work."
                ).strip()

            include_thinking = True
            slot_thinking: ThinkingLevel | None = thinking_level
            slot_max_tokens: int | None = max_output_tokens
            downgraded_for_empty = False
            timeout_downgrades = 0
            transient_retries_on_slot = 0
            if not is_mocked and peek_next_slot is not None:
                if deadline_monotonic is None:
                    # Unlimited mode: allow real compute time for thinking models (Hydrogen / 3.8-Flash / 3.6-Flash)
                    base_slot_cap = min(
                        effective_timeout,
                        45.0 if provider == "openrouter" else (75.0 if current_attempt_rank == 0 else 55.0),
                    )
                else:
                    base_slot_cap = min(
                        effective_timeout,
                        30.0 if provider == "openrouter" else (45.0 if current_attempt_rank == 0 else 30.0),
                    )
            else:
                base_slot_cap = (
                    min(effective_timeout, 30.0 if deadline_monotonic is not None else 55.0)
                    if (current_attempt_rank >= 1 and peek_next_slot is not None)
                    else effective_timeout
                )
            slot_tools: list[types.Tool] | None = (
                [t for t in tools if getattr(t, "google_search", None) is None] or None
                if (tools and provider == "gemini" and self._grounding_quota_unavailable)
                else tools
            )
            max_slot_attempts = max(4, self._max_retries + 3)

            async def _run_provider_call(
                s_model: str,
                s_cli_or_key: Any,
                s_provider: str,
                s_thinking: ThinkingLevel | None,
                s_inc_thinking: bool,
                s_timeout: float,
                s_max_tokens: int | None = None,
            ) -> tuple[Any, str | None]:
                eff_max_tokens = s_max_tokens if s_max_tokens is not None else max_output_tokens
                if s_provider == "openrouter":
                    eff_t = clamp_thinking_level(s_model, s_thinking) if s_inc_thinking else None
                    or_messages = convert_gemini_contents_to_messages(
                        contents,
                        system_instruction=effective_sys or None,
                    )
                    or_tools = convert_gemini_tools_to_openai(slot_tools)
                    or_resp = await call_openrouter_chat(
                        api_key=str(s_cli_or_key),
                        model_id=s_model,
                        messages=or_messages,
                        response_schema=response_schema,
                        tools=or_tools,
                        thinking_level=eff_t,
                        max_output_tokens=eff_max_tokens,
                        temperature=temperature,
                        timeout_s=s_timeout,
                        http_client=self._openrouter_http_client,
                    )
                    return self._wrap_openrouter_response(or_resp), eff_t

                g_cfg, eff_t = self._build_generate_config(
                    model_id=s_model,
                    system_instruction=effective_sys or None,
                    thinking_level=s_thinking,
                    response_schema=response_schema,
                    tools=slot_tools,
                    max_output_tokens=eff_max_tokens,
                    temperature=temperature,
                    include_thinking=s_inc_thinking,
                    request_timeout_s=s_timeout,
                )
                gemini_safe_contents = _sanitize_contents_for_gemini(contents)
                stream_fn = getattr(s_cli_or_key.aio.models, "generate_content_stream", None)
                if callable(stream_fn):
                    stream_iter = await stream_fn(
                        model=s_model,
                        contents=gemini_safe_contents,
                        config=g_cfg,
                    )
                    g_resp = await _consume_gemini_stream(stream_iter)
                else:
                    g_resp = await s_cli_or_key.aio.models.generate_content(
                        model=s_model,
                        contents=gemini_safe_contents,
                        config=g_cfg,
                    )
                return g_resp, eff_t

            for attempt in range(max_slot_attempts):
                rem_attempt = _budget_remaining()
                if rem_attempt is not None and rem_attempt <= 2.5:
                    raise GeminiBudgetExceededError(
                        "Cycle time budget reached — stopping AI attempts."
                    )
                if rem_attempt is not None:
                    if peek_next_slot is not None and rem_attempt > 10.0:
                        fair_share = max(5.5, rem_attempt * (0.52 if current_attempt_rank == 0 else 0.45))
                        slot_timeout = min(base_slot_cap, fair_share)
                    else:
                        slot_timeout = min(base_slot_cap, max(4.0, rem_attempt - 1.2))
                else:
                    slot_timeout = base_slot_cap

                if timeout_downgrades > 0 and not is_mocked:
                    slot_timeout = min(slot_timeout, 45.0 if deadline_monotonic is None else 25.0)

                effective_thinking: str | None = (
                    clamp_thinking_level(model_id, slot_thinking) if include_thinking else None
                )

                try:
                    if rem_attempt is not None:
                        await asyncio.wait_for(
                            key_rpm_limiter.acquire(),
                            timeout=max(1.0, rem_attempt - 2.0),
                        )
                        if not is_mocked and provider == "gemini":
                            await asyncio.wait_for(
                                self._global_spacing_limiter.acquire(),
                                timeout=max(1.0, rem_attempt - 2.0),
                            )
                    else:
                        await key_rpm_limiter.acquire()
                        if not is_mocked and provider == "gemini":
                            await self._global_spacing_limiter.acquire()

                    rem_call = _budget_remaining()
                    if rem_call is not None and rem_call <= 2.0:
                        raise GeminiBudgetExceededError("Cycle time budget reached.")
                    call_timeout = (
                        min(slot_timeout, max(3.5, rem_call - 1.0))
                        if rem_call is not None
                        else slot_timeout
                    )

                    winning_model_id = model_id
                    winning_key_idx = key_idx
                    winning_provider = provider
                    winning_label = current_label
                    winning_thinking = effective_thinking

                    async with self._semaphore:
                        response, winning_thinking = await asyncio.wait_for(
                            _run_provider_call(
                                model_id,
                                client_or_key,
                                provider,
                                slot_thinking,
                                include_thinking,
                                call_timeout,
                                slot_max_tokens,
                            ),
                            timeout=call_timeout,
                        )

                    if winning_provider == "openrouter":
                        actual_or_model = getattr(response, "_openrouter_actual_model", None)
                        if isinstance(actual_or_model, str) and actual_or_model.strip() and actual_or_model != winning_model_id:
                            winning_label = _slot_label(actual_or_model.strip(), winning_key_idx, "openrouter")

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
                                f"Empty response returned by {winning_label} ({diag})"
                            )
                            logger.warning(
                                "Empty HTTP 200 response on %s (%s) — attempt %d/%d",
                                winning_label,
                                diag,
                                attempt + 1,
                                max_slot_attempts,
                            )
                            if not downgraded_for_empty and winning_thinking is not None and winning_model_id == model_id:
                                downgraded_for_empty = True
                                if _is_max_tokens_finish_reason(response):
                                    # Thought tokens exhausted output budget: bump max_output_tokens + lower thinking
                                    slot_max_tokens = min(32768, max(32768, (slot_max_tokens or 16384) * 2))
                                    retry_lvl = clamp_thinking_level(model_id, "low") or winning_thinking
                                    slot_thinking = retry_lvl
                                    logger.info(
                                        "Immediate retry on %s with max_output_tokens=%d, thinking_level=%s after MAX_TOKENS empty response (%s)",
                                        current_label,
                                        slot_max_tokens,
                                        retry_lvl,
                                        diag,
                                    )
                                    continue
                                if "malformed_function_call" in diag.lower():
                                    # Tool-call syntax hiccup on Gemini Helium/Hydrogen: retry once at medium/same
                                    # thinking rather than collapsing straight to minimal!
                                    retry_lvl = clamp_thinking_level(model_id, "medium") or winning_thinking
                                    slot_thinking = retry_lvl
                                    logger.info(
                                        "Immediate retry on %s with thinking_level=%s after MALFORMED_FUNCTION_CALL (%s)",
                                        current_label,
                                        retry_lvl,
                                        diag,
                                    )
                                    continue
                                lowest_allowed = clamp_thinking_level(model_id, "minimal")
                                if lowest_allowed is not None and winning_thinking != lowest_allowed:
                                    slot_thinking = lowest_allowed
                                    logger.info(
                                        "Immediate retry on %s with thinking_level=%s after empty response (%s)",
                                        current_label,
                                        lowest_allowed,
                                        diag,
                                    )
                                    continue
                                # On gemini-helium / gemini-4-hydrogen (disallow_sampling_params=True), omitting
                                # thinking_config defaults the model back to HIGH while shrinking max_output_tokens to 8192!
                                if not get_model_spec(model_id).disallow_sampling_params:
                                    include_thinking = False
                                    logger.info(
                                        "Immediate retry on %s without thinking_config after empty response (%s)",
                                        current_label,
                                        diag,
                                    )
                                    continue

                            # CRITICAL FIX: An empty HTTP 200 (MALFORMED_FUNCTION_CALL, MAX_TOKENS, SAFETY, or
                            # empty payload) is a MODEL/prompt failure, NEVER an API key quota failure!
                            # Sidelining `model_id` for this call prevents burning through 10–20 keys of the
                            # exact same model on the exact same prompt and jumps straight to the next model tier!
                            skipped_models_this_call.add(model_id)
                            next_slot = _find_next_distinct_model_slot(slot_pos, model_id, allow_reprioritize=True)
                            next_label = (
                                _slot_label(next_slot[0], next_slot[1], next_slot[3])
                                if next_slot
                                else None
                            )
                            self._advance_rr_cursor(provider, model_id, key_idx, _provider_pool_size(provider))
                            if next_slot is not None and next_label:
                                switched_from_first = True
                                logger.warning(
                                    "Persistent empty response on %s (%s) -> skipping remaining keys of %s and relaying to %s",
                                    winning_label,
                                    diag,
                                    model_id,
                                    next_label,
                                )
                                if on_model_switch:
                                    on_model_switch(
                                        winning_label,
                                        next_label,
                                        "empty_response_fallback",
                                        None,
                                        None,
                                    )
                                break
                            raise GeminiExhaustedError(
                                f"Empty response across the entire AI fallback chain ({diag})."
                            ) from last_error

                    self._clear_model_overload(winning_model_id)
                    self._consecutive_429_by_slot.pop(cb_key, None)
                    if winning_provider == "gemini":
                        self._key_last_429_monotonic.pop(winning_key_idx, None)
                    self._advance_rr_cursor(
                        winning_provider,
                        winning_model_id,
                        winning_key_idx,
                        _provider_pool_size(winning_provider),
                    )
                    return response, winning_label, winning_thinking
                except asyncio.CancelledError:
                    raise
                except _TIMEOUT_EXCEPTIONS as exc:
                    last_error = exc
                    rem_after_timeout = _budget_remaining()
                    lower_thinking = _step_down_thinking_level(
                        model_id,
                        effective_thinking,  # type: ignore[arg-type]
                        aggressive=(deadline_monotonic is not None or switched_from_first or slot_timeout >= 40.0),
                    )
                    can_step_down = (
                        lower_thinking is not None
                        and not (provider == "openrouter" and peek_next_slot is not None)
                        and timeout_downgrades < 1
                        and attempt + 1 < max_slot_attempts
                        and (rem_after_timeout is None or rem_after_timeout >= 12.0)
                    )
                    if can_step_down:
                        timeout_downgrades += 1
                        slot_thinking = lower_thinking
                        logger.warning(
                            "Timeout (%.1fs) on %s (thinking=%s) -> lowering thinking to '%s' "
                            "on the same key (quota preserved)",
                            slot_timeout,
                            current_label,
                            effective_thinking,
                            lower_thinking,
                        )
                        continue

                    self._advance_rr_cursor(provider, model_id, key_idx, _provider_pool_size(provider))
                    if provider == "openrouter":
                        skipped_models_this_call.add(model_id)
                        jump_slot = (
                            _find_next_distinct_model_slot(slot_pos, model_id, allow_reprioritize=True)
                            or _find_next_available_slot(slot_pos, model_id, allow_reprioritize=True)
                        )
                    else:
                        # Track consecutive persistent timeouts per Gemini model: after 2 consecutive
                        # full-timeout failures (even after lowering thinking), apply a 90s soft cooldown
                        # so subsequent calls don't stall for 5+ minutes on a silently hanging backend!
                        t_strikes = self._model_timeout_strikes.get(model_id, 0) + 1
                        self._model_timeout_strikes[model_id] = t_strikes
                        if t_strikes >= 2:
                            skipped_models_this_call.add(model_id)
                            self._trip_model_overload(
                                model_id,
                                reason="timeout_model_stalled_skip",
                                base_cooldown_s=90.0,
                            )
                            jump_slot = (
                                _find_next_distinct_model_slot(slot_pos, model_id, allow_reprioritize=True)
                                or _find_next_available_slot(slot_pos, model_id, allow_reprioritize=True)
                            )
                        else:
                            jump_slot = _find_next_available_slot(slot_pos, model_id, allow_reprioritize=True)
                    jump_label = _slot_label(jump_slot[0], jump_slot[1], jump_slot[3]) if jump_slot else None
                    logger.warning(
                        "Persistent timeout (%.1fs) on %s (thinking=%s) -> switching to %s (key quota preserved)",
                        slot_timeout,
                        current_label,
                        effective_thinking,
                        jump_label or "end of chain",
                    )
                    if jump_slot is not None and jump_label:
                        switched_from_first = True
                        if on_model_switch:
                            on_model_switch(current_label, jump_label, "timeout_temporary_fallback", 504, None)
                        break
                    raise GeminiExhaustedError(f"Timeout across the entire AI fallback chain ({effective_timeout:.0f}s).") from exc
                except Exception as exc:
                    last_error = exc
                    status = _extract_http_status(exc)
                    msg_lower = str(exc).lower()

                    if status == 400 and include_thinking and "thinking" in msg_lower:
                        logger.info("Slot %s rejected thinking_level — retrying without thinking_config", current_label)
                        include_thinking = False
                        continue

                    has_google_search_tool = bool(
                        provider in ("gemini", "gemini_paid")
                        and slot_tools
                        and any(getattr(t, "google_search", None) is not None for t in slot_tools)
                    )
                    if has_google_search_tool and (status in (400, 429) or "resource_exhausted" in msg_lower):
                        if provider == "gemini":
                            self._grounding_quota_unavailable = True
                        slot_tools = [t for t in (slot_tools or []) if getattr(t, "google_search", None) is None] or None
                        logger.warning(
                            "Google Search Grounding unavailable on %s (HTTP %s) "
                            "-> disabling GoogleSearch and retrying immediately with DuckDuckGo/OSM",
                            current_label,
                            status or 429,
                        )
                        continue

                    is_rate_limit = status == 429 or "resource_exhausted" in msg_lower
                    is_transient = (
                        status in (500, 502, 503, 504)
                        or "unavailable" in msg_lower
                        or "overloaded" in msg_lower
                        or "deadline_exceeded" in msg_lower
                        or isinstance(exc, _TRANSPORT_EXCEPTIONS)
                    )

                    if is_rate_limit:
                        project_zero = _is_project_zero_quota_error(exc)
                        daily = _is_daily_quota_error(exc)
                        retry_after = _extract_retry_after(exc)
                        strikes = self._consecutive_429_by_slot.get(cb_key, 0) + 1
                        self._consecutive_429_by_slot[cb_key] = strikes
                        if project_zero and provider == "gemini":
                            self._circuit_breaker.trip(
                                f"__project_zero_quota__@key{key_idx}",
                                cooldown_seconds=14400.0,
                                reason="project_limit_zero",
                            )
                        if daily:
                            cooldown = 900.0
                        elif strikes >= 3:
                            cooldown = 600.0
                        elif strikes == 2:
                            cooldown = 180.0
                        else:
                            cooldown = max(55.0, (retry_after or 0.0) + 2.0)
                        if key_entry is not None:
                            key_entry.exhausted_models.add(model_id)
                        if provider == "gemini":
                            self._key_last_429_monotonic[key_idx] = time.monotonic()
                            keys_429_this_call.add(key_idx)
                        self._advance_rr_cursor(provider, model_id, key_idx, _provider_pool_size(provider))

                        next_slot = _find_next_available_slot(slot_pos, model_id, allow_reprioritize=True)
                        next_label = (
                            _slot_label(next_slot[0], next_slot[1], next_slot[3])
                            if next_slot
                            else None
                        )
                        if next_slot is not None and next_label:
                            same_model_next_key = (
                                next_slot[0] == model_id
                                and next_slot[3] == provider
                                and next_slot[1] != key_idx
                            )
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
                                    "Quota 429 on %s -> horizontal rotation to %s (same model, context preserved)",
                                    current_label,
                                    next_label,
                                )
                            else:
                                logger.warning(
                                    "No keys left on %s -> stepping down to next tier %s (context preserved)",
                                    model_id,
                                    next_label,
                                )
                            if on_model_switch:
                                on_model_switch(current_label, next_label, reason, 429, retry_after)
                            break

                        if not daily and attempt < self._max_retries:
                            min_window_wait = 16.0 * (attempt + 1) if not is_mocked else self._base_backoff
                            backoff = (
                                max(retry_after, min_window_wait)
                                if retry_after is not None
                                else min(38.0, min_window_wait + random.uniform(0.3, 1.2))
                            )
                            rem_sleep = _budget_remaining()
                            if rem_sleep is not None:
                                if rem_sleep <= 10.0 or backoff >= rem_sleep - 6.0:
                                    raise GeminiBudgetExceededError(
                                        "Quota 429 reached with insufficient remaining time budget to wait — "
                                        "concluding immediately within the set limit."
                                    ) from exc
                                backoff = min(backoff, max(1.0, rem_sleep - 8.0))
                            logger.warning(
                                "HTTP 429 on last-resort fallback model %s (attempt %d/%d) — waiting %.1fs for quota window",
                                current_label,
                                attempt + 1,
                                self._max_retries,
                                backoff,
                            )
                            await asyncio.sleep(backoff)
                            continue

                        self._circuit_breaker.trip(cb_key, cooldown_seconds=cooldown, reason="429_retries_exceeded")
                        raise GeminiExhaustedError(
                            "Quota reached across all configured keys and models (Gemini / OpenRouter). "
                            "Wait ~60 seconds then click 'Retry Cycle', or add an OpenRouter / Gemini key."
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
                                and timeout_downgrades < 1
                                and attempt + 1 < max_slot_attempts
                                and (rem_after_to is None or rem_after_to >= 12.0)
                            ):
                                timeout_downgrades += 1
                                slot_thinking = lower_t
                                logger.warning(
                                    "Server timeout %s on %s (thinking=%s) -> lowering to '%s' on the same key",
                                    status or 504,
                                    current_label,
                                    effective_thinking,
                                    lower_t,
                                )
                                continue

                            self._advance_rr_cursor(provider, model_id, key_idx, _provider_pool_size(provider))
                            next_slot = _find_next_available_slot(slot_pos, model_id, allow_reprioritize=True)
                            next_label = (
                                _slot_label(next_slot[0], next_slot[1], next_slot[3])
                                if next_slot
                                else None
                            )
                            if next_slot is not None and next_label:
                                switched_from_first = True
                                if on_model_switch:
                                    on_model_switch(current_label, next_label, "timeout_temporary_fallback", 504, None)
                                break
                            raise GeminiExhaustedError(f"Server timeout (504) across the entire AI chain: {exc}") from exc

                        # Transient HTTP 500/502/503 or transport error:
                        # 1) One polite retry on the model's 1st key (recovers isolated 503 spikes in ~2s without losing the strong model),
                        #    but NO double-retry on Key #2+ if Key #1 already confirmed a 503 wave!
                        prior_503_count = consecutive_503_by_model.get(model_id, 0)
                        if prior_503_count == 0 and transient_retries_on_slot < 1 and self._max_retries >= 1:
                            backoff = (
                                1.8 + random.uniform(0.2, 1.0)
                                if not is_mocked
                                else max(0.005, self._base_backoff)
                            )
                            rem_sleep = _budget_remaining()
                            if rem_sleep is None or rem_sleep > backoff + 8.0:
                                transient_retries_on_slot += 1
                                logger.warning(
                                    "Transient HTTP %s on %s -> polite retry in %.2fs (same model, same key)",
                                    status or 503,
                                    current_label,
                                    backoff,
                                )
                                await asyncio.sleep(backoff)
                                continue

                        # 2) If still 503 after retry: PER-KEY cooldown (45s) + advance round-robin cursor +
                        #    horizontal rotation to the next distinct key of the SAME strong model.
                        #    The confirmation threshold scales gently with pool size (2 for <=5 keys, 3 for 6-11,
                        #    4 for 12+ keys) bounded by a 25s per-model 503 time cap so a slow outage still exits fast.
                        consecutive_503_by_model[model_id] = prior_503_count + 1
                        elapsed_503_by_model[model_id] = (
                            elapsed_503_by_model.get(model_id, 0.0) + max(0.0, time.monotonic() - slot_started_at)
                        )
                        self._circuit_breaker.trip(cb_key, cooldown_seconds=45.0, reason="503_key_cooldown")
                        self._advance_rr_cursor(provider, model_id, key_idx, _provider_pool_size(provider))

                        next_slot = _find_next_available_slot(slot_pos, model_id, allow_reprioritize=False)
                        next_label = (
                            _slot_label(next_slot[0], next_slot[1], next_slot[3])
                            if next_slot
                            else None
                        )
                        same_model_next_key = (
                            next_slot is not None
                            and next_slot[0] == model_id
                            and next_slot[3] == provider
                            and next_slot[1] != key_idx
                        )
                        max_503_keys = self._max_503_keys_for_pool(_provider_pool_size(provider))
                        rem_after_503 = _budget_remaining()
                        within_503_time_cap = (
                            consecutive_503_by_model[model_id] < 2
                            or (
                                elapsed_503_by_model[model_id] < 25.0
                                and (rem_after_503 is None or rem_after_503 >= 20.0)
                            )
                        )
                        if (
                            same_model_next_key
                            and next_label
                            and consecutive_503_by_model[model_id] < max_503_keys
                            and within_503_time_cap
                        ):
                            switched_from_first = True
                            logger.warning(
                                "Persistent HTTP %s on %s -> horizontal rotation to %s (same strong model)",
                                status or 503,
                                current_label,
                                next_label,
                            )
                            if on_model_switch:
                                on_model_switch(current_label, next_label, "503_key_rotated", status or 503, None)
                            break

                        # 3) Multiple distinct keys/projects returning 503 (or last key of model) -> soft 60s pause + next tier
                        skipped_models_this_call.add(model_id)
                        if provider != "gemini_paid":
                            self._trip_model_overload(
                                model_id,
                                reason="503_model_overloaded_skip",
                                base_cooldown_s=60.0,
                            )
                        jump_slot = _find_next_distinct_model_slot(slot_pos, model_id, allow_reprioritize=True)
                        if jump_slot is not None:
                            jump_label = _slot_label(jump_slot[0], jump_slot[1], jump_slot[3])
                            switched_from_first = True
                            logger.warning(
                                "HTTP %s on %s (%d key(s) returning 503) -> 60s pause on %s and relay to %s",
                                status or 503,
                                current_label,
                                consecutive_503_by_model[model_id],
                                model_id,
                                jump_label,
                            )
                            if on_model_switch:
                                on_model_switch(
                                    current_label,
                                    jump_label,
                                    "503_model_overloaded_skip",
                                    status or 503,
                                    None,
                                )
                            break

                        if attempt < self._max_retries:
                            backoff = min(8.0, self._base_backoff * (2**attempt) + random.uniform(0.1, 0.3))
                            rem_sleep = _budget_remaining()
                            if rem_sleep is not None:
                                if rem_sleep <= 8.0:
                                    raise GeminiBudgetExceededError(
                                        "Service unavailable (503) and time budget exhausted."
                                    ) from exc
                                backoff = min(backoff, max(0.5, rem_sleep - 6.0))
                            logger.warning("Last-resort model %s returned %s — short backoff %.2fs", current_label, status or 503, backoff)
                            await asyncio.sleep(backoff)
                            continue
                        raise GeminiExhaustedError(f"AI service unavailable (503 across all models): {exc}") from exc

                    if status == 404:
                        skipped_models_this_call.add(model_id)
                        self._trip_model_overload(model_id, reason="http_404_model_not_found", base_cooldown_s=600.0)
                        jump_slot = _find_next_distinct_model_slot(slot_pos, model_id, allow_reprioritize=True)
                        if jump_slot is not None:
                            jump_label = _slot_label(jump_slot[0], jump_slot[1], jump_slot[3])
                            switched_from_first = True
                            if on_model_switch:
                                on_model_switch(current_label, jump_label, "http_404_key_or_model_error", 404, None)
                            break

                    if status in (401, 402, 403, 404):
                        self._advance_rr_cursor(provider, model_id, key_idx, _provider_pool_size(provider))
                        next_slot = _find_next_available_slot(slot_pos, model_id, allow_reprioritize=True)
                        next_label = (
                            _slot_label(next_slot[0], next_slot[1], next_slot[3])
                            if next_slot
                            else None
                        )
                        if next_slot is not None and next_label:
                            reason = (
                                "http_402_insufficient_credits"
                                if status == 402
                                else f"http_{status}_key_or_model_error"
                            )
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

                    if isinstance(exc, (genai_errors.APIError, OpenRouterAPIError)):
                        raise
                    raise

        raise GeminiExhaustedError(f"No (model, API key) pair available in {chain}: {last_error}")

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
        paid_api_key: str | None = None,
        openrouter_api_keys: list[str] | None = None,
        timeout_override_s: float | None = None,
        deadline_monotonic: float | None = None,
        handoff_context: str | None = None,
        on_model_switch: ModelSwitchCallback | None = None,
    ) -> tuple[TModel, str]:
        """Generate a structured JSON response validated by Pydantic v2 (with JSON repair + multi-model fallback)."""
        response, model_used, _ = await self._invoke_raw(
            contents=contents,
            config=config,
            role=role,
            system_instruction=system_instruction,
            thinking_level=thinking_level,
            response_schema=response_schema,
            max_output_tokens=max_output_tokens,
            api_keys=api_keys,
            paid_api_key=paid_api_key,
            openrouter_api_keys=openrouter_api_keys,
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
            raise ValueError(f"Empty response returned by {model_used} for {response_schema.__name__}")

        cleaned = _strip_json_fences(raw_text)
        try:
            return response_schema.model_validate_json(cleaned), model_used
        except Exception as parse_err:
            if deadline_monotonic is not None and (deadline_monotonic - time.monotonic()) <= 7.0:
                raise GeminiBudgetExceededError(
                    f"Insufficient time budget to repair JSON for {response_schema.__name__}"
                ) from parse_err

            truncated_by_max_tokens = _is_max_tokens_finish_reason(response)
            if not truncated_by_max_tokens:
                logger.warning("JSON repair required for %s (%s)", response_schema.__name__, parse_err)
                repair_prompt = (
                    "Fix and strictly reformat the following JSON so that it conforms to the expected schema. "
                    "Do not alter any factual values and return only valid JSON.\n\n"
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
                        paid_api_key=paid_api_key,
                        openrouter_api_keys=openrouter_api_keys,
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
                            f"Time budget reached during JSON repair for {response_schema.__name__}"
                        ) from repair_err
                    logger.warning(
                        "JSON repair failed (%s) -> regenerating directly on fallback model %s",
                        repair_err,
                        config.fallback_model,
                    )
            else:
                if deadline_monotonic is not None and (deadline_monotonic - time.monotonic()) <= 8.0:
                    raise GeminiBudgetExceededError(
                        f"Time budget reached after MAX_TOKENS truncation for {response_schema.__name__}"
                    ) from parse_err
                logger.warning(
                    "JSON output truncated by MAX_TOKENS for %s on %s -> skipping flash-lite repair and regenerating with higher max_output_tokens",
                    response_schema.__name__,
                    model_used,
                )

            # Regeneration fallback (bump max_output_tokens directly when output was truncated by MAX_TOKENS)
            regen_max_tokens = (
                min(32768, max(24576, (max_output_tokens or 16384) * 2))
                if truncated_by_max_tokens
                else max_output_tokens
            )
            fallback_cfg = config.model_copy(update={"reasoning_model": config.fallback_model})
            fb_resp, fb_model, _ = await self._invoke_raw(
                contents=contents,
                config=fallback_cfg,
                role="reasoning",
                system_instruction=system_instruction,
                thinking_level="low",
                response_schema=response_schema,
                max_output_tokens=regen_max_tokens,
                api_keys=api_keys,
                paid_api_key=paid_api_key,
                openrouter_api_keys=openrouter_api_keys,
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
        paid_api_key: str | None = None,
        openrouter_api_keys: list[str] | None = None,
        timeout_override_s: float | None = None,
        deadline_monotonic: float | None = None,
        handoff_context: str | None = None,
        on_model_switch: ModelSwitchCallback | None = None,
    ) -> GeminiCallResult:
        """Asynchronous tool-calling loop strictly bounded by `deadline_monotonic`."""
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
                                        "TIME BUDGET ALMOST EXHAUSTED: do not call any more tools. "
                                        "Conclude immediately with the final strict JSON object (`funnel_zones`, `candidates`)."
                                    )
                                )
                            ],
                        )
                    )

            round_thinking: ThinkingLevel | None = "low" if force_conclude else thinking_level
            try:
                response, model_used, thinking_used = await self._invoke_raw(
                    contents=conversation,
                    config=config,
                    role="reasoning",
                    system_instruction=system_instruction,
                    thinking_level=round_thinking,
                    tools=active_tools,
                    max_output_tokens=max_output_tokens,
                    api_keys=api_keys,
                    paid_api_key=paid_api_key,
                    openrouter_api_keys=openrouter_api_keys,
                    timeout_override_s=timeout_override_s,
                    deadline_monotonic=deadline_monotonic,
                    handoff_context=handoff_context,
                    on_model_switch=on_model_switch,
                )
            except GeminiExhaustedError as tool_empty_exc:
                # If tools already ran (>= 1 round) and tool-calling hit empty/MALFORMED_FUNCTION_CALL
                # across the chain, run ONE clean tool-free concluding turn so collected evidence isn't lost!
                if _round >= 1 and active_tools and "empty response" in str(tool_empty_exc).lower():
                    logger.warning(
                        "Tool-calling returned empty responses after round %d -> concluding cleanly without tools.",
                        _round,
                    )
                    conversation.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text=(
                                        "Tool calls are now disabled. Synthesize all tool results already collected "
                                        "above and output the final strict JSON object (`funnel_zones`, `candidates`)."
                                    )
                                )
                            ],
                        )
                    )
                    response, model_used, thinking_used = await self._invoke_raw(
                        contents=conversation,
                        config=config,
                        role="reasoning",
                        system_instruction=system_instruction,
                        thinking_level="low",
                        tools=None,
                        max_output_tokens=max_output_tokens,
                        api_keys=api_keys,
                        paid_api_key=paid_api_key,
                        openrouter_api_keys=openrouter_api_keys,
                        timeout_override_s=timeout_override_s,
                        deadline_monotonic=deadline_monotonic,
                        handoff_context=handoff_context,
                        on_model_switch=on_model_switch,
                    )
                else:
                    raise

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

            async def _execute_one_tool(call: Any) -> types.Part:
                tool_name = getattr(call, "name", "")
                rem_tool = (deadline_monotonic - time.monotonic()) if deadline_monotonic is not None else None
                if rem_tool is not None and rem_tool <= 10.0:
                    return types.Part.from_function_response(
                        name=tool_name,
                        response={"result": {"skipped": "time_budget_reached_conclude_now"}},
                    )
                raw_args = getattr(call, "args", None) or {}
                tool_args = dict(raw_args) if isinstance(raw_args, dict) else {}
                tool_timeout = min(14.0, max(3.0, rem_tool - 8.0)) if rem_tool is not None else 20.0
                try:
                    result = await asyncio.wait_for(tool_executor(tool_name, tool_args), timeout=tool_timeout)
                except asyncio.CancelledError:
                    raise
                except asyncio.TimeoutError:
                    result = {"error": f"Tool {tool_name} interrupted after {tool_timeout:.0f}s to stay within time budget."}
                except Exception as tool_exc:
                    result = {"error": str(tool_exc)}

                serialized_tool = json.dumps(result, default=str)
                if len(serialized_tool) > 16000:
                    payload_res: Any = {
                        "truncated": True,
                        "summary_json": serialized_tool[:15500] + "... [truncated for tool-calling stability]",
                    }
                else:
                    payload_res = json.loads(serialized_tool)

                return types.Part.from_function_response(
                    name=tool_name,
                    response={"result": payload_res},
                )

            if len(function_calls) > 1:
                response_parts: list[types.Part] = list(
                    await asyncio.gather(*(_execute_one_tool(call) for call in function_calls))
                )
            else:
                response_parts = [await _execute_one_tool(function_calls[0])]

            conversation.append(types.Content(role="user", parts=response_parts))

        return GeminiCallResult(
            text="",
            model_used=model_used,
            thinking_level_used=thinking_used,
            grounding_urls=grounding_urls,
        )


def _format_key_suffix(key: str) -> str:
    """Return ONLY the last 4 characters of a key (e.g. '••••x9Kp') — never log or echo secrets."""
    cleaned = key.strip()
    if len(cleaned) <= 4:
        return "••••"
    return f"••••{cleaned[-4:]}"


async def test_api_keys_pool(
    *,
    settings: Settings,
    ui_gemini_keys: list[str] | None = None,
    ui_paid_gemini_key: str | None = None,
    ui_openrouter_keys: list[str] | None = None,
    model: str = "gemini-helium",
    include_env_keys: bool = True,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """
    Concurrently probe all configured Gemini Free, Gemini Paid Tier 1, and OpenRouter keys.
    Returns exact rotation indices (#1..#N), last-4-char suffixes, live statuses (`ok`,
    `limit_zero`, `quota_429`, `overloaded_503`, `invalid_key`, `error`), latency, and any
    shared Google Cloud project numbers detected across keys.
    """
    from backend.schemas.models import KeyTestItem, KeyTestResponse

    probe_model = (model or "gemini-helium").strip()
    if is_openrouter_model(probe_model):
        probe_model = "gemini-helium"

    # Build deduplicated Gemini Free key list in the EXACT same order as `_try_resolve_gemini_pool`
    gemini_entries: list[tuple[int, str, str]] = []  # (1-based index, source, raw_key)
    seen_gem: set[str] = set()
    for k in parse_api_key_list(ui_gemini_keys, placeholder="your_gemini_api_key_here"):
        if k not in seen_gem:
            seen_gem.add(k)
            gemini_entries.append((len(gemini_entries) + 1, "ui", k))
    if include_env_keys:
        for k in settings.all_gemini_api_keys:
            if k not in seen_gem:
                seen_gem.add(k)
                gemini_entries.append((len(gemini_entries) + 1, "env", k))

    paid_entry: tuple[str, str] | None = None  # (source, raw_key)
    ui_paid_clean = (ui_paid_gemini_key or "").strip()
    if ui_paid_clean and ui_paid_clean != "your_gemini_paid_api_key_here":
        paid_entry = ("ui", ui_paid_clean)
    elif include_env_keys and settings.paid_gemini_api_key:
        paid_entry = ("env", settings.paid_gemini_api_key)

    or_entries: list[tuple[int, str, str]] = []
    seen_or: set[str] = set()
    for k in parse_api_key_list(ui_openrouter_keys, placeholder="your_openrouter_api_key_here"):
        if k not in seen_or:
            seen_or.add(k)
            or_entries.append((len(or_entries) + 1, "ui", k))
    if include_env_keys:
        for k in settings.all_openrouter_api_keys:
            if k not in seen_or:
                seen_or.add(k)
                or_entries.append((len(or_entries) + 1, "env", k))

    sem = asyncio.Semaphore(12)
    clamped_thinking = clamp_thinking_level(probe_model, "minimal")
    probe_cfg_kwargs: dict[str, Any] = {"max_output_tokens": 32 if clamped_thinking else 16}
    if clamped_thinking is not None:
        probe_cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=clamped_thinking)
    probe_cfg = types.GenerateContentConfig(**probe_cfg_kwargs)

    async def _probe_gemini(
        idx: int,
        provider_tag: str,
        source: str,
        raw_key: str,
    ) -> KeyTestItem:
        suffix = _format_key_suffix(raw_key)
        t0 = time.monotonic()
        async with sem:
            try:
                cli = genai.Client(
                    api_key=raw_key,
                    http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
                )
                await asyncio.wait_for(
                    cli.aio.models.generate_content(
                        model=probe_model,
                        contents="Reply ONLY OK.",
                        config=probe_cfg,
                    ),
                    timeout=timeout_s,
                )
                ms = int(round((time.monotonic() - t0) * 1000.0))
                return KeyTestItem(
                    index=idx,
                    provider=provider_tag,  # type: ignore[arg-type]
                    source=source,  # type: ignore[arg-type]
                    key_suffix=suffix,
                    status="ok",
                    http_status=200,
                    latency_ms=ms,
                    detail=f"Active ({probe_model})",
                )
            except Exception as exc:
                ms = int(round((time.monotonic() - t0) * 1000.0))
                msg = str(exc)
                msg_lower = msg.lower()
                http_code = _extract_http_status(exc)
                proj_m = re.search(r"project_number:(\d+)", msg) or re.search(r"projects/(\d+)", msg)
                loc_m = re.search(r"quota_location['\"\s:=]+([a-z0-9\-]+)", msg, re.IGNORECASE)
                metric_m = re.search(r"quota_limit['\"\s:=]+([A-Za-z0-9_]+)", msg)
                proj_num = proj_m.group(1) if proj_m else None
                q_loc = loc_m.group(1) if loc_m else None
                q_metric = metric_m.group(1) if metric_m else None

                if http_code == 429 or "resource_exhausted" in msg_lower:
                    if _is_project_zero_quota_error(exc):
                        parts = ["Project limit=0"]
                        if q_loc:
                            parts.append(q_loc)
                        if q_metric:
                            parts.append(q_metric)
                        return KeyTestItem(
                            index=idx,
                            provider=provider_tag,  # type: ignore[arg-type]
                            source=source,  # type: ignore[arg-type]
                            key_suffix=suffix,
                            status="limit_zero",
                            http_status=429,
                            latency_ms=ms,
                            detail=" · ".join(parts),
                            project_number=proj_num,
                            quota_location=q_loc,
                        )
                    daily_tag = "Daily quota (RPD) reached" if _is_daily_quota_error(exc) else "Rate limit (RPM/TPM)"
                    return KeyTestItem(
                        index=idx,
                        provider=provider_tag,  # type: ignore[arg-type]
                        source=source,  # type: ignore[arg-type]
                        key_suffix=suffix,
                        status="quota_429",
                        http_status=429,
                        latency_ms=ms,
                        detail=daily_tag + (f" · {q_loc}" if q_loc else ""),
                        project_number=proj_num,
                        quota_location=q_loc,
                    )

                if http_code in (500, 502, 503, 504) or "unavailable" in msg_lower or "overloaded" in msg_lower:
                    return KeyTestItem(
                        index=idx,
                        provider=provider_tag,  # type: ignore[arg-type]
                        source=source,  # type: ignore[arg-type]
                        key_suffix=suffix,
                        status="overloaded_503",
                        http_status=http_code or 503,
                        latency_ms=ms,
                        detail=f"Key active · temporary server overload ({http_code or 503})",
                        project_number=proj_num,
                        quota_location=q_loc,
                    )

                if http_code in (400, 401, 403) and any(
                    tok in msg_lower for tok in ("api key", "invalid", "unauthenticated", "permission", "expired", "revoked")
                ):
                    return KeyTestItem(
                        index=idx,
                        provider=provider_tag,  # type: ignore[arg-type]
                        source=source,  # type: ignore[arg-type]
                        key_suffix=suffix,
                        status="invalid_key",
                        http_status=http_code,
                        latency_ms=ms,
                        detail=f"Invalid or revoked API key (HTTP {http_code})",
                        project_number=proj_num,
                        quota_location=q_loc,
                    )

                return KeyTestItem(
                    index=idx,
                    provider=provider_tag,  # type: ignore[arg-type]
                    source=source,  # type: ignore[arg-type]
                    key_suffix=suffix,
                    status="error",
                    http_status=http_code,
                    latency_ms=ms,
                    detail=f"{type(exc).__name__}: {msg[:110]}",
                    project_number=proj_num,
                    quota_location=q_loc,
                )

    async def _probe_openrouter(idx: int, source: str, raw_key: str) -> KeyTestItem:
        suffix = _format_key_suffix(raw_key)
        t0 = time.monotonic()
        async with sem:
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0)) as client:
                    resp = await client.get(
                        "https://openrouter.ai/api/v1/auth/key",
                        headers={"Authorization": f"Bearer {raw_key}"},
                    )
                ms = int(round((time.monotonic() - t0) * 1000.0))
                if resp.status_code == 200:
                    data = (resp.json() or {}).get("data") or {}
                    limit_rem = data.get("limit_remaining")
                    detail = (
                        f"Active (remaining: {limit_rem})"
                        if limit_rem is not None
                        else "Active (OpenRouter Vision)"
                    )
                    return KeyTestItem(
                        index=idx,
                        provider="openrouter",
                        source=source,  # type: ignore[arg-type]
                        key_suffix=suffix,
                        status="ok",
                        http_status=200,
                        latency_ms=ms,
                        detail=detail,
                    )
                if resp.status_code in (401, 403):
                    return KeyTestItem(
                        index=idx,
                        provider="openrouter",
                        source=source,  # type: ignore[arg-type]
                        key_suffix=suffix,
                        status="invalid_key",
                        http_status=resp.status_code,
                        latency_ms=ms,
                        detail=f"Invalid OpenRouter key (HTTP {resp.status_code})",
                    )
                if resp.status_code == 429:
                    return KeyTestItem(
                        index=idx,
                        provider="openrouter",
                        source=source,  # type: ignore[arg-type]
                        key_suffix=suffix,
                        status="quota_429",
                        http_status=429,
                        latency_ms=ms,
                        detail="Rate limit (HTTP 429)",
                    )
                return KeyTestItem(
                    index=idx,
                    provider="openrouter",
                    source=source,  # type: ignore[arg-type]
                    key_suffix=suffix,
                    status="error",
                    http_status=resp.status_code,
                    latency_ms=ms,
                    detail=f"HTTP {resp.status_code}",
                )
            except Exception as exc:
                ms = int(round((time.monotonic() - t0) * 1000.0))
                return KeyTestItem(
                    index=idx,
                    provider="openrouter",
                    source=source,  # type: ignore[arg-type]
                    key_suffix=suffix,
                    status="error",
                    http_status=None,
                    latency_ms=ms,
                    detail=f"{type(exc).__name__}: {str(exc)[:100]}",
                )

    tasks: list[Awaitable[KeyTestItem]] = [
        _probe_gemini(idx, "gemini_free", src, key) for idx, src, key in gemini_entries
    ]
    if paid_entry is not None:
        tasks.append(_probe_gemini(1, "gemini_paid", paid_entry[0], paid_entry[1]))
    for idx, src, key in or_entries:
        tasks.append(_probe_openrouter(idx, src, key))

    results: list[KeyTestItem] = list(await asyncio.gather(*tasks)) if tasks else []

    proj_groups: dict[str, list[int]] = {}
    for item in results:
        if item.provider == "gemini_free" and item.project_number:
            proj_groups.setdefault(item.project_number, []).append(item.index)
    shared_projects = {p: idxs for p, idxs in proj_groups.items() if len(idxs) > 1}

    active_count = sum(1 for r in results if r.status in ("ok", "overloaded_503"))
    limit_zero_count = sum(1 for r in results if r.status == "limit_zero")

    return KeyTestResponse(
        model_tested=probe_model,
        total_tested=len(results),
        active_count=active_count,
        limit_zero_count=limit_zero_count,
        shared_projects=shared_projects,
        results=results,
    ).model_dump(mode="json")
