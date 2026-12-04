"""Asynchronous OpenRouter client (OpenAI-compatible API) for free & paid multimodal Vision models."""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import BaseModel

from backend.schemas.models import ModelInfo, ThinkingLevel

logger = logging.getLogger(__name__)

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

OPENROUTER_DEFAULT_HEADERS = {
    "HTTP-Referer": "https://github.com/no-samsepi0l/open-Raven",
    "X-Title": "Open-Raven GEOINT",
}

# Curated multimodal vision model on OpenRouter (Nemotron 3.5 Super VL only)
CURATED_OPENROUTER_VISION_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="nvidia/nemotron-3.5-super-vl:free",
        display_name="Nemotron 3.5 Super VL (OpenRouter)",
        tier="free",
        badge_label="Free",
        provider="openrouter",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high"],
        disallow_sampling_params=False,
        recommended_roles=["reasoning", "fallback"],
        description="High-capacity NVIDIA multimodal vision model via OpenRouter ($0), falls back directly to the horizontal Gemini chain on timeout/unavailability.",
    ),
]

DEFAULT_OPENROUTER_FREE_FALLBACKS: tuple[str, ...] = (
    "nvidia/nemotron-3.5-super-vl:free",
)

_MODELS_CACHE_TTL_S = 900.0
_LIVE_MODELS_CACHE: tuple[float, list[ModelInfo]] | None = None
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def is_openrouter_model(model_id: str) -> bool:
    """Any `org/model` identifier (e.g. `google/gemma-4-31b-it:free`, `openrouter/free`) routes through OpenRouter."""
    return "/" in model_id.strip()


def clear_openrouter_models_cache() -> None:
    global _LIVE_MODELS_CACHE
    _LIVE_MODELS_CACHE = None


def get_cached_openrouter_vision_models() -> list[ModelInfo] | None:
    """Return cached OpenRouter Vision models (no network request)."""
    if _LIVE_MODELS_CACHE is None:
        return None
    if (time.monotonic() - _LIVE_MODELS_CACHE[0]) >= _MODELS_CACHE_TTL_S:
        return None
    return [m.model_copy(deep=True) for m in _LIVE_MODELS_CACHE[1]]


class OpenRouterAPIError(RuntimeError):
    """OpenRouter HTTP error exposing `.code` and `.retry_after` for the unified circuit breaker."""

    def __init__(self, message: str, *, code: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = code
        self.retry_after = retry_after


@dataclass
class OpenRouterToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class OpenRouterResponse:
    text: str
    tool_calls: list[OpenRouterToolCall]
    actual_model: str
    finish_reason: str | None = None
    raw_assistant_message: dict[str, Any] | None = None


def strip_think_tags(text: str) -> str:
    """Strip any <think>...</think> blocks emitted by reasoning models."""
    if not text:
        return ""
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    return cleaned


def convert_gemini_contents_to_messages(
    contents: Any,
    *,
    system_instruction: str | None = None,
) -> list[dict[str, Any]]:
    """
    Convert Gemini `contents` (`str`, `types.Part`, or multi-turn `types.Content` history
    with `function_call` / `function_response`) into OpenAI/OpenRouter `messages`.
    """
    messages: list[dict[str, Any]] = []
    if system_instruction and system_instruction.strip():
        messages.append({"role": "system", "content": system_instruction.strip()})

    items = contents if isinstance(contents, list) else [contents]
    pending_user_parts: list[dict[str, Any]] = []
    pending_user_has_image = False
    pending_call_ids_by_name: dict[str, list[str]] = {}
    call_seq = 0

    def _flush_pending_user() -> None:
        nonlocal pending_user_parts, pending_user_has_image
        if not pending_user_parts:
            return
        if not pending_user_has_image:
            messages.append({"role": "user", "content": "\n\n".join(p["text"] for p in pending_user_parts)})
        else:
            messages.append({"role": "user", "content": list(pending_user_parts)})
        pending_user_parts = []
        pending_user_has_image = False

    def _append_part_to_buffer(part_obj: Any, buf: list[dict[str, Any]]) -> bool:
        if isinstance(part_obj, str):
            if part_obj.strip():
                buf.append({"type": "text", "text": part_obj})
            return False
        inline = getattr(part_obj, "inline_data", None)
        if inline is not None and getattr(inline, "data", None):
            raw_bytes = inline.data
            b64 = raw_bytes if isinstance(raw_bytes, str) else base64.b64encode(bytes(raw_bytes)).decode("ascii")
            mime = getattr(inline, "mime_type", None) or "image/jpeg"
            buf.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            return True
        txt = getattr(part_obj, "text", None)
        if isinstance(txt, str) and txt.strip():
            buf.append({"type": "text", "text": txt})
        return False

    for item in items:
        # Multi-turn types.Content object (role + parts)
        content_parts = getattr(item, "parts", None)
        content_role = getattr(item, "role", None)
        if content_parts is not None and isinstance(content_role, str):
            _flush_pending_user()
            role_lower = content_role.lower()

            if role_lower in ("model", "assistant"):
                text_chunks: list[str] = []
                tool_calls_payload: list[dict[str, Any]] = []
                for p in content_parts:
                    if getattr(p, "thought", False):
                        continue
                    txt = getattr(p, "text", None)
                    if isinstance(txt, str) and txt.strip():
                        text_chunks.append(txt.strip())
                    fc = getattr(p, "function_call", None)
                    if fc is not None and getattr(fc, "name", None):
                        call_seq += 1
                        fn_name = str(fc.name)
                        tc_id = str(getattr(fc, "id", None) or f"call_{call_seq}")
                        raw_args = getattr(fc, "args", None) or {}
                        args_json = json.dumps(raw_args if isinstance(raw_args, dict) else {}, ensure_ascii=False, default=str)
                        tool_calls_payload.append(
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {"name": fn_name, "arguments": args_json},
                            }
                        )
                        pending_call_ids_by_name.setdefault(fn_name, []).append(tc_id)

                if text_chunks or tool_calls_payload:
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "\n".join(text_chunks) if text_chunks else None,
                    }
                    if tool_calls_payload:
                        assistant_msg["tool_calls"] = tool_calls_payload
                    messages.append(assistant_msg)
                continue

            # role == "user": may contain function_response (role="tool") and/or text/images
            turn_user_parts: list[dict[str, Any]] = []
            turn_has_img = False
            for p in content_parts:
                fr = getattr(p, "function_response", None)
                if fr is not None and getattr(fr, "name", None):
                    fn_name = str(fr.name)
                    queue = pending_call_ids_by_name.get(fn_name)
                    if queue:
                        tc_id = queue.pop(0)
                    else:
                        call_seq += 1
                        tc_id = f"call_{call_seq}"
                    resp_payload = getattr(fr, "response", None)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": fn_name,
                            "content": json.dumps(resp_payload, ensure_ascii=False, default=str),
                        }
                    )
                    continue
                if _append_part_to_buffer(p, turn_user_parts):
                    turn_has_img = True

            if turn_user_parts:
                if not turn_has_img:
                    messages.append({"role": "user", "content": "\n\n".join(p["text"] for p in turn_user_parts)})
                else:
                    messages.append({"role": "user", "content": turn_user_parts})
            continue

        if _append_part_to_buffer(item, pending_user_parts):
            pending_user_has_image = True

    _flush_pending_user()
    if not any(m.get("role") != "system" for m in messages):
        messages.append({"role": "user", "content": ""})
    return messages


def _gemini_schema_to_json_schema(schema_obj: Any) -> dict[str, Any]:
    """Recursively convert a `google.genai.types.Schema` into standard OpenAI/OpenRouter JSON Schema."""
    if isinstance(schema_obj, dict):
        return schema_obj
    out: dict[str, Any] = {}
    raw_type = getattr(schema_obj, "type", None)
    if raw_type is not None:
        t_str = getattr(raw_type, "value", str(raw_type)).split(".")[-1].lower()
        if t_str and t_str != "type_unspecified":
            out["type"] = t_str
    desc = getattr(schema_obj, "description", None)
    if isinstance(desc, str) and desc:
        out["description"] = desc
    enum_vals = getattr(schema_obj, "enum", None)
    if enum_vals:
        out["enum"] = list(enum_vals)
    props = getattr(schema_obj, "properties", None)
    if isinstance(props, dict) and props:
        out["properties"] = {k: _gemini_schema_to_json_schema(v) for k, v in props.items()}
    items = getattr(schema_obj, "items", None)
    if items is not None:
        out["items"] = _gemini_schema_to_json_schema(items)
    req = getattr(schema_obj, "required", None)
    if req:
        out["required"] = list(req)
    if "type" not in out:
        out["type"] = "object"
    if out.get("type") == "object" and "properties" not in out:
        out["properties"] = {}
    return out


def convert_gemini_tools_to_openai(tools: list[Any] | None) -> list[dict[str, Any]] | None:
    """Convert Gemini function declarations (`types.Tool`) into OpenAI/OpenRouter `tools` format."""
    if not tools:
        return None
    converted: list[dict[str, Any]] = []
    for tool_obj in tools:
        fn_decls = getattr(tool_obj, "function_declarations", None)
        if not fn_decls:
            continue
        for decl in fn_decls:
            name = getattr(decl, "name", None)
            if not name:
                continue
            description = getattr(decl, "description", "") or ""
            params = getattr(decl, "parameters_json_schema", None)
            if not isinstance(params, dict):
                raw_params = getattr(decl, "parameters", None)
                params = _gemini_schema_to_json_schema(raw_params) if raw_params is not None else {"type": "object", "properties": {}}
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(name),
                        "description": str(description),
                        "parameters": params,
                    },
                }
            )
    return converted or None


def _strip_schema_metadata(
    obj: Any,
    *,
    drop_keys: frozenset[str],
    is_key_map: bool = False,
) -> Any:
    """Recursively strip verbose JSON Schema metadata without dropping schema property or definition names."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if not is_key_map and k in drop_keys:
                continue
            child_is_key_map = (not is_key_map) and k in ("properties", "$defs", "definitions")
            cleaned[k] = _strip_schema_metadata(v, drop_keys=drop_keys, is_key_map=child_is_key_map)
        return cleaned
    if isinstance(obj, list):
        return [_strip_schema_metadata(item, drop_keys=drop_keys, is_key_map=False) for item in obj]
    return obj


def _compact_json_schema(schema: dict[str, Any], max_chars: int = 12000) -> str:
    """
    Serialize a Pydantic JSON Schema compactly, recursively stripping verbose `"description"` / `"title"`
    metadata only when the serialized JSON exceeds `max_chars` so valid JSON structure is always preserved.
    """
    serialized = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) <= max_chars:
        return serialized

    stripped = _strip_schema_metadata(schema, drop_keys=frozenset({"description", "title"}))
    serialized = json.dumps(stripped, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) <= max_chars:
        return serialized

    minimal = _strip_schema_metadata(
        stripped,
        drop_keys=frozenset({"examples", "default", "minimum", "maximum", "minLength", "maxLength"}),
    )
    return json.dumps(minimal, ensure_ascii=False, separators=(",", ":"))


def build_schema_instruction_block(response_schema: type[BaseModel]) -> str:
    """Produce a compact JSON schema instruction derived from the Pydantic model to maximize cross-model reliability."""
    schema_json = _compact_json_schema(response_schema.model_json_schema())
    return (
        "\n\n=== STRICTLY REQUIRED JSON OUTPUT FORMAT ===\n"
        "Respond ONLY with a valid JSON object (no surrounding text, no markdown fences) "
        f"strictly conforming to this JSON schema ({response_schema.__name__}):\n"
        f"{schema_json}\n"
    )


def _extract_error_message(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                meta = err.get("metadata")
                raw = meta.get("raw") if isinstance(meta, dict) else None
                msg = str(err.get("message") or resp.text[:240])
                return f"{msg} ({raw})" if raw else msg
            if isinstance(err, str):
                return err
    except Exception:
        pass
    return resp.text[:280] or f"HTTP {resp.status_code}"


def _parse_retry_after_header(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw.strip())
        return max(1.0, min(120.0, val))
    except ValueError:
        return None


def _parse_chat_completion(data: dict[str, Any], requested_model: str) -> OpenRouterResponse:
    actual_model = str(data.get("model") or requested_model)
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return OpenRouterResponse(text="", tool_calls=[], actual_model=actual_model)

    choice0 = choices[0]
    finish_reason = choice0.get("finish_reason")
    msg = choice0.get("message") or {}

    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        text_chunks = [
            str(part.get("text") or "")
            for part in raw_content
            if isinstance(part, dict) and part.get("type") in ("text", "output_text")
        ]
        text = "\n".join(c for c in text_chunks if c).strip()
    else:
        text = str(raw_content or "").strip()

    text = strip_think_tags(text)

    tool_calls: list[OpenRouterToolCall] = []
    for idx, tc in enumerate(msg.get("tool_calls") or []):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        fn_name = str(fn.get("name") or "").strip()
        if not fn_name:
            continue
        raw_args = fn.get("arguments")
        parsed_args: dict[str, Any] = {}
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, dict):
                    parsed_args = loaded
            except Exception:
                parsed_args = {}
        tc_id = str(tc.get("id") or f"call_{idx}")
        tool_calls.append(OpenRouterToolCall(id=tc_id, name=fn_name, args=parsed_args))

    return OpenRouterResponse(
        text=text,
        tool_calls=tool_calls,
        actual_model=actual_model,
        finish_reason=str(finish_reason) if finish_reason is not None else None,
        raw_assistant_message=msg if isinstance(msg, dict) else None,
    )


async def call_openrouter_chat(
    *,
    api_key: str,
    model_id: str,
    messages: list[dict[str, Any]],
    response_schema: type[BaseModel] | None = None,
    tools: list[dict[str, Any]] | None = None,
    thinking_level: ThinkingLevel | None = None,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    timeout_s: float = 45.0,
    http_client: httpx.AsyncClient | None = None,
) -> OpenRouterResponse:
    """
    Execute a multimodal OpenRouter Chat Completions request with automatic parameter adaptation
    (`reasoning`, `response_format`, `tools`) based on upstream provider capabilities.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **OPENROUTER_DEFAULT_HEADERS,
    }

    # Inject the JSON schema contract into messages when structured output is requested
    effective_messages = [dict(m) for m in messages]
    if response_schema is not None:
        schema_block = build_schema_instruction_block(response_schema)
        if effective_messages and effective_messages[0].get("role") == "system":
            effective_messages[0]["content"] = str(effective_messages[0].get("content") or "") + schema_block
        else:
            effective_messages.insert(0, {"role": "system", "content": schema_block.strip()})

    use_reasoning = thinking_level is not None and model_id != "openrouter/free"
    use_json_format = response_schema is not None and not tools
    use_tools = bool(tools)

    async def _send(client: httpx.AsyncClient) -> OpenRouterResponse:
        nonlocal use_reasoning, use_json_format, use_tools

        for _compat_attempt in range(3):
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": effective_messages,
            }
            if max_output_tokens is not None:
                payload["max_tokens"] = min(16384, max(64, int(max_output_tokens)))
            if temperature is not None:
                payload["temperature"] = float(temperature)
            if use_reasoning and thinking_level is not None:
                # On OpenRouter :free models (e.g. Nemotron 3.5 Super VL), cap effort at "medium"
                # to prevent silent >45s reasoning loops that trigger systematic timeouts.
                if model_id.endswith(":free"):
                    effort = "low" if thinking_level == "low" else "medium"
                else:
                    effort = "high" if thinking_level == "xhigh" else thinking_level
                payload["reasoning"] = {"effort": effort}
            if use_json_format:
                payload["response_format"] = {"type": "json_object"}
            if use_tools and tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"

            resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and data.get("error"):
                    err_obj = data["error"]
                    err_code = err_obj.get("code") if isinstance(err_obj, dict) else 503
                    err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                    raise OpenRouterAPIError(
                        f"OpenRouter error ({model_id}): {err_msg}",
                        code=int(err_code) if str(err_code).isdigit() else 503,
                    )
                return _parse_chat_completion(data, model_id)

            err_msg = _extract_error_message(resp)
            err_lower = err_msg.lower()

            # Transparent fallback if a specific :free model rejects `reasoning`, `response_format`, or `tools`
            if resp.status_code == 400:
                changed = False
                if use_reasoning and ("reasoning" in err_lower or "effort" in err_lower):
                    use_reasoning = False
                    changed = True
                if use_json_format and ("response_format" in err_lower or "json_object" in err_lower or "json" in err_lower):
                    use_json_format = False
                    changed = True
                if use_tools and ("tool" in err_lower or "function" in err_lower):
                    use_tools = False
                    changed = True
                if changed:
                    logger.info(
                        "OpenRouter %s rejected an optional parameter (%s) -> retrying with adapted payload",
                        model_id,
                        err_msg[:120],
                    )
                    continue

            if resp.status_code == 404 and use_tools and "tool" in err_lower:
                use_tools = False
                logger.info("OpenRouter %s lacks tool-calling endpoint -> retrying in text mode", model_id)
                continue

            raise OpenRouterAPIError(
                f"OpenRouter HTTP {resp.status_code} ({model_id}): {err_msg}",
                code=resp.status_code,
                retry_after=_parse_retry_after_header(resp),
            )

        raise OpenRouterAPIError(f"OpenRouter compatibility failure ({model_id})", code=400)

    if http_client is not None:
        return await _send(http_client)

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0)) as client:
        return await _send(client)


def _rank_live_openrouter_vision_model(raw: dict[str, Any], is_free: bool) -> tuple[int, int, int, str]:
    mid = str(raw.get("id") or "").lower()
    params = set(raw.get("supported_parameters") or [])
    has_reasoning = "reasoning" in params or "include_reasoning" in params
    has_tools = "tools" in params
    ctx_len = int(raw.get("context_length") or 0)

    # Prioritize flagship vision + reasoning models
    family_bonus = 0
    if mid == "openrouter/free":
        family_bonus = 95
    elif any(k in mid for k in ("nemotron", "gemma-4", "qwen3.8", "qwen3-vl", "qwen2.5-vl-72b", "llama-4-maverick")):
        family_bonus = 90
    elif any(k in mid for k in ("gemini-2.5-pro", "gemini-3", "gemini-4", "claude-sonnet-4", "claude-opus", "gpt-4o", "o3", "o4")):
        family_bonus = 85
    elif any(k in mid for k in ("qwen", "pixtral", "mistral", "llama-4", "gemma")):
        family_bonus = 60

    score = family_bonus + (25 if has_reasoning else 0) + (15 if has_tools else 0) + min(20, ctx_len // 32000)
    return (0 if is_free else 1, -score, -ctx_len, mid)


async def fetch_openrouter_vision_models(
    *,
    force_refresh: bool = False,
    limit: int = 32,
    http_client: httpx.AsyncClient | None = None,
) -> list[ModelInfo]:
    """
    Fetch live multimodal (image -> text) models available on OpenRouter
    via GET https://openrouter.ai/api/v1/models (15-min cache + fallback to curated list).
    """
    global _LIVE_MODELS_CACHE
    now = time.monotonic()
    if not force_refresh and _LIVE_MODELS_CACHE is not None and (now - _LIVE_MODELS_CACHE[0]) < _MODELS_CACHE_TTL_S:
        return [m.model_copy(deep=True) for m in _LIVE_MODELS_CACHE[1][:limit]]

    try:
        if http_client is not None:
            resp = await http_client.get(OPENROUTER_MODELS_URL, headers=OPENROUTER_DEFAULT_HEADERS)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0)) as client:
                resp = await client.get(OPENROUTER_MODELS_URL, headers=OPENROUTER_DEFAULT_HEADERS)

        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")

        raw_list = (resp.json() or {}).get("data") or []
        vision_candidates: list[tuple[tuple[int, int, int, str], ModelInfo]] = []
        seen_ids: set[str] = set()

        for raw in raw_list:
            if not isinstance(raw, dict):
                continue
            mid = str(raw.get("id") or "").strip()
            if not mid or mid in seen_ids:
                continue

            arch = raw.get("architecture") or {}
            in_mods = [str(m).lower() for m in (arch.get("input_modalities") or [])]
            modality_str = str(arch.get("modality") or "").lower()
            is_vision = ("image" in in_mods) or ("image" in modality_str) or mid == "openrouter/free"
            if not is_vision:
                continue

            pricing = raw.get("pricing") or {}
            try:
                p_in = float(pricing.get("prompt") or 0)
                p_out = float(pricing.get("completion") or 0)
            except (TypeError, ValueError):
                p_in, p_out = 1.0, 1.0

            is_free = mid.endswith(":free") or mid == "openrouter/free" or (p_in == 0.0 and p_out == 0.0)
            params = set(raw.get("supported_parameters") or [])
            supports_reasoning = "reasoning" in params or "include_reasoning" in params or mid == "openrouter/free"
            has_tools = "tools" in params
            ctx_k = int((raw.get("context_length") or 0) // 1000)

            name = str(raw.get("name") or mid).strip()
            if len(name) > 54:
                name = name[:51].rstrip() + "..."

            tags: list[str] = []
            if is_free:
                tags.append("$0")
            else:
                tags.append(f"${p_in * 1_000_000:.2f}/M in")
            if supports_reasoning:
                tags.append("Thinking")
            if has_tools:
                tags.append("Tools")
            if ctx_k > 0:
                tags.append(f"{ctx_k}k ctx")

            info = ModelInfo(
                id=mid,
                display_name=name,
                tier="free" if is_free else "paid",
                badge_label="Free" if is_free else "Paid",
                provider="openrouter",
                supports_thinking_level=supports_reasoning,
                allowed_thinking_levels=["low", "medium", "high"] if supports_reasoning else [],
                disallow_sampling_params=False,
                recommended_roles=["reasoning", "fallback"],
                description=f"OpenRouter Vision ({' · '.join(tags)}).",
            )
            seen_ids.add(mid)
            vision_candidates.append((_rank_live_openrouter_vision_model(raw, is_free), info))

        if vision_candidates:
            vision_candidates.sort(key=lambda pair: pair[0])
            free_list = [info for key, info in vision_candidates if key[0] == 0][:18]
            paid_list = [info for key, info in vision_candidates if key[0] == 1][:12]
            merged = free_list + paid_list
            # Ensure openrouter/free is always present as a dynamic fallback
            if not any(m.id == "openrouter/free" for m in merged):
                auto_spec = next((m for m in CURATED_OPENROUTER_VISION_MODELS if m.id == "openrouter/free"), None)
                if auto_spec is not None:
                    merged.insert(min(3, len(merged)), auto_spec.model_copy(deep=True))
            _LIVE_MODELS_CACHE = (now, merged)
            return [m.model_copy(deep=True) for m in merged[:limit]]
    except Exception as exc:
        logger.debug("Live OpenRouter catalog unavailable (%s) — falling back to curated selection", exc)

    return [m.model_copy(deep=True) for m in CURATED_OPENROUTER_VISION_MODELS[:limit]]
