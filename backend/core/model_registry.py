"""Registry of Gemini & OpenRouter AI models (Free / Paid / Custom) and their SDK constraints."""

from __future__ import annotations

from backend.core.config import Settings
from backend.core.openrouter_client import CURATED_OPENROUTER_VISION_MODELS, is_openrouter_model
from backend.schemas.models import ModelInfo, ModelsResponse, ThinkingLevel

_THINKING_ORDER: list[ThinkingLevel] = ["minimal", "low", "medium", "high", "xhigh"]

GEMINI_PREDEFINED_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="gemini-helium",
        display_name="Gemini Helium",
        tier="free",
        badge_label="Free",
        supports_thinking_level=True,
        allowed_thinking_levels=["minimal", "low", "medium", "high", "xhigh"],
        disallow_sampling_params=True,
        recommended_roles=["reasoning", "fast"],
        description="Primary multimodal reasoning model — Hydrogen successor (Free Tier $0, 40%+ fewer output tokens, minimal→xhigh thinking, no temperature/top_p).",
    ),
    ModelInfo(
        id="gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        tier="free",
        badge_label="Free",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high", "xhigh"],
        disallow_sampling_params=True,
        recommended_roles=["fallback", "reasoning"],
        description="1st automatic reasoning relay with an independent Free Tier quota (no temperature/top_p).",
    ),
    ModelInfo(
        id="gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        tier="free",
        badge_label="Free",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high"],
        disallow_sampling_params=False,
        recommended_roles=["fallback", "reasoning"],
        description="Fast, versatile model (2nd automatic relay if Helium & Hydrogen quotas are reached).",
    ),
    ModelInfo(
        id="gemini-3.6-flash",
        display_name="Gemini 3.6 Flash",
        tier="free",
        badge_label="Free",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high"],
        disallow_sampling_params=False,
        recommended_roles=["fallback", "reasoning"],
        description="Stable multimodal relay with an independent daily quota (Free Tier).",
    ),
    ModelInfo(
        id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        tier="free",
        badge_label="Free",
        supports_thinking_level=False,
        allowed_thinking_levels=[],
        disallow_sampling_params=False,
        recommended_roles=["fast"],
        description="Ultra-lightweight model for triage, formatting, and quick extractions.",
    ),
    ModelInfo(
        id="gemini-3.1-flash-lite",
        display_name="Gemini 3.1 Flash-Lite",
        tier="free",
        badge_label="Free",
        supports_thinking_level=False,
        allowed_thinking_levels=[],
        disallow_sampling_params=False,
        recommended_roles=["fast", "fallback"],
        description="Ultra-fast last-resort safety net with an independent quota (Free Tier).",
    ),
    ModelInfo(
        id="gemini-4-neon",
        display_name="Gemini 4 Neon",
        tier="paid",
        badge_label="Paid",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high", "xhigh"],
        disallow_sampling_params=False,
        recommended_roles=["reasoning"],
        description="High-precision Gemini 4 Frontier model (~$3/$15 per 1M tokens · dedicated Paid Tier 1, zero Free Tier 503 errors).",
    ),
    ModelInfo(
        id="gemini-4-carbon",
        display_name="Gemini 4 Carbon",
        tier="paid",
        badge_label="Paid",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high", "xhigh"],
        disallow_sampling_params=False,
        recommended_roles=["reasoning"],
        description="Deep analytical model (optional with a paid API key).",
    ),
]

PREDEFINED_MODELS: list[ModelInfo] = [*GEMINI_PREDEFINED_MODELS, *CURATED_OPENROUTER_VISION_MODELS]
_REGISTRY_BY_ID: dict[str, ModelInfo] = {m.id: m for m in PREDEFINED_MODELS}


def get_model_spec(model_id: str) -> ModelInfo:
    """Return known capabilities for a model, or a compatible fallback spec for a custom ID."""
    normalized = model_id.strip()
    if normalized in _REGISTRY_BY_ID:
        return _REGISTRY_BY_ID[normalized].model_copy(deep=True)

    if is_openrouter_model(normalized):
        is_free = normalized.endswith(":free") or normalized == "openrouter/free"
        return ModelInfo(
            id=normalized,
            display_name=normalized,
            tier="free" if is_free else "custom",
            badge_label="Free" if is_free else "Custom",
            provider="openrouter",
            supports_thinking_level=True,
            allowed_thinking_levels=["low", "medium", "high"],
            disallow_sampling_params=False,
            recommended_roles=["reasoning", "fallback"],
            description="Dynamically defined OpenRouter Vision model.",
        )

    lower = normalized.lower()
    is_helium_family = "helium" in lower
    is_no_sampling_family = is_helium_family or "hydrogen" in lower
    is_lite = "lite" in lower
    is_flash = "flash" in lower and not is_lite
    return ModelInfo(
        id=normalized,
        display_name=normalized,
        tier="custom",
        badge_label="Custom",
        provider="gemini",
        supports_thinking_level=not is_lite,
        allowed_thinking_levels=(
            []
            if is_lite
            else (
                ["minimal", "low", "medium", "high", "xhigh"]
                if is_helium_family
                else (["low", "medium", "high"] if is_flash else ["low", "medium", "high", "xhigh"])
            )
        ),
        disallow_sampling_params=is_no_sampling_family,
        recommended_roles=["reasoning"],
        description="Dynamically defined custom model ID.",
    )


def is_paid_only_gemini_model(model_id: str) -> bool:
    """Return True only for Gemini models restricted to the paid API (e.g. gemini-4-neon)."""
    spec = get_model_spec(model_id)
    return spec.provider == "gemini" and spec.tier == "paid"


def clamp_thinking_level(model_id: str, desired: ThinkingLevel | None) -> ThinkingLevel | None:
    """Clamp the requested thinking_level to the target model's actual capabilities."""
    if desired is None:
        return None
    spec = get_model_spec(model_id)
    if not spec.supports_thinking_level or not spec.allowed_thinking_levels:
        return None
    if desired in spec.allowed_thinking_levels:
        return desired

    # Step down progressively to the highest supported level
    desired_idx = _THINKING_ORDER.index(desired)
    for idx in range(desired_idx, -1, -1):
        candidate = _THINKING_ORDER[idx]
        if candidate in spec.allowed_thinking_levels:
            return candidate
    return spec.allowed_thinking_levels[0]


def elevate_thinking_level(base: ThinkingLevel, minimum: ThinkingLevel = "high") -> ThinkingLevel:
    """Ensure at least the minimum thinking level (e.g. 'high' for hypotheses/arbitration)."""
    return base if _THINKING_ORDER.index(base) >= _THINKING_ORDER.index(minimum) else minimum


def build_models_response(
    settings: Settings,
    extra_openrouter_models: list[ModelInfo] | None = None,
) -> ModelsResponse:
    """Build the GET /api/models payload with current active status (Gemini + OpenRouter)."""
    defaults = settings.resolve_model_config()
    active_ids = {defaults.reasoning_model, defaults.fast_model, defaults.fallback_model}

    models: list[ModelInfo] = []
    seen: set[str] = set()
    source_models: list[ModelInfo] = list(GEMINI_PREDEFINED_MODELS)
    if extra_openrouter_models:
        source_models.extend(extra_openrouter_models)
        # Ensure our key curated selections remain present if live discovery only returns a subset
        source_models.extend(CURATED_OPENROUTER_VISION_MODELS)
    else:
        source_models.extend(CURATED_OPENROUTER_VISION_MODELS)

    for base in source_models:
        if base.id in seen:
            continue
        item = base.model_copy(deep=True)
        item.is_active_reasoning = item.id == defaults.reasoning_model
        item.is_active_fast = item.id == defaults.fast_model
        item.is_active_fallback = item.id == defaults.fallback_model
        models.append(item)
        seen.add(item.id)

    for custom_id in active_ids:
        if custom_id and custom_id not in seen:
            item = get_model_spec(custom_id)
            item.is_active_reasoning = item.id == defaults.reasoning_model
            item.is_active_fast = item.id == defaults.fast_model
            item.is_active_fallback = item.id == defaults.fallback_model
            models.append(item)
            seen.add(custom_id)

    return ModelsResponse(models=models, defaults=defaults)
