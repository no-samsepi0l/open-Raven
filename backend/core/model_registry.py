"""Registre des modèles IA Gemini & OpenRouter (Gratuit / Payant / Personnalisé) et de leurs contraintes SDK."""

from __future__ import annotations

from backend.core.config import Settings
from backend.core.openrouter_client import CURATED_OPENROUTER_VISION_MODELS, is_openrouter_model
from backend.schemas.models import ModelInfo, ModelsResponse, ThinkingLevel

_THINKING_ORDER: list[ThinkingLevel] = ["low", "medium", "high", "xhigh"]

GEMINI_PREDEFINED_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        tier="free",
        badge_label="Gratuit",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high", "xhigh"],
        disallow_sampling_params=True,
        recommended_roles=["reasoning"],
        description="Modèle de raisonnement multimodal principal (Free Tier 0 €, sans temperature/top_p).",
    ),
    ModelInfo(
        id="gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        tier="free",
        badge_label="Gratuit",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high"],
        disallow_sampling_params=False,
        recommended_roles=["fallback", "reasoning"],
        description="Modèle rapide et polyvalent (1er relais automatique si quota Hydrogen atteint).",
    ),
    ModelInfo(
        id="gemini-3.6-flash",
        display_name="Gemini 3.6 Flash",
        tier="free",
        badge_label="Gratuit",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high"],
        disallow_sampling_params=False,
        recommended_roles=["fallback", "reasoning"],
        description="Relais multimodal stable avec quota journalier indépendant (Free Tier).",
    ),
    ModelInfo(
        id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        tier="free",
        badge_label="Gratuit",
        supports_thinking_level=False,
        allowed_thinking_levels=[],
        disallow_sampling_params=False,
        recommended_roles=["fast"],
        description="Modèle ultra-léger pour triage, formatage et extractions rapides.",
    ),
    ModelInfo(
        id="gemini-3.1-flash-lite",
        display_name="Gemini 3.1 Flash-Lite",
        tier="free",
        badge_label="Gratuit",
        supports_thinking_level=False,
        allowed_thinking_levels=[],
        disallow_sampling_params=False,
        recommended_roles=["fast", "fallback"],
        description="Dernier filet de sécurité ultra-rapide à quota indépendant (Free Tier).",
    ),
    ModelInfo(
        id="gemini-4-neon",
        display_name="Gemini 4 Neon",
        tier="paid",
        badge_label="Payant",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high", "xhigh"],
        disallow_sampling_params=False,
        recommended_roles=["reasoning"],
        description="Modèle Frontier Gemini 4 haute précision (~$3/$15 / 1M tokens · Tier 1 payant dédié, 0 erreur 503 Free Tier).",
    ),
    ModelInfo(
        id="gemini-4-carbon",
        display_name="Gemini 4 Carbon",
        tier="paid",
        badge_label="Payant",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high", "xhigh"],
        disallow_sampling_params=False,
        recommended_roles=["reasoning"],
        description="Modèle analytique approfondi (optionnel avec clé API payante).",
    ),
    ModelInfo(
        id="gemini-4-argon",
        display_name="Gemini 4 Argon",
        tier="paid",
        badge_label="Payant",
        supports_thinking_level=True,
        allowed_thinking_levels=["low", "medium", "high", "xhigh"],
        disallow_sampling_params=False,
        recommended_roles=["reasoning"],
        description="Modèle équilibré tier payant (optionnel avec clé API payante).",
    ),
]

PREDEFINED_MODELS: list[ModelInfo] = [*GEMINI_PREDEFINED_MODELS, *CURATED_OPENROUTER_VISION_MODELS]
_REGISTRY_BY_ID: dict[str, ModelInfo] = {m.id: m for m in PREDEFINED_MODELS}


def get_model_spec(model_id: str) -> ModelInfo:
    """Retourne les capacités connues d'un modèle, ou une fiche compatible pour un ID personnalisé."""
    normalized = model_id.strip()
    if normalized in _REGISTRY_BY_ID:
        return _REGISTRY_BY_ID[normalized].model_copy(deep=True)

    if is_openrouter_model(normalized):
        is_free = normalized.endswith(":free") or normalized == "openrouter/free"
        return ModelInfo(
            id=normalized,
            display_name=normalized,
            tier="free" if is_free else "custom",
            badge_label="Gratuit" if is_free else "Personnalisé",
            provider="openrouter",
            supports_thinking_level=True,
            allowed_thinking_levels=["low", "medium", "high"],
            disallow_sampling_params=False,
            recommended_roles=["reasoning", "fallback"],
            description="Modèle OpenRouter Vision défini dynamiquement.",
        )

    is_hydrogen_family = "hydrogen" in normalized.lower()
    is_lite = "lite" in normalized.lower()
    is_flash = "flash" in normalized.lower() and not is_lite
    return ModelInfo(
        id=normalized,
        display_name=normalized,
        tier="custom",
        badge_label="Personnalisé",
        provider="gemini",
        supports_thinking_level=not is_lite,
        allowed_thinking_levels=[] if is_lite else (["low", "medium", "high"] if is_flash else ["low", "medium", "high", "xhigh"]),
        disallow_sampling_params=is_hydrogen_family,
        recommended_roles=["reasoning"],
        description="ID de modèle personnalisé défini dynamiquement.",
    )


def is_paid_only_gemini_model(model_id: str) -> bool:
    """Retourne True uniquement pour les modèles Gemini réservés à l'API payante (ex. gemini-4-neon)."""
    spec = get_model_spec(model_id)
    return spec.provider == "gemini" and spec.tier == "paid"


def clamp_thinking_level(model_id: str, desired: ThinkingLevel | None) -> ThinkingLevel | None:
    """Adapte le thinking_level demandé aux capacités réelles du modèle cible."""
    if desired is None:
        return None
    spec = get_model_spec(model_id)
    if not spec.supports_thinking_level or not spec.allowed_thinking_levels:
        return None
    if desired in spec.allowed_thinking_levels:
        return desired

    # Rabaisse progressivement au niveau supérieur supporté
    desired_idx = _THINKING_ORDER.index(desired)
    for idx in range(desired_idx, -1, -1):
        candidate = _THINKING_ORDER[idx]
        if candidate in spec.allowed_thinking_levels:
            return candidate
    return spec.allowed_thinking_levels[0]


def elevate_thinking_level(base: ThinkingLevel, minimum: ThinkingLevel = "high") -> ThinkingLevel:
    """Garantit au moins le niveau minimum (ex. 'high' pour hypothèses/arbitrages)."""
    return base if _THINKING_ORDER.index(base) >= _THINKING_ORDER.index(minimum) else minimum


def build_models_response(
    settings: Settings,
    extra_openrouter_models: list[ModelInfo] | None = None,
) -> ModelsResponse:
    """Construit la charge utile de GET /api/models avec le statut actif courant (Gemini + OpenRouter)."""
    defaults = settings.resolve_model_config()
    active_ids = {defaults.reasoning_model, defaults.fast_model, defaults.fallback_model}

    models: list[ModelInfo] = []
    seen: set[str] = set()
    source_models: list[ModelInfo] = list(GEMINI_PREDEFINED_MODELS)
    if extra_openrouter_models:
        source_models.extend(extra_openrouter_models)
        # S'assure que nos sélections curatées clés restent présentes si le live n'en retourne qu'une partie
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
