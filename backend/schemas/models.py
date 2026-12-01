"""Schémas Pydantic v2 pour les modèles IA, la configuration dynamique et les providers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ThinkingLevel = Literal["low", "medium", "high", "xhigh"]
ModelTier = Literal["free", "paid", "custom"]
ModelRole = Literal["reasoning", "fast", "fallback"]
ModelProvider = Literal["gemini", "openrouter"]


class ModelInfo(BaseModel):
    """Métadonnées d'un modèle Gemini ou OpenRouter exposé par GET /api/models."""

    id: str
    display_name: str
    tier: ModelTier
    badge_label: Literal["Gratuit", "Payant", "Personnalisé"]
    provider: ModelProvider = "gemini"
    supports_thinking_level: bool
    allowed_thinking_levels: list[ThinkingLevel] = Field(default_factory=list)
    disallow_sampling_params: bool = False
    recommended_roles: list[ModelRole] = Field(default_factory=list)
    is_active_reasoning: bool = False
    is_active_fast: bool = False
    is_active_fallback: bool = False
    description: str = ""


class ModelConfigOverride(BaseModel):
    """Surcharge dynamique passée à POST /api/investigate sans redémarrer le serveur."""

    reasoning_model: str | None = Field(default=None, min_length=1, max_length=128)
    fast_model: str | None = Field(default=None, min_length=1, max_length=128)
    fallback_model: str | None = Field(default=None, min_length=1, max_length=128)
    thinking_level: ThinkingLevel | None = None
    max_cycles: int | None = Field(default=None, ge=1, le=3)
    enable_search_grounding: bool | None = None
    time_budget_seconds: int | None = Field(default=None, ge=15, le=900)
    api_keys: list[str] | None = Field(
        default=None,
        description="Pool optionnel de clés API Gemini Free Tier (jamais persisté dans l'état ni les exports).",
    )
    use_paid_api: bool | None = Field(
        default=None,
        description="Active le routage Tier 1 sur la clé API Gemini payante (ex. gemini-4-neon ou hydrogen payant).",
    )
    paid_api_key: str | None = Field(
        default=None,
        description="Clé API Gemini payante dédiée (jamais persistée dans l'état ni les exports).",
    )
    openrouter_api_keys: list[str] | None = Field(
        default=None,
        description="Pool optionnel de clés API OpenRouter (jamais persisté dans l'état ni les exports).",
    )


class ResolvedModelConfig(BaseModel):
    """Configuration effective résolue pour une enquête donnée (sans aucun secret API)."""

    reasoning_model: str
    fast_model: str
    fallback_model: str
    thinking_level: ThinkingLevel = "medium"
    max_cycles: int = Field(default=2, ge=1, le=3)
    max_candidates: int = Field(default=3, ge=1, le=5)
    enable_search_grounding: bool = False
    use_paid_api: bool = False
    time_budget_seconds: int | None = Field(default=None, ge=15, le=900)


class DrilldownRequest(BaseModel):
    """Requête interactive de fin de cycle : continuer dans la zone OU refaire le cycle en excluant les faux résultats."""

    mode: Literal["continue_zone", "retry_exclude"] = Field(
        default="continue_zone",
        description="'continue_zone' affine dans la zone retenue ; 'retry_exclude' exclut les faux résultats et relance.",
    )
    target_stage: Literal["city", "district", "street"] = Field(
        default="district",
        description="Palier cible : 'city', 'district' (quartier) ou 'street' (rue/adresse exacte).",
    )
    focus_label: str | None = Field(default=None, max_length=200)
    focus_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    focus_lng: float | None = Field(default=None, ge=-180.0, le=180.0)
    focus_radius_m: float = Field(default=2500.0, ge=50.0, le=50000.0)
    exclude_current_candidates: bool = Field(
        default=False,
        description="Si True, ajoute les candidats du dernier cycle à la liste noire d'exclusion.",
    )
    thinking_level: ThinkingLevel = "high"
    time_budget_seconds: int | None = Field(default=None, ge=15, le=900)
    model_config_override: ModelConfigOverride | None = None


class FinalizeRequest(BaseModel):
    """Verrouille définitivement le résultat choisi par l'utilisateur."""

    candidate_id: str | None = None


class ReverseSampleDecisionRequest(BaseModel):
    """Confirmation ou rejet manuel par l'utilisateur d'un échantillon de recherche d'image inversée."""

    decision: Literal["pending", "confirmed", "rejected"]


class ExtraPhotoProximityRequest(BaseModel):
    """Mise à jour de la contrainte de distance d'une photo supplémentaire."""

    proximity: Literal["exact_spot", "within_500m"]


class GeoAreaOption(BaseModel):
    """Région ou ville administrative résolue (avec polygone GeoJSON simplifié pour surbrillance carte)."""

    id: str
    label: str
    short_name: str
    area_type: Literal["region", "city"]
    country: str | None = None
    region: str | None = None
    city: str | None = None
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    radius_m: float = Field(ge=500.0, le=2_000_000.0)
    bbox: list[float]
    geojson: dict[str, Any]
    source: str = "nominatim"


class GeoAreaSearchResponse(BaseModel):
    """Réponse de GET /api/geo/search-areas."""

    query: str
    scope: Literal["all", "region", "city"]
    areas: list[GeoAreaOption]


class GeoAreaPointResponse(BaseModel):
    """Réponse de GET /api/geo/area-at."""

    area: GeoAreaOption | None = None


class ModelsResponse(BaseModel):
    """Réponse de GET /api/models."""

    models: list[ModelInfo]
    defaults: ResolvedModelConfig


class ProviderStatusItem(BaseModel):
    """Statut opérationnel d'un provider externe ou local."""

    id: Literal[
        "gemini",
        "openrouter",
        "duckduckgo",
        "osm_overpass",
        "panoramax",
        "mapillary",
        "wikimedia",
        "local_pytorch_vpr",
    ]
    name: str
    status: Literal["ready", "degraded", "disabled", "error"]
    requires_key: bool
    configured: bool
    detail: str


class ProvidersStatusResponse(BaseModel):
    """Réponse de GET /api/providers/status."""

    providers: list[ProviderStatusItem]
