"""Pydantic v2 schemas for AI models, dynamic configuration, and providers."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh"]
ModelTier = Literal["free", "paid", "custom"]
ModelRole = Literal["reasoning", "fast", "fallback"]
ModelProvider = Literal["gemini", "openrouter"]


class ModelInfo(BaseModel):
    """Metadata for a Gemini or OpenRouter model exposed by GET /api/models."""

    id: str
    display_name: str
    tier: ModelTier
    badge_label: Literal["Free", "Paid", "Custom"]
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
    """Dynamic override passed to POST /api/investigate without restarting the server."""

    reasoning_model: str | None = Field(default=None, min_length=1, max_length=128)
    fast_model: str | None = Field(default=None, min_length=1, max_length=128)
    fallback_model: str | None = Field(default=None, min_length=1, max_length=128)
    thinking_level: ThinkingLevel | None = None
    max_cycles: int | None = Field(default=None, ge=1, le=3)
    enable_search_grounding: bool | None = None
    time_budget_seconds: int | None = Field(default=None, ge=15, le=900)
    api_keys: list[str] | None = Field(
        default=None,
        description="Optional pool of Gemini Free Tier API keys (never persisted in state or exports).",
    )
    use_paid_api: bool | None = Field(
        default=None,
        description="Enable Tier 1 routing on the paid Gemini API key (e.g. gemini-4-neon or paid hydrogen).",
    )
    paid_api_key: str | None = Field(
        default=None,
        description="Dedicated paid Gemini API key (never persisted in state or exports).",
    )
    openrouter_api_keys: list[str] | None = Field(
        default=None,
        description="Optional pool of OpenRouter API keys (never persisted in state or exports).",
    )

    @field_validator("reasoning_model", "fast_model", "fallback_model", mode="before")
    @classmethod
    def _clean_model_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned[:128] if cleaned else None

    @field_validator("thinking_level", mode="before")
    @classmethod
    def _clean_optional_thinking(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip().lower()
        return cleaned if cleaned in ("minimal", "low", "medium", "high", "xhigh") else None

    @field_validator("max_cycles", mode="before")
    @classmethod
    def _clamp_max_cycles(cls, value: Any) -> int | None:
        if value is None or value == "":
            return None
        try:
            n = int(value)
        except (TypeError, ValueError):
            return None
        return max(1, min(3, n))

    @field_validator("time_budget_seconds", mode="before")
    @classmethod
    def _clamp_time_budget(cls, value: Any) -> int | None:
        if value is None or value == "":
            return None
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f) or f <= 0:
            return None
        return max(15, min(900, int(round(f))))


class ResolvedModelConfig(BaseModel):
    """Effective resolved configuration for a given investigation (without any API secrets)."""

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
    """Interactive end-of-cycle request: drill down into the zone OR retry the cycle excluding false positives."""

    mode: Literal["continue_zone", "retry_exclude"] = Field(
        default="continue_zone",
        description="'continue_zone' refines within the chosen zone; 'retry_exclude' excludes false results and retries.",
    )
    target_stage: Literal["city", "district", "street"] = Field(
        default="district",
        description="Target stage: 'city', 'district', or 'street' (exact street/address).",
    )
    focus_label: str | None = Field(default=None, max_length=400)
    focus_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    focus_lng: float | None = Field(default=None, ge=-180.0, le=180.0)
    focus_radius_m: float = Field(default=2500.0, ge=50.0, le=500000.0)
    custom_circle_aoi: bool = Field(
        default=False,
        description="True when the user drew a tactical <=25 km circle AOI between cycles.",
    )
    exclude_current_candidates: bool = Field(
        default=False,
        description="If True, adds candidates from the last cycle to the exclusion blacklist.",
    )
    thinking_level: ThinkingLevel = "high"
    time_budget_seconds: int | None = Field(default=None, ge=15, le=900)
    model_config_override: ModelConfigOverride | None = None

    @field_validator("focus_label", mode="before")
    @classmethod
    def _clean_focus_label(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).split()).strip()
        if not cleaned:
            return None
        return cleaned[:400]

    @field_validator("focus_lat", mode="before")
    @classmethod
    def _clean_focus_lat(cls, value: Any) -> float | None:
        if value is None or value == "":
            return None
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f):
            return None
        return max(-90.0, min(90.0, f))

    @field_validator("focus_lng", mode="before")
    @classmethod
    def _clean_focus_lng(cls, value: Any) -> float | None:
        if value is None or value == "":
            return None
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f):
            return None
        # Wrap antimeridian-overflow longitudes cleanly into [-180, 180]
        return ((f + 180.0) % 360.0) - 180.0 if abs(f) > 180.0 else f

    @field_validator("focus_radius_m", mode="before")
    @classmethod
    def _clean_focus_radius(cls, value: Any) -> float:
        if value is None or value == "":
            return 2500.0
        try:
            f = float(value)
        except (TypeError, ValueError):
            return 2500.0
        if not math.isfinite(f):
            return 2500.0
        return max(50.0, min(500000.0, f))

    @field_validator("thinking_level", mode="before")
    @classmethod
    def _clean_thinking_level(cls, value: Any) -> str:
        if value is None:
            return "medium"
        cleaned = str(value).strip().lower()
        return cleaned if cleaned in ("minimal", "low", "medium", "high", "xhigh") else "medium"

    @field_validator("time_budget_seconds", mode="before")
    @classmethod
    def _clean_time_budget(cls, value: Any) -> int | None:
        if value is None or value == "":
            return None
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f) or f <= 0:
            return None
        return max(15, min(900, int(round(f))))


class FinalizeRequest(BaseModel):
    """Permanently lock the user-selected result."""

    candidate_id: str | None = None


class ReverseSampleDecisionRequest(BaseModel):
    """Manual user confirmation or rejection of a reverse image search sample."""

    decision: Literal["pending", "confirmed", "rejected"]


class GoogleLensKnowledgeGraph(BaseModel):
    """Structured entity card returned by Google Lens Knowledge Graph or Cloud Vision best guess."""

    title: str
    subtitle: str | None = None
    link: str | None = None
    thumbnail: str | None = None


class GoogleLensSearchResponse(BaseModel):
    """On-demand Google Lens / Google Cloud Vision Web Detection response."""

    engine_used: Literal["google_lens_serpapi", "google_cloud_vision", "unconfigured"]
    search_type: Literal["all", "exact_matches", "visual_matches"] = "all"
    duration_ms: int = 0
    knowledge_graph: list[GoogleLensKnowledgeGraph] = Field(default_factory=list)
    exact_matches_count: int = 0
    visual_matches_count: int = 0
    samples: list[dict[str, Any]] = Field(default_factory=list)
    needs_configuration: bool = False
    message: str | None = None


class ExtraPhotoProximityRequest(BaseModel):
    """Update the distance constraint for an additional photo."""

    proximity: Literal["exact_spot", "within_500m"]


class GeoAreaOption(BaseModel):
    """Resolved administrative region or city (with simplified GeoJSON polygon for map highlighting)."""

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
    """Response for GET /api/geo/search-areas."""

    query: str
    scope: Literal["all", "region", "city"]
    areas: list[GeoAreaOption]


class GeoAreaPointResponse(BaseModel):
    """Response for GET /api/geo/area-at."""

    area: GeoAreaOption | None = None


class ModelsResponse(BaseModel):
    """Response for GET /api/models."""

    models: list[ModelInfo]
    defaults: ResolvedModelConfig


class ProviderStatusItem(BaseModel):
    """Operational status of an external or local provider."""

    id: Literal[
        "gemini",
        "openrouter",
        "duckduckgo",
        "osm_overpass",
        "panoramax",
        "kartaview",
        "mapillary",
        "wikimedia",
        "geograph",
        "google_lens",
        "streetlevel_plugin",
        "local_pytorch_vpr",
    ]
    name: str
    status: Literal["ready", "degraded", "disabled", "error"]
    requires_key: bool
    configured: bool
    detail: str


class ProvidersStatusResponse(BaseModel):
    """Response for GET /api/providers/status."""

    providers: list[ProviderStatusItem]


KeyTestStatus = Literal["ok", "limit_zero", "quota_429", "overloaded_503", "invalid_key", "error"]
KeyTestProvider = Literal["gemini_free", "gemini_paid", "openrouter"]


class KeyTestRequest(BaseModel):
    """Request body for POST /api/keys/test (keys are never persisted or echoed in full)."""

    api_keys: list[str] | None = None
    paid_api_key: str | None = None
    openrouter_api_keys: list[str] | None = None
    model: str = Field(default="gemini-helium", min_length=1, max_length=128)
    include_env_keys: bool = True


class KeyTestItem(BaseModel):
    """Diagnostic result for a single API key (only index + last 4 chars exposed)."""

    index: int
    provider: KeyTestProvider
    source: Literal["ui", "env"]
    key_suffix: str
    status: KeyTestStatus
    http_status: int | None = None
    latency_ms: int = 0
    detail: str
    project_number: str | None = None
    quota_location: str | None = None


class KeyTestResponse(BaseModel):
    """Aggregated diagnostic report for POST /api/keys/test."""

    model_tested: str
    total_tested: int
    active_count: int
    limit_zero_count: int
    shared_projects: dict[str, list[int]] = Field(default_factory=dict)
    results: list[KeyTestItem] = Field(default_factory=list)
