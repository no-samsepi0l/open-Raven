"""Centralized configuration loaded from .env via Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.schemas.models import ModelConfigOverride, ResolvedModelConfig, ThinkingLevel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = PROJECT_ROOT / ".env"
_API_KEY_SPLIT_RE = re.compile(r"[\s,;]+")


def parse_api_key_list(
    raw_values: list[str] | tuple[str, ...] | str | None,
    *,
    placeholder: str = "",
) -> list[str]:
    """Split comma-, semicolon-, space-, or newline-separated API keys, strip quotes, and deduplicate."""
    if raw_values is None:
        return []
    items = [raw_values] if isinstance(raw_values, str) else list(raw_values)
    keys: list[str] = []
    for item in items:
        if not item:
            continue
        for token in _API_KEY_SPLIT_RE.split(str(item)):
            cleaned = token.strip().strip("'\"")
            if cleaned and cleaned != placeholder and cleaned not in keys:
                keys.append(cleaned)
    return keys


class Settings(BaseSettings):
    """Application environment settings for Open-Raven."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Gemini API (Free Tier $0 by default + optional multi-key pool + dedicated paid Tier 1 key)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_api_keys: str = Field(default="", alias="GEMINI_API_KEYS")
    gemini_paid_api_key: str = Field(default="", alias="GEMINI_PAID_API_KEY")
    gemini_paid_reasoning_model: str = Field(default="gemini-4-neon", alias="GEMINI_PAID_REASONING_MODEL")
    gemini_reasoning_model: str = Field(default="gemini-4-hydrogen", alias="GEMINI_REASONING_MODEL")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_FAST_MODEL")
    gemini_fallback_model: str = Field(default="gemini-3.8-flash", alias="GEMINI_FALLBACK_MODEL")

    # OpenRouter API (free :free & paid frontier multimodal Vision models)
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_api_keys: str = Field(default="", alias="OPENROUTER_API_KEYS")

    # Multi-agent pipeline
    max_cycles: int = Field(default=2, ge=1, le=3, alias="MAX_CYCLES")
    max_candidates: int = Field(default=3, ge=1, le=5, alias="MAX_CANDIDATES")
    rate_limit_rpm: int = Field(default=5, ge=1, le=120, alias="RATE_LIMIT_RPM")
    max_concurrent_gemini: int = Field(default=2, ge=1, le=8, alias="MAX_CONCURRENT_GEMINI")
    default_thinking_level: ThinkingLevel = Field(default="medium", alias="DEFAULT_THINKING_LEVEL")
    enable_search_grounding: bool = Field(default=False, alias="ENABLE_SEARCH_GROUNDING")

    # Optional geospatial & OSINT providers
    mapillary_access_token: str = Field(default="", alias="MAPILLARY_ACCESS_TOKEN")
    serpapi_api_key: str = Field(default="", alias="SERPAPI_API_KEY")
    google_vision_api_key: str = Field(default="", alias="GOOGLE_VISION_API_KEY")
    enable_streetlevel_plugin: bool = Field(default=False, alias="ENABLE_STREETLEVEL_PLUGIN")
    chipoint2_gallery_path: str = Field(default="", alias="CHIPOINT2_GALLERY_PATH")

    # Local server & session hygiene
    backend_host: str = Field(default="127.0.0.1", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    session_ttl_seconds: int = Field(default=3600, ge=60, alias="SESSION_TTL_SECONDS")
    max_upload_mb: int = Field(default=20, ge=1, le=100, alias="MAX_UPLOAD_MB")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,tauri://localhost,app://-",
        alias="CORS_ORIGINS",
    )
    http_user_agent: str = Field(
        default="OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
        alias="HTTP_USER_AGENT",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def all_gemini_api_keys(self) -> list[str]:
        """Return all configured Gemini API keys (GEMINI_API_KEY + GEMINI_API_KEYS), deduplicated."""
        return parse_api_key_list(
            [self.gemini_api_key, self.gemini_api_keys],
            placeholder="your_gemini_api_key_here",
        )

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.all_gemini_api_keys)

    @property
    def paid_gemini_api_key(self) -> str:
        """Return the paid Gemini API key (Tier 1) if configured in .env."""
        k = self.gemini_paid_api_key.strip()
        if not k or k == "your_gemini_paid_api_key_here":
            return ""
        return k

    @property
    def has_paid_gemini_key(self) -> bool:
        return bool(self.paid_gemini_api_key)

    @property
    def all_openrouter_api_keys(self) -> list[str]:
        """Return all configured OpenRouter API keys (OPENROUTER_API_KEY + OPENROUTER_API_KEYS), deduplicated."""
        return parse_api_key_list(
            [self.openrouter_api_key, self.openrouter_api_keys],
            placeholder="your_openrouter_api_key_here",
        )

    @property
    def has_openrouter_key(self) -> bool:
        return bool(self.all_openrouter_api_keys)

    @property
    def has_mapillary_token(self) -> bool:
        return bool(self.mapillary_access_token.strip())

    @property
    def has_serpapi_key(self) -> bool:
        k = self.serpapi_api_key.strip()
        return bool(k and k != "your_serpapi_key_here")

    @property
    def has_google_vision_key(self) -> bool:
        k = self.google_vision_api_key.strip()
        return bool(k and k != "your_google_vision_api_key_here")

    def resolve_model_config(self, override: ModelConfigOverride | None = None) -> ResolvedModelConfig:
        """Merge .env defaults with per-request dynamic overrides."""
        ov = override or ModelConfigOverride()
        use_paid = bool(ov.use_paid_api)
        default_reasoning = self.gemini_paid_reasoning_model if use_paid else self.gemini_reasoning_model
        return ResolvedModelConfig(
            reasoning_model=(ov.reasoning_model or default_reasoning).strip(),
            fast_model=(ov.fast_model or self.gemini_fast_model).strip(),
            fallback_model=(ov.fallback_model or self.gemini_fallback_model).strip(),
            thinking_level=ov.thinking_level or self.default_thinking_level,
            max_cycles=ov.max_cycles if ov.max_cycles is not None else self.max_cycles,
            max_candidates=self.max_candidates,
            enable_search_grounding=(
                ov.enable_search_grounding
                if ov.enable_search_grounding is not None
                else self.enable_search_grounding
            ),
            use_paid_api=use_paid,
            time_budget_seconds=ov.time_budget_seconds,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance."""
    return Settings()
