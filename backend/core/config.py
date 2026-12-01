"""Configuration centralisée chargée depuis .env via Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.schemas.models import ModelConfigOverride, ResolvedModelConfig, ThinkingLevel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Paramètres d'environnement de l'application Open-Raven."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # API Gemini (Free Tier 0 € par défaut + pool multi-clés optionnel + clé Tier 1 payante dédiée)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_api_keys: str = Field(default="", alias="GEMINI_API_KEYS")
    gemini_paid_api_key: str = Field(default="", alias="GEMINI_PAID_API_KEY")
    gemini_paid_reasoning_model: str = Field(default="gemini-4-neon", alias="GEMINI_PAID_REASONING_MODEL")
    gemini_reasoning_model: str = Field(default="gemini-4-hydrogen", alias="GEMINI_REASONING_MODEL")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_FAST_MODEL")
    gemini_fallback_model: str = Field(default="gemini-3.8-flash", alias="GEMINI_FALLBACK_MODEL")

    # API OpenRouter (modèles Vision multimodaux gratuits :free & payants frontier)
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_api_keys: str = Field(default="", alias="OPENROUTER_API_KEYS")

    # Pipeline multi-agents
    max_cycles: int = Field(default=2, ge=1, le=3, alias="MAX_CYCLES")
    max_candidates: int = Field(default=3, ge=1, le=5, alias="MAX_CANDIDATES")
    rate_limit_rpm: int = Field(default=5, ge=1, le=120, alias="RATE_LIMIT_RPM")
    max_concurrent_gemini: int = Field(default=2, ge=1, le=8, alias="MAX_CONCURRENT_GEMINI")
    default_thinking_level: ThinkingLevel = Field(default="medium", alias="DEFAULT_THINKING_LEVEL")
    enable_search_grounding: bool = Field(default=False, alias="ENABLE_SEARCH_GROUNDING")

    # Providers géospatiaux & OSINT optionnels
    mapillary_access_token: str = Field(default="", alias="MAPILLARY_ACCESS_TOKEN")
    serpapi_api_key: str = Field(default="", alias="SERPAPI_API_KEY")

    # Serveur local & hygiène sessions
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
        """Retourne toutes les clés API Gemini configurées (GEMINI_API_KEY + GEMINI_API_KEYS), dédupliquées."""
        keys: list[str] = []
        candidates = [self.gemini_api_key] + [k.strip() for k in self.gemini_api_keys.split(",")]
        for raw in candidates:
            k = raw.strip()
            if k and k != "your_gemini_api_key_here" and k not in keys:
                keys.append(k)
        return keys

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.all_gemini_api_keys)

    @property
    def paid_gemini_api_key(self) -> str:
        """Retourne la clé API Gemini payante (Tier 1) si configurée dans .env."""
        k = self.gemini_paid_api_key.strip()
        if not k or k == "your_gemini_paid_api_key_here":
            return ""
        return k

    @property
    def has_paid_gemini_key(self) -> bool:
        return bool(self.paid_gemini_api_key)

    @property
    def all_openrouter_api_keys(self) -> list[str]:
        """Retourne toutes les clés API OpenRouter configurées (OPENROUTER_API_KEY + OPENROUTER_API_KEYS), dédupliquées."""
        keys: list[str] = []
        candidates = [self.openrouter_api_key] + [k.strip() for k in self.openrouter_api_keys.split(",")]
        for raw in candidates:
            k = raw.strip()
            if k and k != "your_openrouter_api_key_here" and k not in keys:
                keys.append(k)
        return keys

    @property
    def has_openrouter_key(self) -> bool:
        return bool(self.all_openrouter_api_keys)

    @property
    def has_mapillary_token(self) -> bool:
        return bool(self.mapillary_access_token.strip())

    def resolve_model_config(self, override: ModelConfigOverride | None = None) -> ResolvedModelConfig:
        """Fusionne les valeurs par défaut .env avec les surcharges dynamiques d'une requête."""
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
    """Retourne l'instance singleton des paramètres."""
    return Settings()
