"""Point d'entrée FastAPI Open-Raven (prêt pour sidecar Desktop Tauri/Electron)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.agents.base import ToolBundle
from backend.api.routes import create_api_router
from backend.core.config import Settings, get_settings
from backend.core.gemini_client import GeminiGateway
from backend.core.session_store import SessionStore
from backend.providers.aggregator import StreetImageryAggregator
from backend.providers.factory import build_default_imagery_aggregator
from backend.tools.tool_registry import build_default_tool_bundle

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)


def create_app(
    *,
    settings: Settings | None = None,
    gateway: GeminiGateway | None = None,
    session_store: SessionStore | None = None,
    imagery_aggregator: StreetImageryAggregator | None = None,
    tool_bundle: ToolBundle | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    store = session_store or SessionStore(ttl_seconds=cfg.session_ttl_seconds)
    gw = gateway or GeminiGateway(settings=cfg)
    aggregator = imagery_aggregator if imagery_aggregator is not None else build_default_imagery_aggregator(cfg)
    tools = tool_bundle if tool_bundle is not None else build_default_tool_bundle(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store.start_background_cleanup()
        try:
            yield
        finally:
            await store.stop_background_cleanup()

    app = FastAPI(
        title="Open-Raven GEOINT Multi-Agent API",
        version="0.1.0",
        description="Backend local OSINT/GEOINT multi-agents propulsé par Gemini (Free Tier 0 €).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(
        create_api_router(
            settings=cfg,
            gateway=gw,
            session_store=store,
            imagery_aggregator=aggregator,
            tool_bundle=tools,
        )
    )

    app.state.settings = cfg
    app.state.session_store = store
    app.state.gateway = gw
    return app


app = create_app()
