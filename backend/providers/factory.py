"""Street-level imagery aggregator factory registering all configured free providers."""

from __future__ import annotations

from backend.core.config import Settings, get_settings
from backend.providers.aggregator import StreetImageryAggregator
from backend.providers.google_street_view import GoogleStreetViewProvider
from backend.providers.kartaview import KartaViewProvider
from backend.providers.mapillary import MapillaryProvider
from backend.providers.panoramax import PanoramaxProvider
from backend.providers.wikimedia import WikimediaCommonsProvider


def build_default_imagery_aggregator(settings: Settings | None = None) -> StreetImageryAggregator:
    """Register Panoramax STAC, KartaView, Mapillary v4 (if token set), Wikimedia Commons, and the GSV stub."""
    cfg = settings or get_settings()
    providers = [
        PanoramaxProvider(user_agent=cfg.http_user_agent),
        KartaViewProvider(user_agent=cfg.http_user_agent),
        MapillaryProvider(
            access_token=cfg.mapillary_access_token,
            user_agent=cfg.http_user_agent,
        ),
        WikimediaCommonsProvider(user_agent=cfg.http_user_agent),
        GoogleStreetViewProvider(),
    ]
    return StreetImageryAggregator(providers=providers)
