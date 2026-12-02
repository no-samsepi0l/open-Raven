"""Extensible GoogleStreetViewProvider stub (disabled by default — Free Tier $0)."""

from __future__ import annotations

from backend.providers.base import StreetImageryProvider
from backend.schemas.investigation import StreetPhoto


class GoogleStreetViewProvider(StreetImageryProvider):
    """
    Placeholder for a future Google Street View Static API (paid) provider.
    Disabled by default to maintain 100% free operation.
    """

    name = "google_street_view"

    def __init__(self, api_key: str = "") -> None:
        self._api_key = api_key.strip()

    def is_available(self) -> bool:
        return False

    async def search_nearby(
        self,
        lat: float,
        lng: float,
        radius_m: int,
        *,
        preferred_azimuth_deg: float | None = None,
        limit: int = 6,
    ) -> list[StreetPhoto]:
        return []
