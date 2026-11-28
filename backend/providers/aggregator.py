"""Agrégateur parallèle des StreetImageryProvider (rayon 50 m puis fallback 150 m + tri azimutal)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from backend.providers.base import StreetImageryProvider, azimuth_delta
from backend.schemas.investigation import StreetPhoto

logger = logging.getLogger(__name__)


@dataclass
class ImagerySearchOutcome:
    photos: list[StreetPhoto]
    radius_used_m: int
    providers_queried: list[str]


class StreetImageryAggregator:
    """Interroge en parallèle tous les providers actifs dans 50 m puis 150 m en fallback."""

    def __init__(self, providers: list[StreetImageryProvider] | None = None) -> None:
        self._providers: list[StreetImageryProvider] = list(providers or [])

    @property
    def active_providers(self) -> list[StreetImageryProvider]:
        return [p for p in self._providers if p.is_available()]

    async def search_best_photos(
        self,
        lat: float,
        lng: float,
        *,
        preferred_azimuth_deg: float | None = None,
        primary_radius_m: int = 50,
        fallback_radius_m: int = 150,
        max_results: int = 3,
    ) -> ImagerySearchOutcome:
        providers = self.active_providers
        provider_names = [p.name for p in providers]
        if not providers:
            return ImagerySearchOutcome(photos=[], radius_used_m=primary_radius_m, providers_queried=[])

        for radius_m in (primary_radius_m, fallback_radius_m):
            tasks = [
                provider.search_nearby(
                    lat,
                    lng,
                    radius_m,
                    preferred_azimuth_deg=preferred_azimuth_deg,
                    limit=max_results * 2,
                )
                for provider in providers
            ]
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            collected: list[StreetPhoto] = []
            for provider, result in zip(providers, raw_results, strict=True):
                if isinstance(result, Exception):
                    logger.warning("Erreur provider %s (%dm) : %s", provider.name, radius_m, result)
                    continue
                collected.extend(result)

            if collected:
                ranked = self._rank_photos(collected, preferred_azimuth_deg)
                return ImagerySearchOutcome(
                    photos=ranked[:max_results],
                    radius_used_m=radius_m,
                    providers_queried=provider_names,
                )

        return ImagerySearchOutcome(
            photos=[],
            radius_used_m=fallback_radius_m,
            providers_queried=provider_names,
        )

    @staticmethod
    def _rank_photos(
        photos: list[StreetPhoto],
        preferred_azimuth_deg: float | None,
    ) -> list[StreetPhoto]:
        def sort_key(photo: StreetPhoto) -> tuple[int, float, float]:
            delta = azimuth_delta(photo.compass_angle_deg, preferred_azimuth_deg)
            photo.azimuth_delta_deg = delta
            # Priorise l'imagerie street-level dédiée (Panoramax / KartaView / Mapillary) avant Wikimedia Commons
            provider_tier = 0 if photo.provider in ("panoramax", "kartaview", "mapillary") else 1
            # Les panoramas 360° couvrent tous les azimuts
            angle_penalty = 0.0 if photo.is_panorama_360 else (delta if delta is not None else 90.0)
            return (provider_tier, photo.distance_m + angle_penalty * 0.6, photo.distance_m)

        return sorted(photos, key=sort_key)
