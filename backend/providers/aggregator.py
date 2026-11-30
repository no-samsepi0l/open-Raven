"""Agrégateur parallèle des StreetImageryProvider (rayon 50 m puis fallback 150 m + tri azimutal)."""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass

from backend.providers.base import StreetImageryProvider, azimuth_delta, haversine_m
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

    async def sweep_district_photos(
        self,
        lat: float,
        lng: float,
        *,
        radius_m: float = 1200.0,
        preferred_azimuth_deg: float | None = None,
        extra_hotspots: list[tuple[float, float]] | None = None,
        max_photos: int = 120,
        per_tile_limit: int = 30,
    ) -> ImagerySearchOutcome:
        """
        Balayage multi-tuiles large (Cycle 3 Chasseur de Rue PyTorch) couvrant tout le quartier du Cycle 2
        (jusqu'à 2,5 km de rayon) sur Panoramax / Mapillary / KartaView avec déduplication spatiale (~16 m).
        """
        providers = self.active_providers
        if not providers:
            return ImagerySearchOutcome(photos=[], radius_used_m=int(radius_m), providers_queried=[])

        street_providers = [p for p in providers if p.name in ("panoramax", "kartaview", "mapillary")] or providers
        provider_names = [p.name for p in street_providers]

        clamped_r = max(80.0, min(2500.0, float(radius_m)))
        km_lat = 111320.0
        km_lng = max(12000.0, 111320.0 * math.cos(math.radians(max(-80.0, min(80.0, lat)))))

        tiles: list[tuple[float, float, int]] = []
        if clamped_r <= 380.0:
            tiles.append((lat, lng, int(round(clamped_r))))
        elif clamped_r <= 950.0:
            tile_r = min(480, int(round(clamped_r * 0.58)))
            tiles.append((lat, lng, tile_r))
            ring_d = clamped_r * 0.52
            for deg in (0.0, 90.0, 180.0, 270.0):
                rad = math.radians(deg)
                tiles.append((lat + (math.cos(rad) * ring_d) / km_lat, lng + (math.sin(rad) * ring_d) / km_lng, tile_r))
        else:
            tile_r = 500
            tiles.append((lat, lng, tile_r))
            ring_d = clamped_r * 0.54
            for deg in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
                rad = math.radians(deg)
                tiles.append((lat + (math.cos(rad) * ring_d) / km_lat, lng + (math.sin(rad) * ring_d) / km_lng, tile_r))

        for hlat, hlng in (extra_hotspots or [])[:3]:
            if all(haversine_m(hlat, hlng, tlat, tlng) > 180.0 for tlat, tlng, _ in tiles):
                tiles.append((hlat, hlng, 320))

        sem = asyncio.Semaphore(6)

        async def _query_tile(provider: StreetImageryProvider, tlat: float, tlng: float, tr: int) -> list[StreetPhoto]:
            async with sem:
                try:
                    return await asyncio.wait_for(
                        provider.search_nearby(
                            tlat,
                            tlng,
                            tr,
                            preferred_azimuth_deg=preferred_azimuth_deg,
                            limit=per_tile_limit,
                        ),
                        timeout=8.5,
                    )
                except Exception as exc:
                    logger.debug("Sweep tile %s (%dm) ignoré : %s", provider.name, tr, exc)
                    return []

        raw_batches = await asyncio.gather(
            *(_query_tile(p, tlat, tlng, tr) for p in street_providers for (tlat, tlng, tr) in tiles)
        )

        # Déduplication par ID + recalcul de la distance au centre du quartier
        by_id: dict[str, StreetPhoto] = {}
        for batch in raw_batches:
            for photo in batch:
                if photo.id in by_id:
                    continue
                photo.distance_m = round(haversine_m(lat, lng, photo.lat, photo.lng), 1)
                if photo.distance_m <= clamped_r * 1.18:
                    by_id[photo.id] = photo

        ranked_all = self._rank_photos(list(by_id.values()), preferred_azimuth_deg)

        # Éclaircissement spatial (~16 m) pour couvrir un maximum de rues distinctes plutôt qu'une seule séquence dense
        thinned: list[StreetPhoto] = []
        for photo in ranked_all:
            is_near_dup = False
            for kept in thinned:
                if haversine_m(photo.lat, photo.lng, kept.lat, kept.lng) < 16.0:
                    ang_diff = azimuth_delta(photo.compass_angle_deg, kept.compass_angle_deg)
                    if ang_diff is None or ang_diff < 65.0:
                        is_near_dup = True
                        break
            if not is_near_dup:
                thinned.append(photo)
            if len(thinned) >= max_photos:
                break

        return ImagerySearchOutcome(
            photos=thinned,
            radius_used_m=int(round(clamped_r)),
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
