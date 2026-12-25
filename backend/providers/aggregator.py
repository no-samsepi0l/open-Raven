"""Parallel StreetImageryProvider aggregator (50 m radius with 150 m fallback + azimuth ranking)."""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass

from backend.providers.base import StreetImageryProvider, azimuth_delta, haversine_m
from backend.schemas.investigation import StreetPhoto

logger = logging.getLogger(__name__)

SWEEP_STREET_PROVIDERS = frozenset(
    {
        "panoramax",
        "kartaview",
        "mapillary",
        "geograph",
        "streetlevel_plugin",
    }
)

STREET_LEVEL_TIER0_PROVIDERS = frozenset(
    {
        "panoramax",
        "kartaview",
        "mapillary",
        "apple_look_around",
        "mapy_cz",
        "naver_street",
        "kakao_roadview",
    }
)


@dataclass
class ImagerySearchOutcome:
    photos: list[StreetPhoto]
    radius_used_m: int
    providers_queried: list[str]


class StreetImageryAggregator:
    """Queries all active providers in parallel within 50 m, falling back to 150 m."""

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
                    logger.warning("Provider %s error (%dm): %s: %s", provider.name, radius_m, type(result).__name__, result)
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
        street_waypoints: list[tuple[float, float]] | None = None,
        max_photos: int = 120,
        per_tile_limit: int = 30,
    ) -> ImagerySearchOutcome:
        """
        OSM-guided uniform multi-tile sweep (Cycle 3 PyTorch Street Hunter) covering the entire Cycle 2
        district (up to 2.5 km radius) across Panoramax / Mapillary / KartaView:
          - Staggered dual-ring coverage beyond 1.55 km (no peripheral dead zones)
          - Targeted OSM road waypoints (candidate road corridors and storefronts)
          - Fine spatial deduplication (~16 m) + grid-stratified selection (zero peripheral starvation!)
        """
        providers = self.active_providers
        if not providers:
            return ImagerySearchOutcome(photos=[], radius_used_m=int(radius_m), providers_queried=[])

        street_providers = [p for p in providers if p.name in SWEEP_STREET_PROVIDERS] or providers
        wikimedia_providers = [p for p in providers if p.name == "wikimedia" and p not in street_providers]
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
            ring_d = clamped_r * 0.55
            for deg in (0.0, 90.0, 180.0, 270.0):
                rad = math.radians(deg)
                tiles.append((lat + (math.cos(rad) * ring_d) / km_lat, lng + (math.sin(rad) * ring_d) / km_lng, tile_r))
        elif clamped_r <= 1550.0:
            tile_r = 520
            tiles.append((lat, lng, tile_r))
            ring_d = clamped_r * 0.62
            for deg in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
                rad = math.radians(deg)
                tiles.append((lat + (math.cos(rad) * ring_d) / km_lat, lng + (math.sin(rad) * ring_d) / km_lng, tile_r))
        else:
            # Large district (1.55 - 2.5 km): center + inner ring (6) + staggered outer ring (6)
            tile_r = 550
            tiles.append((lat, lng, tile_r))
            ring_inner = clamped_r * 0.44
            for deg in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
                rad = math.radians(deg)
                tiles.append((lat + (math.cos(rad) * ring_inner) / km_lat, lng + (math.sin(rad) * ring_inner) / km_lng, tile_r))
            ring_outer = clamped_r * 0.78
            for deg in (30.0, 90.0, 150.0, 210.0, 270.0, 330.0):
                rad = math.radians(deg)
                tiles.append((lat + (math.cos(rad) * ring_outer) / km_lat, lng + (math.sin(rad) * ring_outer) / km_lng, tile_r))

        priority_anchors: list[tuple[float, float]] = []
        for hlat, hlng in (extra_hotspots or [])[:5]:
            priority_anchors.append((float(hlat), float(hlng)))
            if all(haversine_m(hlat, hlng, tlat, tlng) > 160.0 for tlat, tlng, _ in tiles):
                tiles.append((float(hlat), float(hlng), 300))

        for wlat, wlng in (street_waypoints or [])[:6]:
            priority_anchors.append((float(wlat), float(wlng)))
            if all(haversine_m(wlat, wlng, tlat, tlng) > 140.0 for tlat, tlng, _ in tiles):
                tiles.append((float(wlat), float(wlng), 260))

        sem = asyncio.Semaphore(8)

        async def _query_tile(
            provider: StreetImageryProvider,
            tlat: float,
            tlng: float,
            tr: int,
            *,
            tile_limit: int = per_tile_limit,
        ) -> list[StreetPhoto]:
            async with sem:
                try:
                    return await asyncio.wait_for(
                        provider.search_nearby(
                            tlat,
                            tlng,
                            tr,
                            preferred_azimuth_deg=preferred_azimuth_deg,
                            limit=tile_limit,
                        ),
                        timeout=8.5,
                    )
                except Exception as exc:
                    logger.debug("Sweep tile %s (%dm) skipped: %s", provider.name, tr, exc)
                    return []

        raw_batches = await asyncio.gather(
            *(_query_tile(p, tlat, tlng, tr) for p in street_providers for (tlat, tlng, tr) in tiles)
        )

        # Deduplicate by ID + recompute distance to district center
        # Keep photos inside the district ring OR within 380 m of any explicit OSM hotspot/waypoint
        # (so peripheral hotspots outside `clamped_r` are NEVER silently discarded!).
        by_id: dict[str, StreetPhoto] = {}
        for batch in raw_batches:
            for photo in batch:
                if photo.id in by_id:
                    continue
                photo.distance_m = round(haversine_m(lat, lng, photo.lat, photo.lng), 1)
                in_core_ring = photo.distance_m <= clamped_r * 1.18
                near_priority_anchor = any(
                    haversine_m(photo.lat, photo.lng, alat, alng) <= 380.0
                    for alat, alng in priority_anchors
                )
                if in_core_ring or near_priority_anchor:
                    by_id[photo.id] = photo

        # Bounded Wikimedia Commons fallback (limit=2) when street-level coverage is sparse (< 4 photos)
        if len(by_id) < 4 and wikimedia_providers:
            wiki_radius = max(100, min(int(round(clamped_r)), 2500))
            wiki_batches = await asyncio.gather(
                *(_query_tile(wp, lat, lng, wiki_radius, tile_limit=2) for wp in wikimedia_providers)
            )
            for wp in wikimedia_providers:
                if wp.name not in provider_names:
                    provider_names.append(wp.name)
            wiki_candidates: list[StreetPhoto] = []
            for batch in wiki_batches:
                for photo in batch:
                    if photo.id in by_id:
                        continue
                    photo.distance_m = round(haversine_m(lat, lng, photo.lat, photo.lng), 1)
                    if photo.distance_m <= clamped_r * 1.18:
                        wiki_candidates.append(photo)
            for photo in self._rank_photos(wiki_candidates, preferred_azimuth_deg)[:2]:
                by_id[photo.id] = photo

        ranked_all = self._rank_photos(list(by_id.values()), preferred_azimuth_deg)

        # 1. Fine spatial thinning (~16 m, same orientation < 65°) across ALL photos
        #    using an O(N) 16 m grid index:
        #    - Prioritize 360° panoramas so a flat photo NEVER evicts a 360° panorama within 16 m
        #    - Do NOT treat two flat photos as duplicates when azimuth delta is unknown (None)
        thinning_candidates = sorted(ranked_all, key=lambda photo: (0 if photo.is_panorama_360 else 1))
        dup_cell_m = 16.0
        dup_grid: dict[tuple[int, int], list[StreetPhoto]] = {}
        deduped: list[StreetPhoto] = []
        for photo in thinning_candidates:
            gx = int(math.floor(((photo.lng - lng) * km_lng) / dup_cell_m))
            gy = int(math.floor(((photo.lat - lat) * km_lat) / dup_cell_m))
            is_near_dup = False
            for dx in (-1, 0, 1):
                if is_near_dup:
                    break
                for dy in (-1, 0, 1):
                    for kept in dup_grid.get((gx + dx, gy + dy), ()):
                        if haversine_m(photo.lat, photo.lng, kept.lat, kept.lng) < dup_cell_m:
                            if kept.is_panorama_360:
                                is_near_dup = True
                                break
                            if photo.is_panorama_360:
                                # Never let a flat photo evict a 360° panorama
                                continue
                            ang_diff = azimuth_delta(photo.compass_angle_deg, kept.compass_angle_deg)
                            if ang_diff is not None and ang_diff < 65.0:
                                is_near_dup = True
                                break
                    if is_near_dup:
                        break
            if not is_near_dup:
                deduped.append(photo)
                dup_grid.setdefault((gx, gy), []).append(photo)

        deduped = self._rank_photos(deduped, preferred_azimuth_deg)

        # 2. Spatially stratified selection (round-robin across grid cells) to ensure uniform
        #    coverage of ALL streets in the district (center + periphery + OSM waypoints)!
        if len(deduped) <= max_photos:
            selected = deduped
        else:
            cell_m = max(45.0, min(180.0, clamped_r / 11.0))
            buckets: dict[tuple[int, int], list[StreetPhoto]] = {}
            for photo in deduped:
                cx = int(math.floor(((photo.lng - lng) * km_lng) / cell_m))
                cy = int(math.floor(((photo.lat - lat) * km_lat) / cell_m))
                buckets.setdefault((cx, cy), []).append(photo)

            # Rank cells: cells near an OSM waypoint/hotspot first, then balanced radial order
            def _cell_priority(item: tuple[tuple[int, int], list[StreetPhoto]]) -> tuple[int, float]:
                _coord, photos_in_cell = item
                rep = photos_in_cell[0]
                near_anchor = (
                    0
                    if any(haversine_m(rep.lat, rep.lng, alat, alng) <= 180.0 for alat, alng in priority_anchors)
                    else 1
                )
                return (near_anchor, rep.distance_m)

            ordered_cells = [photos_list for _, photos_list in sorted(buckets.items(), key=_cell_priority)]
            selected = []
            round_idx = 0
            while len(selected) < max_photos:
                progressed = False
                for cell_photos in ordered_cells:
                    if round_idx < len(cell_photos):
                        selected.append(cell_photos[round_idx])
                        progressed = True
                        if len(selected) >= max_photos:
                            break
                if not progressed:
                    break
                round_idx += 1

        return ImagerySearchOutcome(
            photos=selected,
            radius_used_m=int(round(clamped_r)),
            providers_queried=provider_names,
        )

    async def search_street_hotspots(
        self,
        hotspots: list[tuple[float, float]],
        *,
        reference_lat: float,
        reference_lng: float,
        preferred_azimuth_deg: float | None = None,
        primary_radius_m: int = 60,
        fallback_radius_m: int = 120,
        max_per_hotspot: int = 2,
        max_total_photos: int = 44,
    ) -> ImagerySearchOutcome:
        """
        Targeted street-level imagery sweep across spatially scattered structural OSM hotspots
        anywhere inside the active focus zone (downtown OR 3–25 km periphery).
        Uses dedicated street-level providers only (Panoramax / Mapillary / KartaView / Geograph)
        to avoid Wikimedia rate-limit bursts and return crisp road-level photos fast.
        """
        providers = self.active_providers
        if not providers or not hotspots:
            return ImagerySearchOutcome(photos=[], radius_used_m=fallback_radius_m, providers_queried=[])

        street_providers = [p for p in providers if p.name in SWEEP_STREET_PROVIDERS] or providers
        provider_names = [p.name for p in street_providers]
        sem = asyncio.Semaphore(10)

        async def _query_hotspot(hlat: float, hlng: float) -> list[StreetPhoto]:
            for radius_m in (primary_radius_m, fallback_radius_m):
                async def _call_provider(provider: StreetImageryProvider) -> list[StreetPhoto]:
                    async with sem:
                        try:
                            return await asyncio.wait_for(
                                provider.search_nearby(
                                    hlat,
                                    hlng,
                                    radius_m,
                                    preferred_azimuth_deg=preferred_azimuth_deg,
                                    limit=max(4, max_per_hotspot * 2),
                                ),
                                timeout=7.5,
                            )
                        except Exception as exc:
                            logger.debug("Hotspot query %s (%dm) skipped: %s", provider.name, radius_m, exc)
                            return []

                batches = await asyncio.gather(*(_call_provider(p) for p in street_providers))
                collected: list[StreetPhoto] = []
                for batch in batches:
                    collected.extend(batch)
                if collected:
                    ranked = self._rank_photos(collected, preferred_azimuth_deg)
                    return ranked[:max_per_hotspot]
            return []

        per_spot_results = await asyncio.gather(*(_query_hotspot(hlat, hlng) for hlat, hlng in hotspots[:22]))

        # Round-robin across hotspots so every peripheral hotspot gets fair representation
        selected: list[StreetPhoto] = []
        seen_ids: set[str] = set()
        for slot_idx in range(max_per_hotspot):
            for spot_photos in per_spot_results:
                if slot_idx >= len(spot_photos):
                    continue
                photo = spot_photos[slot_idx]
                if photo.id in seen_ids:
                    continue
                seen_ids.add(photo.id)
                photo.distance_m = round(haversine_m(reference_lat, reference_lng, photo.lat, photo.lng), 1)
                selected.append(photo)
                if len(selected) >= max_total_photos:
                    break
            if len(selected) >= max_total_photos:
                break

        return ImagerySearchOutcome(
            photos=selected,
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
            # Prioritize dedicated street-level imagery over geotagged archives (Geograph / Wikimedia)
            provider_tier = 0 if photo.provider in STREET_LEVEL_TIER0_PROVIDERS else 1
            # 360° panoramas cover all azimuths
            angle_penalty = 0.0 if photo.is_panorama_360 else (delta if delta is not None else 90.0)
            return (provider_tier, photo.distance_m + angle_penalty * 0.6, photo.distance_m)

        return sorted(photos, key=sort_key)
