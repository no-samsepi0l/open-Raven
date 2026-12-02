"""Abstract StreetImageryProvider interface and geodesic utilities."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from backend.schemas.investigation import StreetPhoto


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute the geodesic distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def azimuth_delta(angle_a: float | None, angle_b: float | None) -> float | None:
    """Minimum angular difference [0..180] degrees between two azimuths."""
    if angle_a is None or angle_b is None:
        return None
    diff = abs((angle_a - angle_b + 180.0) % 360.0 - 180.0)
    return round(diff, 1)


def bbox_from_radius(lat: float, lng: float, radius_m: float) -> tuple[float, float, float, float]:
    """Compute [min_lng, min_lat, max_lng, max_lat] for a radius in meters."""
    d_lat = radius_m / 111320.0
    cos_lat = max(0.05, math.cos(math.radians(lat)))
    d_lng = radius_m / (111320.0 * cos_lat)
    return (
        max(-180.0, lng - d_lng),
        max(-90.0, lat - d_lat),
        min(180.0, lng + d_lng),
        min(90.0, lat + d_lat),
    )


class StreetImageryProvider(ABC):
    """Abstract contract for all street-level providers (Panoramax, Mapillary, Wikimedia, future GSV)."""

    name: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return whether the provider is active and ready to use."""

    @abstractmethod
    async def search_nearby(
        self,
        lat: float,
        lng: float,
        radius_m: int,
        *,
        preferred_azimuth_deg: float | None = None,
        limit: int = 6,
    ) -> list[StreetPhoto]:
        """Search for real street-level photos within a given radius."""
