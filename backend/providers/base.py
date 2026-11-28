"""Interface abstraite StreetImageryProvider et utilitaires géodésiques."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from backend.schemas.investigation import StreetPhoto


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Calcule la distance géodésique en mètres entre deux coordonnées WGS84."""
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def azimuth_delta(angle_a: float | None, angle_b: float | None) -> float | None:
    """Écart angulaire minimal [0..180] degrés entre deux azimuts."""
    if angle_a is None or angle_b is None:
        return None
    diff = abs((angle_a - angle_b + 180.0) % 360.0 - 180.0)
    return round(diff, 1)


def bbox_from_radius(lat: float, lng: float, radius_m: float) -> tuple[float, float, float, float]:
    """Calcule [min_lng, min_lat, max_lng, max_lat] pour un rayon en mètres."""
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
    """Contrat abstrait pour tous les providers street-level (Panoramax, Mapillary, Wikimedia, futur GSV)."""

    name: str

    @abstractmethod
    def is_available(self) -> bool:
        """Indique si le provider est actif et utilisable."""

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
        """Recherche les photos de rue réelles dans un rayon donné."""
