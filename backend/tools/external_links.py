"""Générateur de liens de vérification manuelle (Google Maps/SV, OSM, Panoramax, Mapillary)."""

from __future__ import annotations

from backend.schemas.investigation import VerificationLinks


def build_verification_links(
    lat: float,
    lng: float,
    heading_deg: float | None = None,
) -> VerificationLinks:
    """Génère les 5 liens directs de vérification géospatiale pour un point (lat, lng)."""
    lat_s = f"{lat:.6f}"
    lng_s = f"{lng:.6f}"
    heading_param = f"&heading={heading_deg:.1f}" if heading_deg is not None else ""

    return VerificationLinks(
        google_maps=f"https://www.google.com/maps/search/?api=1&query={lat_s},{lng_s}",
        google_street_view=(
            f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={lat_s},{lng_s}{heading_param}"
        ),
        openstreetmap=f"https://www.openstreetmap.org/?mlat={lat_s}&mlon={lng_s}#map=18/{lat_s}/{lng_s}",
        panoramax=f"https://api.panoramax.xyz/#focus=map&map=18/{lat_s}/{lng_s}",
        mapillary=f"https://www.mapillary.com/app/?lat={lat_s}&lng={lng_s}&z=17",
    )
