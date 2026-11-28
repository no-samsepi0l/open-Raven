"""Calculateur astronomique solaire pur Python (inspiré de Bellingcat Shadow Finder, 0 dépendance)."""

from __future__ import annotations

import math
from datetime import datetime, timezone


def parse_exif_datetime(dt_str: str | None) -> datetime | None:
    """Parse un horodatage EXIF ('YYYY:MM:DD HH:MM:SS' ou ISO) en datetime."""
    if not dt_str:
        return None
    cleaned = dt_str.strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(cleaned[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def compute_solar_position(lat: float, lng: float, dt_utc: datetime) -> tuple[float, float]:
    """
    Calcule (azimuth_deg [0..360 depuis le Nord], elevation_deg [-90..90]) selon les équations NOAA.
    Permet de vérifier si l'orientation des ombres concorde avec une ville/rue candidate.
    """
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt_utc.astimezone(timezone.utc)

    day_of_year = dt_utc.timetuple().tm_yday
    hour_float = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0

    gamma = 2.0 * math.pi / 365.0 * (day_of_year - 1 + (hour_float - 12.0) / 24.0)

    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )

    time_offset = eqtime + 4.0 * lng
    tst = hour_float * 60.0 + time_offset
    ha_deg = (tst / 4.0) - 180.0
    ha = math.radians(ha_deg)
    lat_rad = math.radians(lat)

    cos_zenith = math.sin(lat_rad) * math.sin(decl) + math.cos(lat_rad) * math.cos(decl) * math.cos(ha)
    cos_zenith = max(-1.0, min(1.0, cos_zenith))
    zenith = math.acos(cos_zenith)
    elevation_deg = 90.0 - math.degrees(zenith)

    denom = math.cos(lat_rad) * math.sin(zenith)
    if abs(denom) < 1e-6:
        azimuth_deg = 180.0 if lat >= 0 else 0.0
    else:
        cos_az = (math.sin(lat_rad) * math.cos(zenith) - math.sin(decl)) / denom
        cos_az = max(-1.0, min(1.0, cos_az))
        az_base = math.degrees(math.acos(cos_az))
        azimuth_deg = (az_base + 180.0) % 360.0 if ha_deg > 0 else (540.0 - az_base) % 360.0

    return round(azimuth_deg, 1), round(elevation_deg, 1)
