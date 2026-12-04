"""Pure-Python solar astronomical calculator (inspired by Bellingcat Shadow Finder, zero dependencies)."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

_TZ_OFFSET_RE = re.compile(r"^([+-])(\d{2}):?(\d{2})$")


def _parse_tz_offset(offset_str: str | None) -> timezone | None:
    if not offset_str:
        return None
    s = offset_str.strip().upper()
    if s == "Z":
        return timezone.utc
    m = _TZ_OFFSET_RE.match(s)
    if not m:
        return None
    sign = 1 if m.group(1) == "+" else -1
    hours = int(m.group(2))
    mins = int(m.group(3))
    if hours > 14 or mins >= 60:
        return None
    return timezone(timedelta(minutes=sign * (hours * 60 + mins)))


def parse_exif_datetime(
    dt_str: str | None,
    offset_str: str | None = None,
) -> datetime | None:
    """
    Parses an EXIF timestamp ('YYYY:MM:DD HH:MM:SS' or ISO) into a `datetime`.
    - If an explicit timezone offset is present (`OffsetTimeOriginal` or ISO suffix `+02:00`/`Z`),
      returns an exact timezone-aware `datetime`.
    - Otherwise (most cameras record LOCAL time without a timezone),
      returns a NAIVE `datetime` (`tzinfo=None`) so we do NOT falsely assume UTC.
    """
    if not dt_str:
        return None
    cleaned = dt_str.strip()
    explicit_tz = _parse_tz_offset(offset_str)
    if explicit_tz is None and len(cleaned) > 19:
        tail = cleaned[19:].strip()
        explicit_tz = _parse_tz_offset(tail)

    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(cleaned[:19], fmt)
            return dt.replace(tzinfo=explicit_tz) if explicit_tz is not None else dt
        except ValueError:
            continue
    return None


def compute_solar_position(
    lat: float,
    lng: float,
    dt_utc: datetime,
    *,
    assume_local_solar_tz: bool = True,
) -> tuple[float, float]:
    """
    Computes (azimuth_deg [0..360 from North], elevation_deg [-90..90]) using NOAA solar equations.
    - If `dt_utc` already has `tzinfo`, converts it accurately to UTC.
    - If `dt_utc` is naive (`tzinfo=None`, camera EXIF local time) and `assume_local_solar_tz=True`,
      estimates the local standard timezone (`round(lng / 15.0)`) to avoid up to 180° azimuth error.
    """
    if dt_utc.tzinfo is None:
        if assume_local_solar_tz:
            approx_tz_hours = max(-12, min(14, int(round(lng / 15.0))))
            dt_utc = (dt_utc - timedelta(hours=approx_tz_hours)).replace(tzinfo=timezone.utc)
        else:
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


def compute_solar_elevation_range(
    lat: float,
    lng: float,
    dt: datetime,
    tz_uncertain_hours: float = 1.5,
    *,
    assume_local_solar_tz: bool = True,
) -> dict[str, Any]:
    """
    Evaluate solar azimuth and elevation across a plausible timezone uncertainty window.
    - When `dt.tzinfo is not None`, evaluates only the exact timezone-aware timestamp.
    - When `dt.tzinfo is None` (naive local EXIF time), evaluates `[dt - tz_uncertain_hours, ..., dt, ..., dt + tz_uncertain_hours]`
      (default ±1.5h) to account for DST and political timezone offsets (e.g., China, Spain, France).
    """
    uncertain = dt.tzinfo is None and float(tz_uncertain_hours) > 0.0
    if uncertain:
        span = abs(float(tz_uncertain_hours))
        offsets_h = (-span, -span * 0.5, 0.0, span * 0.5, span)
    else:
        offsets_h = (0.0,)

    samples: list[dict[str, float]] = []
    nominal_az = 0.0
    nominal_el = 0.0
    for off_h in offsets_h:
        shifted_dt = dt + timedelta(hours=off_h) if off_h != 0.0 else dt
        az, el = compute_solar_position(lat, lng, shifted_dt, assume_local_solar_tz=assume_local_solar_tz)
        if off_h == 0.0:
            nominal_az = az
            nominal_el = el
        samples.append(
            {
                "offset_hours": round(off_h, 2),
                "azimuth_deg": az,
                "elevation_deg": el,
            }
        )

    elevs = [s["elevation_deg"] for s in samples]
    return {
        "min_elevation_deg": round(min(elevs), 1),
        "max_elevation_deg": round(max(elevs), 1),
        "nominal_elevation_deg": nominal_el,
        "nominal_azimuth_deg": nominal_az,
        "tz_uncertain": uncertain,
        "tz_uncertain_hours": round(abs(float(tz_uncertain_hours)), 2) if uncertain else 0.0,
        "samples": samples,
    }
