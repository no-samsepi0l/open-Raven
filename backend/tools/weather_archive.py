"""Historical weather archive batch verifier (Open-Meteo $0, no API key, 600 req/min) & ShadowFinder band evaluator."""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any, Literal

import httpx

from backend.tools.solar_calc import compute_solar_elevation_range, compute_solar_position, parse_exif_datetime

logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_ISO_DATE_RE = re.compile(r"(\d{4})[-:/](\d{2})[-:/](\d{2})")

ObservedSkyCondition = Literal[
    "clear_sunny",
    "partly_cloudy",
    "overcast",
    "rain_wet",
    "snow_ground",
    "unknown",
]


def _normalize_iso_date(raw: str) -> str | None:
    m = _ISO_DATE_RE.search(raw.strip())
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1940 <= y <= 2035 and 1 <= mo <= 12 and 1 <= d <= 31):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def score_weather_observation(
    *,
    observed_condition: ObservedSkyCondition,
    cloud_cover_pct: float | None,
    precipitation_mm: float | None,
    snow_depth_m: float | None,
    temperature_c: float | None,
) -> tuple[str, float, str]:
    """
    Compare archived meteorological measurements against visual photo weather clues.
    Returns `(verdict, consistency_score_0_1, explanation)`.
    """
    cc = cloud_cover_pct if cloud_cover_pct is not None else 50.0
    precip = precipitation_mm if precipitation_mm is not None else 0.0
    snow = snow_depth_m if snow_depth_m is not None else 0.0
    temp = temperature_c

    if observed_condition == "clear_sunny":
        if cc <= 35.0 and precip <= 0.1:
            return "CONSISTENT", 0.95, f"Clear sky ({cc:.0f}% cloud, {precip:.1f} mm precip) matches hard sunlight/shadows."
        if cc <= 70.0 and precip <= 0.3:
            return "PLAUSIBLE", 0.65, f"Partial clouds ({cc:.0f}%) — sunlit breaks plausible."
        return (
            "CONTRADICTED",
            0.12,
            f"Heavy overcast/precipitation ({cc:.0f}% cloud, {precip:.1f} mm) contradicts clear blue sky / hard shadows.",
        )

    if observed_condition == "partly_cloudy":
        if 15.0 <= cc <= 88.0 and precip <= 1.0:
            return "CONSISTENT", 0.88, f"Partly cloudy ({cc:.0f}% cloud) matches photo lighting."
        return "PLAUSIBLE", 0.58, f"Cloud cover {cc:.0f}%, precip {precip:.1f} mm — moderately plausible."

    if observed_condition == "overcast":
        if cc >= 65.0:
            return "CONSISTENT", 0.92, f"Overcast archive ({cc:.0f}% cloud) matches diffused flat lighting."
        if cc >= 35.0:
            return "PLAUSIBLE", 0.55, f"Moderate cloud cover ({cc:.0f}%)."
        return "CONTRADICTED", 0.18, f"Clear sky ({cc:.0f}% cloud) contradicts heavily overcast photo."

    if observed_condition == "rain_wet":
        if precip >= 0.2 or cc >= 70.0:
            return "CONSISTENT", 0.92, f"Precipitation ({precip:.1f} mm) / {cc:.0f}% cloud matches wet/rainy scene."
        if cc >= 40.0:
            return "PLAUSIBLE", 0.50, f"Dry hour ({precip:.1f} mm) with {cc:.0f}% cloud — post-shower possible."
        return "CONTRADICTED", 0.15, f"Clear dry weather ({cc:.0f}% cloud, 0 mm rain) contradicts rainy scene."

    if observed_condition == "snow_ground":
        if snow >= 0.01 or (temp is not None and temp <= 2.5):
            return "CONSISTENT", 0.94, f"Snow depth {snow * 100:.0f} cm / temp {temp}°C matches snowy ground."
        if temp is not None and temp >= 10.0 and snow < 0.005:
            return "CONTRADICTED", 0.08, f"Warm ({temp:.1f}°C) with 0 cm snow depth contradicts snow on ground."
        return "PLAUSIBLE", 0.50, f"Borderline snow conditions (snow={snow * 100:.0f} cm, temp={temp}°C)."

    return "UNKNOWN", 0.5, f"Archive snapshot: {cc:.0f}% cloud, {precip:.1f} mm precip, {snow * 100:.0f} cm snow, {temp}°C."


async def verify_historical_weather_batch(
    *,
    candidates: list[dict[str, Any]],
    date_iso: str,
    hour_local: int | None = None,
    observed_condition: ObservedSkyCondition = "unknown",
    user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)",
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """
    Query Open-Meteo Historical Archive in ONE single batch HTTP call for up to 30 candidate
    locations on `date_iso` (YYYY-MM-DD) and verify whether archived cloud cover, precipitation,
    snow depth, and temperature match or contradict the photographed scene.
    """
    t0 = time.monotonic()
    norm_date = _normalize_iso_date(date_iso)
    if norm_date is None:
        return {
            "available": False,
            "error": f"Invalid date '{date_iso}' — expected YYYY-MM-DD.",
            "results": [],
            "duration_ms": 0,
        }

    valid_cands: list[dict[str, Any]] = []
    for c in candidates[:30]:
        try:
            lat = float(c["lat"])
            lng = float(c["lng"])
            if -90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0:
                valid_cands.append(
                    {
                        "label": str(c.get("label") or f"{lat:.4f},{lng:.4f}"),
                        "lat": round(lat, 5),
                        "lng": round(lng, 5),
                    }
                )
        except Exception:
            continue

    if not valid_cands:
        return {"available": False, "error": "No valid candidate coordinates provided.", "results": [], "duration_ms": 0}

    lat_param = ",".join(f"{c['lat']:.5f}" for c in valid_cands)
    lng_param = ",".join(f"{c['lng']:.5f}" for c in valid_cands)
    params = {
        "latitude": lat_param,
        "longitude": lng_param,
        "start_date": norm_date,
        "end_date": norm_date,
        "hourly": "temperature_2m,precipitation,cloud_cover,snow_depth,direct_radiation",
        "timezone": "auto",
    }

    try:
        if http_client is not None:
            resp = await http_client.get(OPEN_METEO_ARCHIVE_URL, params=params)
        else:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(10.0, connect=4.5),
                headers={"User-Agent": user_agent},
            ) as client:
                resp = await client.get(OPEN_METEO_ARCHIVE_URL, params=params)
        if resp.status_code != 200:
            return {
                "available": False,
                "error": f"Open-Meteo HTTP {resp.status_code}: {resp.text[:160]}",
                "results": [],
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
        raw_payload = resp.json()
    except Exception as exc:
        logger.debug("Open-Meteo batch archive failed: %s", exc)
        return {
            "available": False,
            "error": str(exc),
            "results": [],
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    # Open-Meteo returns a single dict for 1 coordinate, or a JSON list for >= 2 coordinates
    payload_list: list[dict[str, Any]] = (
        raw_payload if isinstance(raw_payload, list) else ([raw_payload] if isinstance(raw_payload, dict) else [])
    )
    target_hr = max(0, min(23, int(hour_local))) if hour_local is not None else 12

    results: list[dict[str, Any]] = []
    for cand, item in zip(valid_cands, payload_list, strict=False):
        hourly = item.get("hourly") or {}
        times = hourly.get("time") or []
        temps = hourly.get("temperature_2m") or []
        precips = hourly.get("precipitation") or []
        clouds = hourly.get("cloud_cover") or []
        snows = hourly.get("snow_depth") or []
        rads = hourly.get("direct_radiation") or []

        def _pick(arr: list[Any], idx: int) -> float | None:
            if not arr:
                return None
            val = arr[min(idx, len(arr) - 1)]
            return float(val) if val is not None else None

        if hour_local is not None:
            cc = _pick(clouds, target_hr)
            pr = _pick(precips, target_hr)
            sn = _pick(snows, target_hr)
            tp = _pick(temps, target_hr)
            rd = _pick(rads, target_hr)
        else:
            # Daytime window (09:00..16:00 local) when exact capture hour is unknown
            day_idxs = [i for i in range(9, min(17, len(times)))] or [min(12, max(0, len(clouds) - 1))]
            cc_vals = [float(clouds[i]) for i in day_idxs if i < len(clouds) and clouds[i] is not None]
            pr_vals = [float(precips[i]) for i in day_idxs if i < len(precips) and precips[i] is not None]
            sn_vals = [float(snows[i]) for i in day_idxs if i < len(snows) and snows[i] is not None]
            tp_vals = [float(temps[i]) for i in day_idxs if i < len(temps) and temps[i] is not None]
            rd_vals = [float(rads[i]) for i in day_idxs if i < len(rads) and rads[i] is not None]
            cc = sum(cc_vals) / len(cc_vals) if cc_vals else None
            pr = sum(pr_vals) if pr_vals else None
            sn = max(sn_vals) if sn_vals else None
            tp = sum(tp_vals) / len(tp_vals) if tp_vals else None
            rd = max(rd_vals) if rd_vals else None

        verdict, score, note = score_weather_observation(
            observed_condition=observed_condition,
            cloud_cover_pct=cc,
            precipitation_mm=pr,
            snow_depth_m=sn,
            temperature_c=tp,
        )
        results.append(
            {
                "label": cand["label"],
                "lat": cand["lat"],
                "lng": cand["lng"],
                "verdict": verdict,
                "consistency_score": round(score, 3),
                "cloud_cover_pct": round(cc, 1) if cc is not None else None,
                "precipitation_mm": round(pr, 2) if pr is not None else None,
                "snow_depth_cm": round(sn * 100.0, 1) if sn is not None else None,
                "temperature_c": round(tp, 1) if tp is not None else None,
                "direct_radiation_wm2": round(rd, 1) if rd is not None else None,
                "explanation": note,
            }
        )

    results.sort(key=lambda r: float(r["consistency_score"]), reverse=True)
    return {
        "available": True,
        "date": norm_date,
        "hour_local": hour_local,
        "observed_condition": observed_condition,
        "candidates_checked": len(results),
        "results": results,
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }


def evaluate_shadow_ratio_band(
    *,
    candidates: list[dict[str, Any]],
    datetime_str: str,
    observed_shadow_ratio: float,
    utc_offset_str: str | None = None,
) -> list[dict[str, Any]]:
    """
    Bellingcat ShadowFinder geometric inversion:
    Given an observed `shadow_length / object_height` ratio (`observed_shadow_ratio > 0`) and
    EXIF capture timestamp, compute the exact NOAA solar elevation at each candidate and check
    whether `1 / tan(elevation)` matches the observed shadow length!
    """
    if observed_shadow_ratio <= 0.05 or observed_shadow_ratio > 25.0:
        return []
    dt_val = parse_exif_datetime(datetime_str, offset_str=utc_offset_str)
    if dt_val is None:
        return []
    observed_elev_deg = math.degrees(math.atan2(1.0, float(observed_shadow_ratio)))
    evaluated: list[dict[str, Any]] = []
    for c in candidates[:25]:
        try:
            lat = float(c["lat"])
            lng = float(c["lng"])
        except Exception:
            continue

        label = str(c.get("label") or f"{lat:.4f},{lng:.4f}")
        if dt_val.tzinfo is not None:
            # Explicit timezone offset provided: exact single-timestamp evaluation
            solar_az, sim_elev = compute_solar_position(lat, lng, dt_val)
            if sim_elev <= 1.0:
                evaluated.append(
                    {
                        "label": label,
                        "lat": lat,
                        "lng": lng,
                        "simulated_elevation_deg": round(sim_elev, 2),
                        "observed_elevation_deg": round(observed_elev_deg, 2),
                        "verdict": "CONTRADICTED",
                        "explanation": "Sun below horizon at this timestamp — sharp shadows impossible.",
                    }
                )
                continue
            err_deg = abs(sim_elev - observed_elev_deg)
            sim_ratio = 1.0 / math.tan(math.radians(sim_elev))
            verdict = "CONSISTENT" if err_deg <= 8.0 else ("PLAUSIBLE" if err_deg <= 16.0 else "CONTRADICTED")
            evaluated.append(
                {
                    "label": label,
                    "lat": lat,
                    "lng": lng,
                    "simulated_elevation_deg": round(sim_elev, 2),
                    "observed_elevation_deg": round(observed_elev_deg, 2),
                    "simulated_shadow_ratio": round(sim_ratio, 2),
                    "solar_azimuth_deg": round(solar_az, 1),
                    "elevation_error_deg": round(err_deg, 2),
                    "verdict": verdict,
                }
            )
            continue

        # Naive local EXIF time (offset_str is None): evaluate across ±1.5h timezone/DST window
        elev_range = compute_solar_elevation_range(lat, lng, dt_val, tz_uncertain_hours=1.5)
        min_elev = float(elev_range["min_elevation_deg"])
        max_elev = float(elev_range["max_elevation_deg"])
        if max_elev <= 1.0:
            evaluated.append(
                {
                    "label": label,
                    "lat": lat,
                    "lng": lng,
                    "simulated_elevation_deg": round(float(elev_range["nominal_elevation_deg"]), 2),
                    "simulated_elevation_range_deg": [round(min_elev, 2), round(max_elev, 2)],
                    "observed_elevation_deg": round(observed_elev_deg, 2),
                    "tz_uncertain_hours": float(elev_range["tz_uncertain_hours"]),
                    "verdict": "CONTRADICTED",
                    "explanation": "Sun below horizon across the full ±1.5h timezone window — sharp shadows impossible.",
                }
            )
            continue

        above_horizon = [s for s in elev_range["samples"] if float(s["elevation_deg"]) > 1.0]
        best_sample = min(above_horizon, key=lambda s: abs(float(s["elevation_deg"]) - observed_elev_deg))
        sim_elev = float(best_sample["elevation_deg"])
        solar_az = float(best_sample["azimuth_deg"])
        if min_elev <= observed_elev_deg <= max_elev:
            err_deg = 0.0
        else:
            err_deg = min(abs(observed_elev_deg - min_elev), abs(observed_elev_deg - max_elev))
        sim_ratio = 1.0 / math.tan(math.radians(sim_elev))
        verdict = "CONSISTENT" if err_deg <= 8.0 else ("PLAUSIBLE" if err_deg <= 16.0 else "CONTRADICTED")
        evaluated.append(
            {
                "label": label,
                "lat": lat,
                "lng": lng,
                "simulated_elevation_deg": round(sim_elev, 2),
                "simulated_elevation_range_deg": [round(min_elev, 2), round(max_elev, 2)],
                "observed_elevation_deg": round(observed_elev_deg, 2),
                "simulated_shadow_ratio": round(sim_ratio, 2),
                "solar_azimuth_deg": round(solar_az, 1),
                "elevation_error_deg": round(err_deg, 2),
                "tz_uncertain_hours": float(elev_range["tz_uncertain_hours"]),
                "verdict": verdict,
            }
        )
    evaluated.sort(key=lambda item: float(item.get("elevation_error_deg", 99.0)))
    return evaluated
