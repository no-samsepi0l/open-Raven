"""Strict security validator for every Overpass QL query before execution."""

from __future__ import annotations

import re

MAX_BBOX_SPAN_DEG = 0.5  # ~55 km max to prevent planet-wide queries
MAX_AROUND_RADIUS_M = 15000.0  # 15 km max (supports Cycle 2 district queries cleanly)
REQUIRED_TIMEOUT_S = 15
MAX_OUT_LIMIT = 25

_TIMEOUT_RE = re.compile(r"\[\s*timeout\s*:\s*(\d+)\s*\]", re.IGNORECASE)
_OUT_JSON_RE = re.compile(r"\[\s*out\s*:\s*json\s*\]", re.IGNORECASE)
_BBOX_HEADER_RE = re.compile(
    r"\[\s*bbox\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
    re.IGNORECASE,
)
_INLINE_BBOX_RE = re.compile(
    r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
)
_AROUND_RE = re.compile(
    r"\(\s*around\s*:\s*(\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)",
    re.IGNORECASE,
)
_OUT_CENTER_LIMIT_RE = re.compile(
    r"\bout\s+center\s+(\d+)\s*;",
    re.IGNORECASE,
)


class OverpassValidationError(ValueError):
    """Raised when an Overpass QL query violates safety guardrails."""


def _validate_bbox_coords(south: float, west: float, north: float, east: float) -> None:
    if not (-90.0 <= south < north <= 90.0 and -180.0 <= west < east <= 180.0):
        raise OverpassValidationError(
            f"Invalid bbox coordinates: ({south}, {west}, {north}, {east})."
        )
    if (north - south) > MAX_BBOX_SPAN_DEG or (east - west) > MAX_BBOX_SPAN_DEG:
        raise OverpassValidationError(
            f"Bbox span too large (max {MAX_BBOX_SPAN_DEG}° per side): "
            f"dlat={north - south:.3f}°, dlng={east - west:.3f}°."
        )


def validate_overpass_ql(query_ql: str) -> str:
    """
    Strictly validates an Overpass QL query before network execution:
    1. Mandatory `[out:json]` and `[timeout:15]` headers (timeout <= 15s).
    2. Mandatory bounded `bbox` (<= 0.5° per side) OR bounded `around:` filter (<= 15000 m).
    3. Explicit `out center 25;` termination (mandatory limit <= 25).
    """
    cleaned = query_ql.strip()
    if not cleaned:
        raise OverpassValidationError("Empty Overpass QL query.")

    # 1. [out:json] & [timeout:15]
    if not _OUT_JSON_RE.search(cleaned):
        raise OverpassValidationError("Overpass QL query must include `[out:json]`.")

    timeout_match = _TIMEOUT_RE.search(cleaned)
    if not timeout_match:
        raise OverpassValidationError("Overpass QL query must include `[timeout:15]`.")
    timeout_val = int(timeout_match.group(1))
    if timeout_val <= 0 or timeout_val > REQUIRED_TIMEOUT_S:
        raise OverpassValidationError(
            f"Invalid Overpass timeout ({timeout_val}s): must be between 1 and {REQUIRED_TIMEOUT_S}s (`[timeout:15]`)."
        )

    # 2. Mandatory bounded spatial filter: bbox OR around:
    has_bounded_spatial_filter = False

    for match in _BBOX_HEADER_RE.finditer(cleaned):
        s, w, n, e = (float(match.group(i)) for i in range(1, 5))
        _validate_bbox_coords(s, w, n, e)
        has_bounded_spatial_filter = True

    for match in _INLINE_BBOX_RE.finditer(cleaned):
        s, w, n, e = (float(match.group(i)) for i in range(1, 5))
        _validate_bbox_coords(s, w, n, e)
        has_bounded_spatial_filter = True

    for match in _AROUND_RE.finditer(cleaned):
        radius_m = float(match.group(1))
        lat = float(match.group(2))
        lng = float(match.group(3))
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
            raise OverpassValidationError(f"Invalid around: coordinates ({lat}, {lng}).")
        if radius_m <= 0 or radius_m > MAX_AROUND_RADIUS_M:
            raise OverpassValidationError(
                f"around: radius too large ({radius_m} m) — maximum allowed: {int(MAX_AROUND_RADIUS_M)} m."
            )
        has_bounded_spatial_filter = True

    if not has_bounded_spatial_filter:
        raise OverpassValidationError(
            "Overpass query rejected: a bounded spatial filter (`bbox` or `around:R,lat,lng`) is required."
        )

    # 3. Explicit out center 25; limit
    out_matches = list(_OUT_CENTER_LIMIT_RE.finditer(cleaned))
    if not out_matches:
        raise OverpassValidationError(
            "Overpass query rejected: must end with a bounded `out center 25;` output."
        )
    limit_val = int(out_matches[-1].group(1))
    if limit_val <= 0 or limit_val > MAX_OUT_LIMIT:
        raise OverpassValidationError(
            f"Overpass output limit too high ({limit_val}): maximum allowed is `out center {MAX_OUT_LIMIT};`."
        )

    # Reject unbounded `out body;`, `out geom;`, or `out meta;` clauses
    if re.search(r"\bout\s+(?:body|geom|meta)\s*;", cleaned, re.IGNORECASE):
        raise OverpassValidationError(
            "Overpass query rejected: unbounded `out body;`, `out geom;`, and `out meta;` are forbidden."
        )

    return cleaned
