"""Validateur de sécurité strict pour toute requête Overpass QL avant exécution."""

from __future__ import annotations

import re

MAX_BBOX_SPAN_DEG = 0.5  # ~55 km max pour empêcher les requêtes planétaires
MAX_AROUND_RADIUS_M = 5000.0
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
    """Levée lorsqu'une requête Overpass QL viole les garde-fous de sécurité."""


def _validate_bbox_coords(south: float, west: float, north: float, east: float) -> None:
    if not (-90.0 <= south < north <= 90.0 and -180.0 <= west < east <= 180.0):
        raise OverpassValidationError(
            f"Coordonnées bbox invalides : ({south}, {west}, {north}, {east})."
        )
    if (north - south) > MAX_BBOX_SPAN_DEG or (east - west) > MAX_BBOX_SPAN_DEG:
        raise OverpassValidationError(
            f"Emprise bbox trop large (max {MAX_BBOX_SPAN_DEG}° par côté) : "
            f"dlat={north - south:.3f}°, dlng={east - west:.3f}°."
        )


def validate_overpass_ql(query_ql: str) -> str:
    """
    Valide strictement une requête Overpass QL avant exécution réseau :
    1. En-tête `[out:json]` et `[timeout:15]` obligatoires (timeout <= 15s).
    2. Présence obligatoire d'une `bbox` bornée (<= 0.5° par côté) OU d'un filtre `around:` borné (<= 5000 m).
    3. Terminaison explicite `out center 25;` (limite obligatoire <= 25).
    """
    cleaned = query_ql.strip()
    if not cleaned:
        raise OverpassValidationError("Requête Overpass QL vide.")

    # 1. [out:json] & [timeout:15]
    if not _OUT_JSON_RE.search(cleaned):
        raise OverpassValidationError("La requête Overpass QL doit contenir `[out:json]`.")

    timeout_match = _TIMEOUT_RE.search(cleaned)
    if not timeout_match:
        raise OverpassValidationError("La requête Overpass QL doit contenir `[timeout:15]`.")
    timeout_val = int(timeout_match.group(1))
    if timeout_val <= 0 or timeout_val > REQUIRED_TIMEOUT_S:
        raise OverpassValidationError(
            f"Timeout Overpass invalide ({timeout_val}s) : doit être compris entre 1 et {REQUIRED_TIMEOUT_S}s (`[timeout:15]`)."
        )

    # 2. Filtre spatial borné obligatoire : bbox OU around:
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
            raise OverpassValidationError(f"Coordonnées around: invalides ({lat}, {lng}).")
        if radius_m <= 0 or radius_m > MAX_AROUND_RADIUS_M:
            raise OverpassValidationError(
                f"Rayon around: trop grand ({radius_m} m) — maximum autorisé : {int(MAX_AROUND_RADIUS_M)} m."
            )
        has_bounded_spatial_filter = True

    if not has_bounded_spatial_filter:
        raise OverpassValidationError(
            "Requête Overpass rejetée : un filtre spatial borné (`bbox` ou `around:R,lat,lng`) est obligatoire."
        )

    # 3. Limite explicite out center 25;
    out_matches = list(_OUT_CENTER_LIMIT_RE.finditer(cleaned))
    if not out_matches:
        raise OverpassValidationError(
            "Requête Overpass rejetée : doit se terminer par une sortie bornée `out center 25;`."
        )
    limit_val = int(out_matches[-1].group(1))
    if limit_val <= 0 or limit_val > MAX_OUT_LIMIT:
        raise OverpassValidationError(
            f"Limite Overpass trop élevée ({limit_val}) : maximum autorisé `out center {MAX_OUT_LIMIT};`."
        )

    # Interdit les clauses non bornées `out body;` ou `out geom;`
    if re.search(r"\bout\s+(?:body|geom|meta)\s*;", cleaned, re.IGNORECASE):
        raise OverpassValidationError(
            "Requête Overpass rejetée : `out body;`, `out geom;` et `out meta;` sans limite sont interdits."
        )

    return cleaned
