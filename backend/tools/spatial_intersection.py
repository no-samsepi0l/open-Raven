"""Moteur déterministe d'intersection spatiale multi-indices (méthode d'élimination par convergence type GeoSpy)."""

from __future__ import annotations

import math

from backend.providers.base import haversine_m
from backend.schemas.investigation import ClueConvergenceZone, ClueFootprintZone, VisualClue


def _dist_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    return haversine_m(lat1, lng1, lat2, lng2) / 1000.0


def _interpolate_geodesic_approx(
    lat1: float,
    lng1: float,
    lat2: float,
    lng2: float,
    t: float,
) -> tuple[float, float]:
    """Interpolation sphérique rapide sur [0, 1] gérant proprement le passage ±180°."""
    lat = lat1 + (lat2 - lat1) * t
    dlng = ((lng2 - lng1 + 540.0) % 360.0) - 180.0
    lng = ((lng1 + dlng * t + 540.0) % 360.0) - 180.0
    return max(-89.9, min(89.9, lat)), lng


def compute_clue_zone_intersections(
    clues: list[VisualClue],
    *,
    top_k: int = 3,
) -> list[ClueConvergenceZone]:
    """
    Calcule les zones géographiques où le maximum d'éléments indépendants (flore, sol, poteaux,
    marquages, architecture, climat...) se recoupent simultanément, en pénalisant les capitales
    ou villes qui contredisent les indices physiques locaux.
    """
    zoned_clues = [c for c in clues if c.regional_zones]
    total_zoned = len(zoned_clues)
    if total_zoned == 0:
        return []

    all_zones: list[tuple[VisualClue, ClueFootprintZone]] = [
        (clue, z) for clue in zoned_clues for z in clue.regional_zones
    ]

    # 1. Construction des points candidats : centres de toutes les zones + intersections deux-à-deux
    seed_points: list[tuple[float, float, str]] = [
        (z.center_lat, z.center_lng, z.label) for _, z in all_zones
    ]

    for i in range(len(all_zones)):
        _, za = all_zones[i]
        for j in range(i + 1, len(all_zones)):
            _, zb = all_zones[j]
            d = _dist_km(za.center_lat, za.center_lng, zb.center_lat, zb.center_lng)
            if d <= 0.5 or d > (za.radius_km + zb.radius_km) * 1.15:
                continue
            # Le point d'intersection optimal est attiré vers le cercle le plus précis (plus petit rayon)
            t = za.radius_km / max(1.0, za.radius_km + zb.radius_km)
            # Si le petit cercle est inclus dans le grand, son propre centre est déjà dans seed_points ;
            # sinon on ajoute le point de recouvrement pondéré
            ilat, ilng = _interpolate_geodesic_approx(
                za.center_lat, za.center_lng, zb.center_lat, zb.center_lng, t
            )
            label = zb.label if zb.radius_km <= za.radius_km else za.label
            seed_points.append((ilat, ilng, label))

    def _evaluate_point(lat: float, lng: float) -> tuple[float, list[VisualClue], list[str], list[float], str]:
        raw_score = 0.0
        matched: list[VisualClue] = []
        contradicted_labels: list[str] = []
        matched_radii: list[float] = []
        tightest_label = ""
        tightest_r = float("inf")

        for clue in zoned_clues:
            # Pour un indice multi-zones (ex. espèce présente dans 2 régions), on retient la zone la plus proche
            best_z = min(
                clue.regional_zones,
                key=lambda z: _dist_km(lat, lng, z.center_lat, z.center_lng) / max(1.0, z.radius_km),
            )
            dist = _dist_km(lat, lng, best_z.center_lat, best_z.center_lng)
            ratio = dist / max(1.0, best_z.radius_km)

            if ratio <= 1.15:
                matched.append(clue)
                matched_radii.append(best_z.radius_km)
                if best_z.radius_km < tightest_r:
                    tightest_r = best_z.radius_km
                    tightest_label = best_z.label

                # Noyau gaussien doux + prime aux zones régionales précises (évite la domination d'un continent flou)
                gaussian = math.exp(-0.42 * (ratio**2))
                precision_boost = 1.0 + 0.35 / math.log10(max(12.0, best_z.radius_km))
                raw_score += clue.confidence * best_z.specificity_weight * gaussian * precision_boost
            elif ratio > 1.65 and clue.confidence >= 0.72 and best_z.specificity_weight >= 0.6:
                contradicted_labels.append(clue.label)
                raw_score -= 0.16 * clue.confidence * best_z.specificity_weight

        return raw_score, matched, contradicted_labels, matched_radii, tightest_label

    # 2. Raffinement par micro-grille locale autour des meilleurs germes initiaux
    scored_seeds = [
        (lat, lng, lbl, *_evaluate_point(lat, lng)) for (lat, lng, lbl) in seed_points
    ]
    scored_seeds.sort(key=lambda item: (len(item[4]), item[3]), reverse=True)

    refined_candidates = list(scored_seeds)
    for seed in scored_seeds[:4]:
        slat, slng, slbl, _, _, _, sradii, _ = seed
        step_km = max(8.0, min(60.0, (min(sradii) if sradii else 80.0) * 0.25))
        dlat = step_km / 111.32
        dlng = step_km / max(20.0, 111.32 * math.cos(math.radians(slat)))
        for gi in (-1, 0, 1):
            for gj in (-1, 0, 1):
                if gi == 0 and gj == 0:
                    continue
                glat = max(-89.5, min(89.5, slat + gi * dlat))
                glng = ((slng + gj * dlng + 540.0) % 360.0) - 180.0
                refined_candidates.append((glat, glng, slbl, *_evaluate_point(glat, glng)))

    refined_candidates.sort(key=lambda item: (item[3], len(item[4])), reverse=True)

    # Borne théorique max pour normaliser le score sur [0, 1]
    max_possible = sum(
        c.confidence
        * max(z.specificity_weight for z in c.regional_zones)
        * (1.0 + 0.35 / math.log10(max(12.0, min(z.radius_km for z in c.regional_zones))))
        for c in zoned_clues
    )
    max_possible = max(0.5, max_possible)

    # 3. Extraction des K pics de convergence géographiquement distincts
    results: list[ClueConvergenceZone] = []
    for item in refined_candidates:
        lat, lng, fallback_lbl, raw_sc, matched, contradicted, radii, tight_lbl = item
        if not matched or raw_sc <= 0.0:
            continue

        min_r = min(radii) if radii else 100.0
        # Resserrement par recoupement d'indices indépendants
        effective_r = max(5.0, round(min_r / math.sqrt(max(1.0, len(matched) * 0.65)), 1))

        too_close = any(
            _dist_km(lat, lng, existing.center_lat, existing.center_lng)
            < max(25.0, min(effective_r, existing.effective_radius_km) * 0.85)
            for existing in results
        )
        if too_close:
            continue

        norm_score = max(0.05, min(0.99, round(raw_sc / max_possible, 3)))
        results.append(
            ClueConvergenceZone(
                rank=len(results) + 1,
                label=tight_lbl or fallback_lbl or "Zone de convergence",
                center_lat=round(lat, 5),
                center_lng=round(lng, 5),
                effective_radius_km=effective_r,
                convergence_score=norm_score,
                matched_clues_count=len(matched),
                total_zoned_clues=total_zoned,
                matching_clue_ids=[c.id for c in matched],
                matching_clue_labels=[c.label for c in matched],
                contradicting_clue_labels=contradicted[:5],
            )
        )
        if len(results) >= top_k:
            break

    return results
