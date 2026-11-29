"""Moteur déterministe d'intersection spatiale multi-indices (méthode d'élimination par convergence type GeoSpy)."""

from __future__ import annotations

import math

from backend.providers.base import haversine_m
from backend.schemas.investigation import (
    ClueConvergenceZone,
    ClueFootprintZone,
    ElementEllipseLobe,
    ElementSpatialFootprint,
    IntersectionOverlay,
    VisualClue,
)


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


Point2D = tuple[float, float]


def _ensure_ccw_ring(ring: list[list[float]]) -> list[list[float]]:
    """Garantit une orientation strictement anti-horaire (CCW) requise par MapLibre Globe 3D."""
    if len(ring) < 4:
        return ring
    area2 = 0.0
    for i in range(len(ring) - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        area2 += (x1 * y2) - (x2 * y1)
    if area2 < 0.0:
        rev = list(reversed(ring))
        rev[-1] = list(rev[0])
        return rev
    return ring


def _cross_2d(a: Point2D, b: Point2D, p: Point2D) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _line_intersection_2d(s: Point2D, e: Point2D, a: Point2D, b: Point2D) -> Point2D:
    """Intersection exacte entre le segment S->E et la droite orientée A->B."""
    sx, sy = s
    ex, ey = e
    ax, ay = a
    bx, by = b
    dsx, dsy = ex - sx, ey - sy
    dax, day = bx - ax, by - ay
    denom = dsx * day - dsy * dax
    if abs(denom) < 1e-12:
        return ((sx + ex) * 0.5, (sy + ey) * 0.5)
    t = ((ax - sx) * day - (ay - sy) * dax) / denom
    t = max(0.0, min(1.0, t))
    return (sx + t * dsx, sy + t * dsy)


def _clip_polygon_by_convex_ccw_2d(
    subject: list[Point2D],
    clip: list[Point2D],
) -> list[Point2D]:
    """Algorithme de Sutherland-Hodgman : intersection analytique exacte de deux polygones convexes CCW."""
    if len(subject) < 3 or len(clip) < 3:
        return []
    output = list(subject)
    n_clip = len(clip)
    eps = 1e-11
    for i in range(n_clip):
        a = clip[i]
        b = clip[(i + 1) % n_clip]
        input_list = output
        output = []
        if not input_list:
            return []
        s = input_list[-1]
        s_in = _cross_2d(a, b, s) >= -eps
        for e in input_list:
            e_in = _cross_2d(a, b, e) >= -eps
            if e_in:
                if not s_in:
                    output.append(_line_intersection_2d(s, e, a, b))
                output.append(e)
            elif s_in:
                output.append(_line_intersection_2d(s, e, a, b))
            s = e
            s_in = e_in

    cleaned: list[Point2D] = []
    for pt in output:
        if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-7:
            cleaned.append(pt)
    if len(cleaned) >= 2 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-7:
        cleaned.pop()
    return cleaned if len(cleaned) >= 3 else []


def _intersect_convex_polygons_2d(polygons: list[list[Point2D]]) -> list[Point2D]:
    """Calcule l'intersection exacte P_0 ∩ P_1 ∩ ... ∩ P_k de polygones convexes CCW."""
    if not polygons:
        return []
    current = list(polygons[0])
    for poly in polygons[1:]:
        current = _clip_polygon_by_convex_ccw_2d(current, poly)
        if len(current) < 3:
            return []
    return current


def _polygon_area_and_centroid_2d(poly: list[Point2D]) -> tuple[float, float, float]:
    """Retourne (aire_km2 >= 0, cx_km, cy_km) exacts par la formule du lacet (shoelace)."""
    n = len(poly)
    if n < 3:
        return 0.0, 0.0, 0.0
    area2 = 0.0
    cx6 = 0.0
    cy6 = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        c = x1 * y2 - x2 * y1
        area2 += c
        cx6 += (x1 + x2) * c
        cy6 += (y1 + y2) * c
    if abs(area2) < 1e-10:
        return 0.0, sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n
    return abs(area2) * 0.5, cx6 / (3.0 * area2), cy6 / (3.0 * area2)


def _ellipse_poly_2d(
    cx_km: float,
    cy_km: float,
    semi_major_km: float,
    semi_minor_km: float,
    azimuth_deg: float = 0.0,
    steps: int = 128,
) -> list[Point2D]:
    """Construit un polygone convexe strictement CCW en kilomètres locaux (dx_km, dy_km)."""
    az_rad = math.radians(azimuth_deg)
    sin_az = math.sin(az_rad)
    cos_az = math.cos(az_rad)
    a = max(0.08, semi_major_km)
    b = max(0.08, semi_minor_km)
    pts: list[Point2D] = []
    for i in range(steps):
        theta = (i / steps) * 2.0 * math.pi
        u = a * math.cos(theta)
        v = b * math.sin(theta)
        # Base orthonormée directe (dét = +1) -> orientation strictement CCW
        dx_km = u * sin_az - v * cos_az
        dy_km = u * cos_az + v * sin_az
        pts.append((cx_km + dx_km, cy_km + dy_km))
    return pts


def _poly_2d_to_geojson_ring(
    poly: list[Point2D],
    origin_lat: float,
    origin_lng: float,
    km_per_deg_lat: float,
    km_per_deg_lng: float,
) -> list[list[float]]:
    if len(poly) < 3:
        return []
    ring = [
        [
            round(origin_lng + x / km_per_deg_lng, 6),
            round(max(-84.0, min(84.0, origin_lat + y / km_per_deg_lat)), 6),
        ]
        for x, y in poly
    ]
    ring.append(list(ring[0]))
    return _ensure_ccw_ring(ring)


def _make_raven_short_label(label: str, category: str) -> str:
    """Produit une étiquette courte et épurée façon GeoSpy Raven (majuscules, <= 22 car.)."""
    cleaned = label.strip()
    for sep in ("(", "—", "–", ":", "/"):
        if sep in cleaned:
            head = cleaned.split(sep, 1)[0].strip()
            if len(head) >= 4:
                cleaned = head
    # Supprime les préfixes génériques verbeux tout en gardant le mot-clé discriminant
    words = cleaned.split()
    if len(words) > 2 and words[0].lower() in ("primary", "secondary", "small", "large", "typical", "general"):
        words = words[1:]
    joined = " ".join(words).strip() or category.replace("_", " ").strip() or "CLUE"
    if len(joined) <= 22:
        return joined.upper()
    acc: list[str] = []
    total = 0
    for w in words:
        next_len = total + len(w) + (1 if acc else 0)
        if next_len > 22 and acc:
            break
        acc.append(w)
        total = next_len
    return (" ".join(acc) if acc else joined[:22]).upper()


def build_oriented_ellipse_ring(
    center_lat: float,
    center_lng: float,
    semi_major_km: float,
    semi_minor_km: float,
    azimuth_deg: float = 0.0,
    steps: int = 128,
    ref_lat: float | None = None,
) -> list[list[float]]:
    """Construit un anneau GeoJSON CCW [lng, lat] haute résolution pour une ellipse géographique orientée."""
    km_per_deg_lat = 111.32
    lat_for_cos = center_lat if ref_lat is None else ref_lat
    km_per_deg_lng = max(12.0, 111.32 * math.cos(math.radians(max(-80.0, min(80.0, lat_for_cos)))))
    poly_2d = _ellipse_poly_2d(0.0, 0.0, semi_major_km, semi_minor_km, azimuth_deg, steps=steps)
    return _poly_2d_to_geojson_ring(poly_2d, center_lat, center_lng, km_per_deg_lat, km_per_deg_lng)


def _ellipse_norm_dist(
    lat: float,
    lng: float,
    lobe: ElementEllipseLobe,
    km_per_deg_lat: float,
    km_per_deg_lng: float,
) -> float:
    """Distance normalisée d'un point (lat, lng) à une ellipse orientée (<= 1.0 = strictement dedans)."""
    dx_km = (lng - lobe.center_lng) * km_per_deg_lng
    dy_km = (lat - lobe.center_lat) * km_per_deg_lat
    az_rad = math.radians(lobe.azimuth_deg)
    sin_az = math.sin(az_rad)
    cos_az = math.cos(az_rad)
    u = dx_km * sin_az + dy_km * cos_az
    v = -dx_km * cos_az + dy_km * sin_az
    a = max(0.08, lobe.semi_major_km)
    b = max(0.08, lobe.semi_minor_km)
    return math.hypot(u / a, v / b)


def compute_cycle2_grid_intersection(
    *,
    cycle: int,
    parent_label: str,
    parent_lat: float,
    parent_lng: float,
    parent_radius_m: float,
    elements: list[ElementSpatialFootprint],
    grid_size: int = 73,
    top_k: int = 3,
) -> IntersectionOverlay:
    """
    Moteur d'intersection spatiale analytique multi-éléments (style GeoSpy Raven — Cycle 2) :
      1. Évalue chaque élément (ses ellipses orientées #1..#K) dans un plan tangent métrique unifié
         sur une grille dense à l'intérieur du cercle du Cycle 1 afin d'identifier les combinaisons
         exactes de lobes qui se superposent.
      2. Découpe analytiquement les ellipses convexes haute résolution (128 sommets) par l'algorithme
         de Sutherland-Hodgman (`Cercle_Cycle1 ∩ E_1 ∩ E_2 ∩ ... ∩ E_k`) :
         -> ZÉRO polygone en escalier ou enveloppe grossière : chaque bord du remplissage épouse
            au pixel près les courbes elliptiques réelles !
      3. Calcule le centroïde exact (formule du lacet) et le rayon géométrique réel du noyau d'intersection,
         ainsi que des ancres de labels réparties sur le périmètre extérieur de chaque ellipse.
    """
    radius_km = max(1.0, min(250.0, parent_radius_m / 1000.0))
    km_per_deg_lat = 111.32
    km_per_deg_lng = max(12.0, 111.32 * math.cos(math.radians(max(-80.0, min(80.0, parent_lat)))))
    ellipse_steps = 128

    valid_elements = [el for el in elements if el.lobes]
    n_el = len(valid_elements)

    # 1. Géométrie exacte partagée dans le plan tangent local (dx_km, dy_km) autour du centre Cycle 1
    parent_poly_2d = _ellipse_poly_2d(0.0, 0.0, radius_km, radius_km, 0.0, steps=ellipse_steps)
    lobe_polys_2d: dict[tuple[int, int], list[Point2D]] = {}
    for e_idx, el in enumerate(valid_elements):
        for l_idx, lobe in enumerate(el.lobes[:3]):
            cx_km = (lobe.center_lng - parent_lng) * km_per_deg_lng
            cy_km = (lobe.center_lat - parent_lat) * km_per_deg_lat
            lobe_polys_2d[(e_idx, l_idx)] = _ellipse_poly_2d(
                cx_km,
                cy_km,
                lobe.semi_major_km,
                lobe.semi_minor_km,
                lobe.azimuth_deg,
                steps=ellipse_steps,
            )

    # 2. Grille dense pour détecter exactement quelles combinaisons (élément, lobe) se superposent
    half_span_lat = radius_km / km_per_deg_lat
    half_span_lng = radius_km / km_per_deg_lng
    cell_step_km = (2.0 * radius_km) / max(1, grid_size - 1)

    combo_stats: dict[tuple[tuple[int, int], ...], list[float]] = {}
    max_count = 0
    best_grid_lat = parent_lat
    best_grid_lng = parent_lng
    best_grid_score = -1.0

    for gy in range(grid_size):
        ny = -1.0 + (2.0 * gy) / max(1, grid_size - 1)
        lat = parent_lat + ny * half_span_lat
        for gx in range(grid_size):
            nx = -1.0 + (2.0 * gx) / max(1, grid_size - 1)
            if nx * nx + ny * ny > 1.005:
                continue
            lng = parent_lng + nx * half_span_lng
            if n_el == 0:
                continue

            active_pairs: list[tuple[int, int]] = []
            weighted_sum = 0.0
            for e_idx, el in enumerate(valid_elements):
                best_l_idx = 0
                best_d = float("inf")
                for l_idx, lobe in enumerate(el.lobes[:3]):
                    d = _ellipse_norm_dist(lat, lng, lobe, km_per_deg_lat, km_per_deg_lng)
                    if d < best_d:
                        best_d = d
                        best_l_idx = l_idx
                if best_d <= 1.0:
                    active_pairs.append((e_idx, best_l_idx))
                    membership = 0.72 + 0.28 * math.exp(-0.8 * best_d * best_d)
                elif best_d <= 1.25:
                    membership = 0.4 * math.exp(-3.2 * ((best_d - 1.0) ** 2))
                else:
                    membership = 0.02
                weighted_sum += el.specificity_weight * membership

            matched = len(active_pairs)
            overlap_ratio = matched / max(1, n_el)
            cell_score = (weighted_sum / max(1.0, float(n_el))) * (0.35 + 1.65 * (overlap_ratio**2))

            if cell_score > best_grid_score:
                best_grid_score = cell_score
                best_grid_lat = lat
                best_grid_lng = lng

            if matched > max_count:
                max_count = matched
            if matched >= 2:
                combo_key = tuple(active_pairs)
                stat = combo_stats.get(combo_key)
                if stat is None:
                    combo_stats[combo_key] = [1.0, cell_score]
                else:
                    stat[0] += 1.0
                    stat[1] += cell_score

    # 3. Extraction analytique exacte des noyaux d'intersection par découpage convexe Sutherland-Hodgman
    def _clip_combo(combo: tuple[tuple[int, int], ...]) -> tuple[list[Point2D], float, float, float]:
        polys = [parent_poly_2d] + [lobe_polys_2d[pair] for pair in combo]
        clipped = _intersect_convex_polygons_2d(polys)
        if len(clipped) < 3:
            return [], 0.0, 0.0, 0.0
        area_km2, cx_km, cy_km = _polygon_area_and_centroid_2d(clipped)
        return clipped, area_km2, cx_km, cy_km

    core_entries: list[tuple[tuple[tuple[int, int], ...], list[Point2D], float, float, float]] = []
    core_threshold = max_count

    if max_count >= 2:
        ranked_combos = sorted(
            combo_stats.items(),
            key=lambda kv: (len(kv[0]), kv[1][1], kv[1][0]),
            reverse=True,
        )
        # Tente d'abord le recouvrement maximal strict, puis autorise max_count - 1 si l'aire est infinitésimale
        thresholds_to_try = [max_count]
        if max_count >= 4:
            thresholds_to_try.append(max_count - 1)

        for thresh in thresholds_to_try:
            candidates_at_thresh: list[tuple[tuple[tuple[int, int], ...], list[Point2D], float, float, float]] = []
            for combo, _stat in ranked_combos:
                if len(combo) < thresh:
                    continue
                clipped, area_km2, cx_km, cy_km = _clip_combo(combo)
                if len(clipped) < 3 or area_km2 < 1e-4:
                    continue
                # Évite deux noyaux quasi-identiques issus de deux lobes chevauchants du même élément
                is_dup = any(
                    math.hypot(cx_km - ex_cx, cy_km - ex_cy) < max(0.35, math.sqrt(min(area_km2, ex_area) / math.pi) * 0.55)
                    for _, _, ex_area, ex_cx, ex_cy in candidates_at_thresh
                )
                if is_dup:
                    continue
                candidates_at_thresh.append((combo, clipped, area_km2, cx_km, cy_km))
                if len(candidates_at_thresh) >= top_k:
                    break
            if candidates_at_thresh:
                # Si la surface totale du noyau strict max_count est microscopique (< 0.02 km²), on garde max_count - 1 si disponible
                total_area = sum(item[2] for item in candidates_at_thresh)
                if thresh == max_count and max_count >= 4 and total_area < 0.02:
                    continue
                core_entries = candidates_at_thresh
                core_threshold = thresh
                break

    # 4. Extraction analytique exacte des recouvrements partiels (toutes les lentilles courbes exactes !)
    partial_entries: list[tuple[tuple[tuple[int, int], ...], list[Point2D], float, float, float]] = []
    if core_threshold >= 3 and combo_stats:
        core_combo_sets = [set(combo) for combo, _, _, _, _ in core_entries]
        # Privilégie la couronne immédiatement inférieure (K-1 éléments) pour un rendu Raven épuré et lisible
        for min_partial in range(core_threshold - 1, 1, -1):
            ranked_partials = sorted(
                (
                    (combo, stat)
                    for combo, stat in combo_stats.items()
                    if min_partial <= len(combo) < core_threshold
                ),
                key=lambda kv: (len(kv[0]), kv[1][1], kv[1][0]),
                reverse=True,
            )
            for combo, _stat in ranked_partials:
                # Ne duplique pas un sous-ensemble exact d'un autre partiel déjà retenu de même taille
                combo_set = set(combo)
                if any(combo_set == existing for existing in core_combo_sets):
                    continue
                clipped, area_km2, cx_km, cy_km = _clip_combo(combo)
                if len(clipped) < 3 or area_km2 < 1e-3:
                    continue
                partial_entries.append((combo, clipped, area_km2, cx_km, cy_km))
                if len(partial_entries) >= 4:
                    break
            if partial_entries:
                break

    # 5. Construction des pics géographiques exacts à partir des centroïdes analytiques des noyaux découpés
    peaks: list[ClueConvergenceZone] = []
    peak_sources = [(item, True) for item in core_entries[:top_k]] + [
        (item, False) for item in partial_entries[: max(0, top_k - len(core_entries))]
    ]

    for (combo, clipped_2d, area_km2, cx_km, cy_km), is_core in peak_sources:
        clat = max(-84.0, min(84.0, parent_lat + cy_km / km_per_deg_lat))
        clng = parent_lng + cx_km / km_per_deg_lng

        # Rayon géométrique réel mesuré directement sur le polygone courbe découpé
        max_r_km = max(math.hypot(px - cx_km, py - cy_km) for px, py in clipped_2d)
        eq_r_km = math.sqrt(max(1e-4, area_km2) / math.pi)
        eff_r_km = max(0.55, min(radius_km * 0.72, round(0.55 * max_r_km + 0.45 * eq_r_km, 2)))

        if any(
            _dist_km(clat, clng, p.center_lat, p.center_lng)
            < max(0.85, min(eff_r_km, p.effective_radius_km) * 0.75)
            for p in peaks
        ):
            continue

        matched_el_indices = {e_idx for e_idx, _ in combo}
        matched_ids: list[str] = []
        matched_labels: list[str] = []
        contradicted_labels: list[str] = []
        for e_idx, el in enumerate(valid_elements):
            if e_idx in matched_el_indices:
                if el.clue_id:
                    matched_ids.append(el.clue_id)
                matched_labels.append(el.label)
            else:
                best_d = min(
                    _ellipse_norm_dist(clat, clng, lobe, km_per_deg_lat, km_per_deg_lng)
                    for lobe in el.lobes[:3]
                )
                if best_d <= 1.05:
                    if el.clue_id:
                        matched_ids.append(el.clue_id)
                    matched_labels.append(el.label)
                elif best_d > 1.45 and el.specificity_weight >= 0.7:
                    contradicted_labels.append(el.label)

        conv_score = min(
            0.98,
            max(0.15, round((len(matched_labels) / max(1, n_el)) * (0.96 if is_core else 0.72), 3)),
        )
        peaks.append(
            ClueConvergenceZone(
                rank=len(peaks) + 1,
                label=(
                    f"Intersection exacte ({len(matched_labels)}/{n_el} éléments) · {parent_label}"
                    if is_core
                    else f"Recouvrement partiel ({len(matched_labels)}/{n_el} éléments) · {parent_label}"
                ),
                center_lat=round(clat, 6),
                center_lng=round(clng, 6),
                effective_radius_km=max(0.8, round(eff_r_km, 2)),
                convergence_score=conv_score,
                matched_clues_count=len(matched_labels),
                total_zoned_clues=n_el,
                matching_clue_ids=matched_ids,
                matching_clue_labels=matched_labels,
                contradicting_clue_labels=contradicted_labels[:5],
            )
        )
        if len(peaks) >= top_k:
            break

    # Ultime filet si aucune paire d'ellipses ne se touchait : renvoie le meilleur point de proximité
    if not peaks and n_el > 0 and best_grid_score > 0.0:
        peaks.append(
            ClueConvergenceZone(
                rank=1,
                label=f"Zone de proximité maximale · {parent_label}",
                center_lat=round(best_grid_lat, 6),
                center_lng=round(best_grid_lng, 6),
                effective_radius_km=max(1.0, round(max(cell_step_km * 2.0, radius_km * 0.25), 2)),
                convergence_score=0.35,
                matched_clues_count=max_count,
                total_zoned_clues=n_el,
                matching_clue_ids=[],
                matching_clue_labels=[],
                contradicting_clue_labels=[],
            )
        )

    # 6. Construction du GeoJSON haute précision (100 % exactitude courbe façon GeoSpy Raven)
    features: list[dict[str, object]] = []

    # 6a. Cercle de référence du Cycle 1 (même plan tangent 128 sommets)
    parent_ring = _poly_2d_to_geojson_ring(parent_poly_2d, parent_lat, parent_lng, km_per_deg_lat, km_per_deg_lng)
    features.append(
        {
            "type": "Feature",
            "properties": {"kind": "parent_boundary", "label": parent_label},
            "geometry": {"type": "LineString", "coordinates": parent_ring},
        }
    )

    # Point de référence du noyau #1 pour écarter proprement les étiquettes sur le périmètre extérieur
    core_ref_x = core_entries[0][3] if core_entries else 0.0
    core_ref_y = core_entries[0][4] if core_entries else 0.0
    core_lobe_by_el: dict[int, int] = dict(core_entries[0][0]) if core_entries else {}
    placed_label_pts: list[Point2D] = []

    # 6b. Ellipses fines par élément + point d'ancrage périmétrique (style LIGHT / VEGETATION / MATERIALS)
    for e_idx, el in enumerate(valid_elements):
        label_lobe_idx = core_lobe_by_el.get(e_idx, 0)
        for l_idx, _lobe in enumerate(el.lobes[:3]):
            poly_2d = lobe_polys_2d[(e_idx, l_idx)]
            ring = _poly_2d_to_geojson_ring(poly_2d, parent_lat, parent_lng, km_per_deg_lat, km_per_deg_lng)
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "element_zone",
                        "element_index": el.index,
                        "lobe_index": l_idx,
                        "label": f"{el.index}. {el.label}",
                        "category": el.category,
                        "weight": el.specificity_weight,
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )
            if l_idx == label_lobe_idx:
                # Sélectionne le sommet du périmètre le plus dégagé du noyau central et des autres étiquettes
                best_pt = poly_2d[0]
                best_anchor_score = -1e9
                for vx, vy in poly_2d[::2]:
                    dist_core = math.hypot(vx - core_ref_x, vy - core_ref_y)
                    dist_origin = math.hypot(vx, vy)
                    # Légère pénalité si le point dépasse très loin hors du cercle Cycle 1
                    outside_pen = max(0.0, dist_origin - radius_km * 1.12) * 1.6
                    if placed_label_pts:
                        min_other = min(math.hypot(vx - lx, vy - ly) for lx, ly in placed_label_pts)
                        spread_bonus = min(min_other, radius_km * 0.65) * 1.9
                    else:
                        spread_bonus = 0.0
                    anchor_score = dist_core + spread_bonus - outside_pen
                    if anchor_score > best_anchor_score:
                        best_anchor_score = anchor_score
                        best_pt = (vx, vy)

                placed_label_pts.append(best_pt)
                lbl_lng = round(parent_lng + best_pt[0] / km_per_deg_lng, 6)
                lbl_lat = round(max(-84.0, min(84.0, parent_lat + best_pt[1] / km_per_deg_lat)), 6)
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "kind": "element_label",
                            "element_index": el.index,
                            "label": f"{el.index}. {el.label[:24]}",
                            "short_label": _make_raven_short_label(el.label, el.category),
                            "category": el.category,
                        },
                        "geometry": {
                            "type": "Point",
                            "coordinates": [lbl_lng, lbl_lat],
                        },
                    }
                )

    # 6c. Lentilles exactes de recouvrement partiel (découpées analytiquement par Sutherland-Hodgman)
    for p_idx, (combo, clipped_2d, _area, _cx, _cy) in enumerate(partial_entries):
        ring = _poly_2d_to_geojson_ring(clipped_2d, parent_lat, parent_lng, km_per_deg_lat, km_per_deg_lng)
        if ring:
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "partial_overlap",
                        "rank": p_idx + 1,
                        "overlap_count": len(combo),
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )

    # 6d. Noyau(x) d'intersection maximale exact(s) (épouse au pixel près les courbes elliptiques)
    for c_idx, (combo, clipped_2d, _area, _cx, _cy) in enumerate(core_entries):
        ring = _poly_2d_to_geojson_ring(clipped_2d, parent_lat, parent_lng, km_per_deg_lat, km_per_deg_lng)
        if ring:
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "core_intersection",
                        "rank": c_idx + 1,
                        "overlap_count": len(combo),
                        "total_elements": n_el,
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )

    return IntersectionOverlay(
        cycle=cycle,
        parent_label=parent_label,
        parent_lat=round(parent_lat, 6),
        parent_lng=round(parent_lng, 6),
        parent_radius_m=round(parent_radius_m, 1),
        element_count=n_el,
        max_overlap_count=max_count,
        elements=valid_elements,
        peaks=peaks,
        geojson={"type": "FeatureCollection", "features": features},
    )
