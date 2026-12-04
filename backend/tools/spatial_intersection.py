"""Deterministic multi-clue spatial intersection engine (GeoSpy-style convergence elimination)."""

from __future__ import annotations

import math
from typing import Any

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


def _delta_lng_deg(lng: float, ref_lng: float) -> float:
    """Shortest signed longitude difference (lng - ref_lng) in [-180, 180] across the antimeridian."""
    return ((lng - ref_lng + 540.0) % 360.0) - 180.0


def _wrap_lng_deg(lng: float) -> float:
    """Normalize a longitude strictly into [-180, 180]."""
    return ((lng + 540.0) % 360.0) - 180.0


def _weighted_radius_percentile(radii_weights: list[tuple[float, float]], q: float = 0.35) -> float:
    """Weighted lower percentile (default 35th) of matched zone radii so one rogue small circle cannot collapse broad clues."""
    if not radii_weights:
        return 100.0
    if len(radii_weights) == 1:
        return float(radii_weights[0][0])
    ordered = sorted(radii_weights, key=lambda rw: rw[0])
    total_w = sum(max(1e-6, w) for _, w in ordered)
    target = max(0.0, min(1.0, q)) * total_w
    acc = 0.0
    for r_val, w in ordered:
        acc += max(1e-6, w)
        if acc >= target:
            return float(r_val)
    return float(ordered[-1][0])


def _interpolate_geodesic_approx(
    lat1: float,
    lng1: float,
    lat2: float,
    lng2: float,
    t: float,
) -> tuple[float, float]:
    """Fast spherical interpolation over [0, 1] properly handling antimeridian ±180° wrap-around."""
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
    Computes geographic zones where the maximum number of independent clues (flora, soil, utility poles,
    road markings, architecture, climate, etc.) overlap simultaneously, penalizing capitals
    or cities that contradict local physical clues.
    """
    zoned_clues = [c for c in clues if c.regional_zones]
    total_zoned = len(zoned_clues)
    if total_zoned == 0:
        return []

    all_zones: list[tuple[VisualClue, ClueFootprintZone]] = [
        (clue, z) for clue in zoned_clues for z in clue.regional_zones
    ]

    # 1. Build candidate seed points: all zone centers + pairwise intersections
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
            # The optimal intersection point shifts toward the more precise circle (smaller radius)
            t = za.radius_km / max(1.0, za.radius_km + zb.radius_km)
            # If the smaller circle lies inside the larger one, its center is already in seed_points;
            # otherwise add the radius-weighted overlap point
            ilat, ilng = _interpolate_geodesic_approx(
                za.center_lat, za.center_lng, zb.center_lat, zb.center_lng, t
            )
            label = zb.label if zb.radius_km <= za.radius_km else za.label
            seed_points.append((ilat, ilng, label))

    def _evaluate_point(
        lat: float, lng: float
    ) -> tuple[float, list[VisualClue], list[str], list[tuple[float, float]], str]:
        raw_score = 0.0
        matched: list[VisualClue] = []
        contradicted_labels: list[str] = []
        matched_radii_weights: list[tuple[float, float]] = []
        tightest_label = ""
        tightest_r = float("inf")

        for clue in zoned_clues:
            # For a multi-zone clue (e.g., species present in 2 regions), pick the closest zone
            best_z = min(
                clue.regional_zones,
                key=lambda z: _dist_km(lat, lng, z.center_lat, z.center_lng) / max(1.0, z.radius_km),
            )
            dist = _dist_km(lat, lng, best_z.center_lat, best_z.center_lng)
            ratio = dist / max(1.0, best_z.radius_km)

            if ratio <= 1.15:
                matched.append(clue)
                clue_w = max(0.05, clue.confidence * best_z.specificity_weight)
                matched_radii_weights.append((best_z.radius_km, clue_w))
                if best_z.radius_km < tightest_r:
                    tightest_r = best_z.radius_km
                    tightest_label = best_z.label

                # Soft Gaussian kernel + boost for precise regional zones (prevents vague continents from dominating)
                gaussian = math.exp(-0.42 * (ratio**2))
                precision_boost = 1.0 + 0.35 / math.log10(max(12.0, best_z.radius_km))
                raw_score += clue.confidence * best_z.specificity_weight * gaussian * precision_boost
            elif ratio > 1.65 and clue.confidence >= 0.72 and best_z.specificity_weight >= 0.6:
                contradicted_labels.append(clue.label)
                raw_score -= 0.16 * clue.confidence * best_z.specificity_weight

        return raw_score, matched, contradicted_labels, matched_radii_weights, tightest_label

    # 2. Local micro-grid refinement around the best initial seeds
    scored_seeds = [
        (lat, lng, lbl, *_evaluate_point(lat, lng)) for (lat, lng, lbl) in seed_points
    ]
    scored_seeds.sort(key=lambda item: (len(item[4]), item[3]), reverse=True)

    refined_candidates = list(scored_seeds)
    for seed in scored_seeds[:4]:
        slat, slng, slbl, _, _, _, sradii_w, _ = seed
        seed_base_r = _weighted_radius_percentile(sradii_w, q=0.35) if sradii_w else 80.0
        step_km = max(8.0, min(60.0, seed_base_r * 0.25))
        dlat = step_km / 111.32
        dlng = step_km / max(20.0, 111.32 * math.cos(math.radians(slat)))
        for gi in (-1, 0, 1):
            for gj in (-1, 0, 1):
                if gi == 0 and gj == 0:
                    continue
                glat = max(-89.5, min(89.5, slat + gi * dlat))
                glng = _wrap_lng_deg(slng + gj * dlng)
                refined_candidates.append((glat, glng, slbl, *_evaluate_point(glat, glng)))

    refined_candidates.sort(key=lambda item: (item[3], len(item[4])), reverse=True)

    # Theoretical upper bound to normalize the score onto [0, 1]
    max_possible = sum(
        c.confidence
        * max(z.specificity_weight for z in c.regional_zones)
        * (1.0 + 0.35 / math.log10(max(12.0, min(z.radius_km for z in c.regional_zones))))
        for c in zoned_clues
    )
    max_possible = max(0.5, max_possible)

    # 3. Extract K geographically distinct convergence peaks
    results: list[ClueConvergenceZone] = []
    for item in refined_candidates:
        lat, lng, fallback_lbl, raw_sc, matched, contradicted, radii_weights, tight_lbl = item
        if not matched or raw_sc <= 0.0:
            continue

        # Robust weighted 35th-percentile radius prevents one hallucinated small circle (e.g., 15 km)
        # from collapsing twenty broad 500 km regional clues into an artificially tiny radius.
        robust_r = _weighted_radius_percentile(radii_weights, q=0.35)
        shrink_factor = 1.0 if len(matched) <= 1 else min(1.55, math.sqrt(max(1.0, len(matched) * 0.28)))
        effective_r = max(15.0, round(robust_r / shrink_factor, 1))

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
                label=tight_lbl or fallback_lbl or "Convergence zone",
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
    """Guarantees strict counter-clockwise (CCW) winding required by MapLibre 3D Globe."""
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
    """Exact intersection between segment S->E and directed line A->B."""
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
    """Sutherland-Hodgman algorithm: exact analytical intersection of two CCW convex polygons."""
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
    """Computes the exact intersection P_0 ∩ P_1 ∩ ... ∩ P_k of CCW convex polygons."""
    if not polygons:
        return []
    current = list(polygons[0])
    for poly in polygons[1:]:
        current = _clip_polygon_by_convex_ccw_2d(current, poly)
        if len(current) < 3:
            return []
    return current


def _polygon_area_and_centroid_2d(poly: list[Point2D]) -> tuple[float, float, float]:
    """Returns exact (area_km2 >= 0, cx_km, cy_km) using the shoelace formula."""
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
    """Constructs a strictly CCW convex polygon in local kilometers (dx_km, dy_km)."""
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
        # Right-handed orthonormal basis (det = +1) -> strictly CCW orientation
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
    base_lng = _wrap_lng_deg(origin_lng)
    ring = [
        [
            round(base_lng + x / km_per_deg_lng, 6),
            round(max(-84.0, min(84.0, origin_lat + y / km_per_deg_lat)), 6),
        ]
        for x, y in poly
    ]
    ring.append(list(ring[0]))
    return _ensure_ccw_ring(ring)


def _make_raven_short_label(label: str, category: str) -> str:
    """Produces a short, clean GeoSpy Raven-style label (uppercase, <= 22 chars)."""
    cleaned = label.strip()
    for sep in ("(", "—", "–", ":", "/"):
        if sep in cleaned:
            head = cleaned.split(sep, 1)[0].strip()
            if len(head) >= 4:
                cleaned = head
    # Strip verbose generic prefixes while keeping the discriminating keyword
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
    """Builds a high-resolution CCW GeoJSON ring [lng, lat] for an oriented geographic ellipse."""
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
    """Normalized distance from a point (lat, lng) to an oriented ellipse (<= 1.0 = strictly inside)."""
    dx_km = _delta_lng_deg(lng, lobe.center_lng) * km_per_deg_lng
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
    Analytical multi-element spatial intersection engine (GeoSpy Raven style — Cycle 2):
      1. Evaluates each element (its oriented ellipses #1..#K) in a unified metric tangent plane
         on a dense grid inside the Cycle 1 circle to identify the exact overlapping lobe combinations.
      2. Analytically clips high-resolution convex ellipses (128 vertices) with the Sutherland-Hodgman
         algorithm (`Cycle1_Circle ∩ E_1 ∩ E_2 ∩ ... ∩ E_k`):
         -> ZERO stair-step polygons or coarse hulls: every fill edge hugs the true elliptical curves
            down to the pixel.
      3. Computes the exact centroid (shoelace formula) and true geometric radius of the intersection core,
         along with label anchors spread around each ellipse's outer perimeter.
    """
    radius_km = max(1.0, min(250.0, parent_radius_m / 1000.0))
    km_per_deg_lat = 111.32
    km_per_deg_lng = max(12.0, 111.32 * math.cos(math.radians(max(-80.0, min(80.0, parent_lat)))))
    ellipse_steps = 128

    valid_elements = [el for el in elements if el.lobes]
    n_el = len(valid_elements)

    # 1. Shared exact geometry in the local tangent plane (dx_km, dy_km) around the Cycle 1 center
    parent_poly_2d = _ellipse_poly_2d(0.0, 0.0, radius_km, radius_km, 0.0, steps=ellipse_steps)
    lobe_polys_2d: dict[tuple[int, int], list[Point2D]] = {}
    for e_idx, el in enumerate(valid_elements):
        for l_idx, lobe in enumerate(el.lobes[:3]):
            cx_km = _delta_lng_deg(lobe.center_lng, parent_lng) * km_per_deg_lng
            cy_km = (lobe.center_lat - parent_lat) * km_per_deg_lat
            lobe_polys_2d[(e_idx, l_idx)] = _ellipse_poly_2d(
                cx_km,
                cy_km,
                lobe.semi_major_km,
                lobe.semi_minor_km,
                lobe.azimuth_deg,
                steps=ellipse_steps,
            )

    # 2. Dense grid to detect exactly which (element, lobe) combinations overlap
    half_span_lat = radius_km / km_per_deg_lat
    half_span_lng = radius_km / km_per_deg_lng
    cell_step_km = (2.0 * radius_km) / max(1, grid_size - 1)

    combo_stats: dict[tuple[tuple[int, int], ...], list[float]] = {}
    max_count = 0
    best_grid_lat = parent_lat
    best_grid_lng = _wrap_lng_deg(parent_lng)
    best_grid_score = -1.0

    for gy in range(grid_size):
        ny = -1.0 + (2.0 * gy) / max(1, grid_size - 1)
        lat = max(-84.0, min(84.0, parent_lat + ny * half_span_lat))
        for gx in range(grid_size):
            nx = -1.0 + (2.0 * gx) / max(1, grid_size - 1)
            if nx * nx + ny * ny > 1.005:
                continue
            lng = _wrap_lng_deg(parent_lng + nx * half_span_lng)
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
                elif best_d > 1.45 and el.specificity_weight >= 0.7:
                    # Hard contradiction on a high-specificity clue: penalize instead of rewarding +0.02
                    membership = -0.35
                else:
                    membership = 0.0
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

    # 3. Exact analytical extraction of intersection cores via Sutherland-Hodgman convex clipping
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
        # First try the strict maximum overlap, then allow max_count - 1 if the area is infinitesimal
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
                # Avoid two near-identical cores produced by overlapping lobes of the same element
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
                # If the total area of the strict max_count core is microscopic (< 0.02 km²), fall back to max_count - 1 if available
                total_area = sum(item[2] for item in candidates_at_thresh)
                if thresh == max_count and max_count >= 4 and total_area < 0.02:
                    continue
                core_entries = candidates_at_thresh
                core_threshold = thresh
                break

    # 4. Exact analytical extraction of partial overlaps (all exact curved lenses)
    partial_entries: list[tuple[tuple[tuple[int, int], ...], list[Point2D], float, float, float]] = []
    if core_threshold >= 3 and combo_stats:
        core_combo_sets = [set(combo) for combo, _, _, _, _ in core_entries]
        # Prefer the immediately lower tier (K-1 elements) for a clean, legible Raven visualization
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
                # Do not duplicate an exact subset of an already retained combination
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

    # 5. Build exact geographic peaks from the analytical centroids of clipped cores
    peaks: list[ClueConvergenceZone] = []
    peak_sources = [(item, True) for item in core_entries[:top_k]] + [
        (item, False) for item in partial_entries[: max(0, top_k - len(core_entries))]
    ]

    for (combo, clipped_2d, area_km2, cx_km, cy_km), is_core in peak_sources:
        clat = max(-84.0, min(84.0, parent_lat + cy_km / km_per_deg_lat))
        clng = _wrap_lng_deg(parent_lng + cx_km / km_per_deg_lng)

        # True geometric radius measured directly on the clipped curved polygon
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
        contradiction_weight = 0.0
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
                    contradiction_weight += el.specificity_weight

        base_conv = (len(matched_labels) / max(1, n_el)) * (0.96 if is_core else 0.72)
        if contradicted_labels:
            contradiction_pen = min(0.55, 0.16 * len(contradicted_labels) + 0.10 * contradiction_weight)
            base_conv -= contradiction_pen
        conv_score = min(0.98, max(0.05, round(base_conv, 3)))
        peaks.append(
            ClueConvergenceZone(
                rank=len(peaks) + 1,
                label=(
                    f"Exact intersection ({len(matched_labels)}/{n_el} elements) · {parent_label}"
                    if is_core
                    else f"Partial overlap ({len(matched_labels)}/{n_el} elements) · {parent_label}"
                ),
                center_lat=round(clat, 6),
                center_lng=round(clng, 6),
                effective_radius_km=max(1.0, round(eff_r_km, 2)),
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

    if len(peaks) > 1:
        peaks.sort(key=lambda p: (p.convergence_score, p.matched_clues_count), reverse=True)
        for idx_p, p in enumerate(peaks, start=1):
            p.rank = idx_p

    # Final safety net if no pair of ellipses overlapped: return the highest-proximity grid point
    if not peaks and n_el > 0 and best_grid_score > 0.0:
        peaks.append(
            ClueConvergenceZone(
                rank=1,
                label=f"Maximum proximity zone · {parent_label}",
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

    # 6. Build high-precision GeoJSON (100% exact curves, GeoSpy Raven style)
    features: list[dict[str, object]] = []

    # 6a. Cycle 1 reference circle (same 128-vertex tangent plane)
    parent_ring = _poly_2d_to_geojson_ring(parent_poly_2d, parent_lat, parent_lng, km_per_deg_lat, km_per_deg_lng)
    features.append(
        {
            "type": "Feature",
            "properties": {"kind": "parent_boundary", "label": parent_label},
            "geometry": {"type": "LineString", "coordinates": parent_ring},
        }
    )

    # Reference point of core #1 to cleanly spread labels along the outer perimeter
    core_ref_x = core_entries[0][3] if core_entries else 0.0
    core_ref_y = core_entries[0][4] if core_entries else 0.0
    core_lobe_by_el: dict[int, int] = dict(core_entries[0][0]) if core_entries else {}
    placed_label_pts: list[Point2D] = []

    # 6b. Thin ellipses per element + perimeter anchor point (LIGHT / VEGETATION / MATERIALS style)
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
                # Pick the perimeter vertex farthest from the central core and from already-placed labels
                best_pt = poly_2d[0]
                best_anchor_score = -1e9
                for vx, vy in poly_2d[::2]:
                    dist_core = math.hypot(vx - core_ref_x, vy - core_ref_y)
                    dist_origin = math.hypot(vx, vy)
                    # Slight penalty if the vertex extends far outside the Cycle 1 circle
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
                lbl_lng = round(_wrap_lng_deg(parent_lng + best_pt[0] / km_per_deg_lng), 6)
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

    # 6c. Exact partial-overlap lenses (analytically clipped via Sutherland-Hodgman)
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

    # 6d. Exact maximum-intersection core(s) (hugging the elliptical curves to the pixel)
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


def build_flora_footprint_element(
    *,
    species_name: str,
    range_zones: list[dict[str, float]],
    parent_lat: float,
    parent_lng: float,
    parent_radius_m: float,
    element_index: int = 1,
    is_ornamental: bool = False,
) -> ElementSpatialFootprint | None:
    """
    Convert real iNaturalist/GBIF ecological range zones into a data-driven `ElementSpatialFootprint`
    that intersects cleanly inside the Cycle 2 Venn diagram.
    """
    if not range_zones:
        return None
    max_dist_km = max(15.0, (parent_radius_m / 1000.0) * 3.0)
    lobes: list[ElementEllipseLobe] = []
    for rz in range_zones[:3]:
        clat = float(rz.get("center_lat", 0.0))
        clng = float(rz.get("center_lng", 0.0))
        r_km = max(0.5, min(1150.0, float(rz.get("radius_km", 50.0))))
        if _dist_km(parent_lat, parent_lng, clat, clng) <= max_dist_km + r_km:
            lobes.append(
                ElementEllipseLobe(
                    center_lat=round(clat, 5),
                    center_lng=round(clng, 5),
                    semi_major_km=round(r_km, 2),
                    semi_minor_km=round(max(0.5, r_km * 0.82), 2),
                    azimuth_deg=0.0,
                )
            )
    if not lobes:
        return None
    return ElementSpatialFootprint(
        index=element_index,
        clue_id=None,
        label=f"Flora: {species_name[:28]}",
        category="vegetation",
        specificity_weight=0.45 if is_ornamental else 0.88,
        rationale=(
            f"Real iNaturalist/GBIF range polygon for {species_name}"
            + (" (urban ornamental caution)" if is_ornamental else "")
        ),
        lobes=lobes,
    )


def score_points_against_physical_constraints(
    points: list[dict[str, Any]],
    *,
    flora_geojsons: list[tuple[str, dict[str, Any], bool]] | None = None,
) -> list[dict[str, Any]]:
    """
    Evaluate candidate coordinates directly against real physical GeoJSON polygons
    (e.g., iNaturalist species range models) and return enriched support/contradiction scores.
    """
    from backend.tools.flora_biogeography import point_in_geojson_geometry

    constraints = flora_geojsons or []
    scored: list[dict[str, Any]] = []
    for pt in points:
        try:
            plat = float(pt["lat"])
            plng = float(pt["lng"])
        except Exception:
            continue
        supported: list[str] = []
        contradicted: list[str] = []
        bonus = 0.0
        for label, gj, is_ornamental in constraints:
            if point_in_geojson_geometry(plat, plng, gj):
                supported.append(label)
                bonus += 0.12 if not is_ornamental else 0.04
            else:
                if not is_ornamental:
                    contradicted.append(label)
                    bonus -= 0.18
        enriched = dict(pt)
        enriched["physical_supported"] = supported
        enriched["physical_contradicted"] = contradicted
        enriched["physical_score_delta"] = round(bonus, 3)
        scored.append(enriched)
    return scored
