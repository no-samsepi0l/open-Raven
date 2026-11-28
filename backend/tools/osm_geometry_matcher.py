"""Piste 2 : Matcher géométrique vectoriel sur les polylignes OpenStreetMap (Azimut + Sens du virage + Carrefour)."""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any, Literal

import httpx

from backend.providers.base import azimuth_delta, haversine_m
from backend.tools.osm_geospatial import OVERPASS_MIRRORS

logger = logging.getLogger(__name__)

CurveDirection = Literal["straight", "left", "right", "any"]
_SAFE_HIGHWAY_RE = re.compile(r"^[a-z_]+(?:\|[a-z_]+)*$")


def forward_bearing_deg(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Calcule l'azimut géographique initial en degrés [0, 360) du point 1 vers le point 2."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlmb = math.radians(lng2 - lng1)
    y = math.sin(dlmb) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlmb)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def signed_turn_angle_deg(bearing_start: float, bearing_ahead: float) -> float:
    """
    Retourne la déviation angulaire signée [-180, +180] entre le cap initial et le cap plus loin :
    - positif (> +11°) : la route tourne à DROITE ('right')
    - négatif (< -11°) : la route tourne à GAUCHE ('left')
    - proche de 0 ([-11°, +11°]) : ligne DROITE ('straight')
    """
    return ((bearing_ahead - bearing_start + 540.0) % 360.0) - 180.0


def classify_curve(turn_deg: float, threshold_deg: float = 11.0) -> Literal["straight", "left", "right"]:
    if turn_deg > threshold_deg:
        return "right"
    if turn_deg < -threshold_deg:
        return "left"
    return "straight"


def _point_at_distance(
    pts: list[tuple[float, float]],
    cum_d: list[float],
    target_d: float,
) -> tuple[float, float] | None:
    if not pts or target_d < 0.0 or target_d > cum_d[-1]:
        return None
    for idx in range(len(cum_d) - 1):
        d0, d1 = cum_d[idx], cum_d[idx + 1]
        if d0 <= target_d <= d1:
            span = d1 - d0
            if span < 1e-6:
                return pts[idx]
            t = (target_d - d0) / span
            lat = pts[idx][0] + (pts[idx + 1][0] - pts[idx][0]) * t
            lng = pts[idx][1] + (pts[idx + 1][1] - pts[idx][1]) * t
            return lat, lng
    return pts[-1]


def match_polylines_by_geometry(
    elements: list[dict[str, Any]],
    *,
    target_azimuth_deg: float,
    expected_curve: CurveDirection = "any",
    require_junction_ahead: bool = False,
    azimuth_tolerance_deg: float = 24.0,
    max_results: int = 10,
) -> list[dict[str, Any]]:
    """
    Analyse mathématiquement les polylignes `way` OSM (avec `geometry` + `nodes`) pour trouver
    les tronçons exacts reproduisant `(azimut de la chaussée + sens du virage + carrefour éventuel)`.
    """
    ways = [el for el in elements if el.get("type") == "way" and len(el.get("geometry") or []) >= 2]
    if not ways:
        return []

    # Détection des vrais carrefours : tout noeud partagé par >= 2 routes distinctes
    node_way_counts: dict[int, int] = {}
    for w in ways:
        for nid in set(w.get("nodes") or []):
            if isinstance(nid, int):
                node_way_counts[nid] = node_way_counts.get(nid, 0) + 1
    junction_nodes = {nid for nid, count in node_way_counts.items() if count >= 2}

    candidates: list[dict[str, Any]] = []
    norm_target = target_azimuth_deg % 360.0

    for w in ways:
        raw_geom = w.get("geometry") or []
        raw_nodes = w.get("nodes") or []
        pts_fwd = [(float(g["lat"]), float(g["lon"])) for g in raw_geom if "lat" in g and "lon" in g]
        if len(pts_fwd) < 2:
            continue

        tags = w.get("tags") or {}
        highway = str(tags.get("highway") or "")
        name = str(tags.get("name") or "")
        ref = str(tags.get("ref") or "")
        way_id = w.get("id")

        # On teste les 2 sens de parcours de la chaussée
        directions: list[tuple[list[tuple[float, float]], list[int]]] = [
            (pts_fwd, list(raw_nodes) if len(raw_nodes) == len(pts_fwd) else []),
            (
                list(reversed(pts_fwd)),
                list(reversed(raw_nodes)) if len(raw_nodes) == len(pts_fwd) else [],
            ),
        ]

        best_for_way: dict[str, Any] | None = None

        for pts, node_ids in directions:
            cum_d = [0.0]
            for k in range(len(pts) - 1):
                seg_len = haversine_m(pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1])
                cum_d.append(cum_d[-1] + seg_len)

            total_len = cum_d[-1]
            if total_len < 35.0:
                continue

            # Échantillonne des positions caméra possibles tous les 35 m le long de la route
            step_m = max(30.0, min(80.0, total_len / 8.0))
            d_pos = 0.0
            while d_pos + 35.0 <= total_len:
                p0 = _point_at_distance(pts, cum_d, d_pos)
                p_near = _point_at_distance(pts, cum_d, min(total_len, d_pos + 35.0))
                if p0 is None or p_near is None:
                    break

                b_init = forward_bearing_deg(p0[0], p0[1], p_near[0], p_near[1])
                az_err = azimuth_delta(b_init, norm_target) or 0.0
                if az_err <= azimuth_tolerance_deg:
                    # Mesure le virage entre 45 m et 140 m devant la caméra
                    look_far_d = min(total_len, d_pos + 130.0)
                    look_mid_d = min(total_len, d_pos + 45.0)
                    if look_far_d - look_mid_d >= 20.0:
                        p_mid = _point_at_distance(pts, cum_d, look_mid_d)
                        p_far = _point_at_distance(pts, cum_d, look_far_d)
                        b_ahead = (
                            forward_bearing_deg(p_mid[0], p_mid[1], p_far[0], p_far[1])
                            if (p_mid and p_far)
                            else b_init
                        )
                    else:
                        b_ahead = b_init

                    turn_deg = signed_turn_angle_deg(b_init, b_ahead)
                    curve_cls = classify_curve(turn_deg)

                    if expected_curve == "any" or curve_cls == expected_curve:
                        # Vérifie s'il existe un noeud d'intersection dans les 160 m devant
                        has_junc = str(tags.get("junction") or "") == "roundabout"
                        if node_ids and not has_junc:
                            for n_idx, nd_dist in enumerate(cum_d):
                                if d_pos + 8.0 <= nd_dist <= d_pos + 165.0 and node_ids[n_idx] in junction_nodes:
                                    has_junc = True
                                    break

                        if not require_junction_ahead or has_junc:
                            az_score = max(0.0, 1.0 - (az_err / max(1.0, azimuth_tolerance_deg)))
                            curve_bonus = 0.18 if (expected_curve != "any" and curve_cls == expected_curve) else 0.05
                            junc_bonus = 0.12 if (require_junction_ahead and has_junc) else 0.0
                            score = min(99, int(round((az_score * 0.72 + curve_bonus + junc_bonus) * 100)))

                            cand_dict = {
                                "osm_id": f"way/{way_id}",
                                "lat": round(p0[0], 6),
                                "lng": round(p0[1], 6),
                                "road_name": name,
                                "road_ref": ref,
                                "highway": highway,
                                "bearing_deg": round(b_init, 1),
                                "turn_angle_deg": round(turn_deg, 1),
                                "curve": curve_cls,
                                "has_junction_ahead": has_junc,
                                "geometry_score": score,
                                "label": " | ".join(
                                    x for x in (ref, name, highway, f"cap {b_init:.0f}°", f"virage {curve_cls}") if x
                                ),
                            }
                            if best_for_way is None or score > int(best_for_way["geometry_score"]):
                                best_for_way = cand_dict

                d_pos += step_m

        if best_for_way is not None:
            candidates.append(best_for_way)

    candidates.sort(key=lambda item: int(item["geometry_score"]), reverse=True)
    return candidates[:max_results]


async def search_osm_road_geometry(
    *,
    center_lat: float,
    center_lng: float,
    search_radius_m: float,
    road_azimuth_deg: float,
    curve_direction: CurveDirection = "any",
    highway_filter: str = "primary|secondary|tertiary|unclassified|residential",
    require_junction_ahead: bool = False,
    user_agent: str = "OpenRaven-GEOINT/1.0",
    mirrors: tuple[str, ...] = OVERPASS_MIRRORS,
) -> dict[str, Any]:
    """
    Interroge Overpass pour récupérer les géométries vectorielles des routes dans la zone de convergence
    et filtre mathématiquement celles dont l'azimut, le virage et les carrefours correspondent.
    """
    t0 = time.monotonic()
    if not (-90.0 <= center_lat <= 90.0 and -180.0 <= center_lng <= 180.0):
        return {"validated": False, "error": "Coordonnées invalides.", "matches": [], "query_ql": ""}

    radius = int(max(200, min(5000, round(search_radius_m))))
    clean_hw = highway_filter.strip().lower()
    if not _SAFE_HIGHWAY_RE.match(clean_hw):
        clean_hw = "primary|secondary|tertiary|unclassified|residential"

    query_ql = (
        f'[out:json][timeout:15];'
        f'way["highway"~"^({clean_hw})$"](around:{radius},{center_lat:.6f},{center_lng:.6f});'
        f'out body geom 90;'
    )

    headers = {
        "User-Agent": user_agent,
        "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
    }
    last_err = "Aucun miroir Overpass joignable"
    async with httpx.AsyncClient(timeout=httpx.Timeout(17.0, connect=5.0), headers=headers) as client:
        for endpoint in mirrors:
            try:
                resp = await client.post(endpoint, data={"data": query_ql})
                if resp.status_code in (429, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}"
                    continue
                resp.raise_for_status()
                elements = (resp.json() or {}).get("elements") or []
                matches = match_polylines_by_geometry(
                    elements,
                    target_azimuth_deg=road_azimuth_deg,
                    expected_curve=curve_direction,
                    require_junction_ahead=require_junction_ahead,
                    max_results=10,
                )
                return {
                    "validated": True,
                    "query_ql": query_ql,
                    "endpoint_used": endpoint,
                    "ways_scanned": len(elements),
                    "elements_found": len(matches),
                    "extracted_points": matches,
                    "error": None,
                    "duration_ms": int((time.monotonic() - t0) * 1000),
                }
            except Exception as exc:
                last_err = str(exc)
                continue

    return {
        "validated": True,
        "query_ql": query_ql,
        "endpoint_used": mirrors[0] if mirrors else "",
        "ways_scanned": 0,
        "elements_found": 0,
        "extracted_points": [],
        "error": last_err,
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }
