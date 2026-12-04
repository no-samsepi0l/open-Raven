"""Track 2: Vector geometric matcher on OpenStreetMap polylines (Azimuth + Curve Direction + Junction)."""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any, Literal

from backend.providers.base import azimuth_delta, haversine_m
from backend.tools.osm_geospatial import OVERPASS_MIRRORS, post_overpass_hedged

logger = logging.getLogger(__name__)

CurveDirection = Literal["straight", "left", "right", "any"]
_SAFE_HIGHWAY_RE = re.compile(r"^[a-z_]+(?:\|[a-z_]+)*$")
DEFAULT_HIGHWAY_FILTER = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service|pedestrian|track"
)
MAX_GEOM_WAYS_CAP = 1200


def forward_bearing_deg(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Computes the initial geographic bearing in degrees [0, 360) from point 1 to point 2."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlmb = math.radians(lng2 - lng1)
    y = math.sin(dlmb) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlmb)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def signed_turn_angle_deg(bearing_start: float, bearing_ahead: float) -> float:
    """
    Returns the signed angular deviation [-180, +180] between the initial heading and the heading ahead:
    - positive (> +11°): road curves RIGHT ('right')
    - negative (< -11°): road curves LEFT ('left')
    - near 0 ([-11°, +11°]): STRAIGHT ('straight')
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


def _stitch_contiguous_ways(
    ways: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[int]]:
    """
    Reconstructs continuous road axes by stitching together short OSM segments that share a
    degree-2 node and the same road key `(name, ref, highway)`, while preserving the exact set
    of true junctions (nodes shared by >= 3 segments or between two roads with different keys).
    """
    node_ways: dict[int, list[int]] = {}
    parsed: list[dict[str, Any]] = []
    for idx, w in enumerate(ways):
        raw_geom = w.get("geometry") or []
        raw_nodes = w.get("nodes") or []
        pts = [(float(g["lat"]), float(g["lon"])) for g in raw_geom if "lat" in g and "lon" in g]
        if len(pts) < 2:
            continue
        nodes = [int(n) for n in raw_nodes] if len(raw_nodes) == len(pts) else []
        tags = w.get("tags") or {}
        entry = {
            "id": w.get("id"),
            "pts": pts,
            "nodes": nodes,
            "tags": tags,
            "key": (
                str(tags.get("name") or "").strip().lower(),
                str(tags.get("ref") or "").strip().lower(),
                str(tags.get("highway") or "").strip().lower(),
            ),
        }
        p_idx = len(parsed)
        parsed.append(entry)
        for nid in set(nodes):
            node_ways.setdefault(nid, []).append(p_idx)

    # A true junction is a node connected to >= 3 segments OR linking two ways with distinct keys
    junction_nodes: set[int] = set()
    stitchable_nodes: dict[int, tuple[int, int]] = {}
    for nid, w_indices in node_ways.items():
        if len(w_indices) >= 3:
            junction_nodes.add(nid)
        elif len(w_indices) == 2:
            a, b = w_indices
            if parsed[a]["key"] != parsed[b]["key"]:
                junction_nodes.add(nid)
            else:
                # Verify that `nid` is an endpoint of both segments before stitching end-to-end
                na, nb = parsed[a]["nodes"], parsed[b]["nodes"]
                if na and nb and (nid in (na[0], na[-1])) and (nid in (nb[0], nb[-1])):
                    stitchable_nodes[nid] = (a, b)
                else:
                    junction_nodes.add(nid)

    # Greedy stitching of contiguous segment chains across stitchable nodes
    visited: set[int] = set()
    adj: dict[int, list[tuple[int, int]]] = {}
    for nid, (a, b) in stitchable_nodes.items():
        adj.setdefault(a, []).append((b, nid))
        adj.setdefault(b, []).append((a, nid))

    stitched: list[dict[str, Any]] = []
    for start_idx in range(len(parsed)):
        if start_idx in visited:
            continue
        if start_idx not in adj:
            visited.add(start_idx)
            stitched.append(parsed[start_idx])
            continue

        # Walk back to a free endpoint if the component is not a closed loop
        comp_start = start_idx
        if len(adj[start_idx]) == 2:
            cur = start_idx
            seen_walk = {cur}
            while len(adj.get(cur, [])) == 2:
                nxt = next((nb for nb, _ in adj[cur] if nb not in seen_walk), None)
                if nxt is None:
                    break
                seen_walk.add(nxt)
                cur = nxt
            comp_start = cur

        visited.add(comp_start)
        chain_pts = list(parsed[comp_start]["pts"])
        chain_nodes = list(parsed[comp_start]["nodes"])
        cur_idx = comp_start

        # Extend forward as long as a neighboring segment attaches to either end
        while True:
            extended = False
            for nb_idx, shared_nid in adj.get(cur_idx, []):
                if nb_idx in visited:
                    continue
                nb_pts = list(parsed[nb_idx]["pts"])
                nb_nodes = list(parsed[nb_idx]["nodes"])
                if not chain_nodes or not nb_nodes:
                    continue
                if chain_nodes[-1] == shared_nid:
                    if nb_nodes[0] == shared_nid:
                        chain_pts.extend(nb_pts[1:])
                        chain_nodes.extend(nb_nodes[1:])
                    elif nb_nodes[-1] == shared_nid:
                        chain_pts.extend(list(reversed(nb_pts))[1:])
                        chain_nodes.extend(list(reversed(nb_nodes))[1:])
                    else:
                        continue
                elif chain_nodes[0] == shared_nid:
                    if nb_nodes[-1] == shared_nid:
                        chain_pts = nb_pts[:-1] + chain_pts
                        chain_nodes = nb_nodes[:-1] + chain_nodes
                    elif nb_nodes[0] == shared_nid:
                        chain_pts = list(reversed(nb_pts))[:-1] + chain_pts
                        chain_nodes = list(reversed(nb_nodes))[:-1] + chain_nodes
                    else:
                        continue
                else:
                    continue
                visited.add(nb_idx)
                cur_idx = nb_idx
                extended = True
                break
            if not extended:
                break

        stitched.append(
            {
                "id": parsed[comp_start]["id"],
                "pts": chain_pts,
                "nodes": chain_nodes,
                "tags": parsed[comp_start]["tags"],
            }
        )

    return stitched, junction_nodes


def match_polylines_by_geometry(
    elements: list[dict[str, Any]],
    *,
    target_azimuth_deg: float | None,
    expected_curve: CurveDirection = "any",
    require_junction_ahead: bool = False,
    azimuth_tolerance_deg: float = 24.0,
    max_results: int = 10,
) -> list[dict[str, Any]]:
    """
    Mathematically analyzes OSM `way` polylines (with contiguous segment stitching) to find
    exact road stretches matching `(optional azimuth + curve direction + optional junction)`.
    If `target_azimuth_deg` is None, evaluates all headings without a due-North bias.
    """
    ways = [el for el in elements if el.get("type") == "way" and len(el.get("geometry") or []) >= 2]
    if not ways:
        return []

    stitched_ways, junction_nodes = _stitch_contiguous_ways(ways)

    candidates: list[dict[str, Any]] = []
    norm_target = target_azimuth_deg % 360.0 if target_azimuth_deg is not None else None

    for w in stitched_ways:
        pts_fwd = w["pts"]
        raw_nodes = w["nodes"]
        if len(pts_fwd) < 2:
            continue

        tags = w["tags"]
        highway = str(tags.get("highway") or "")
        name = str(tags.get("name") or "")
        ref = str(tags.get("ref") or "")
        way_id = w.get("id")

        # Test both travel directions along the roadway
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

            # Sample candidate camera positions every ~35 m along the road
            step_m = max(30.0, min(80.0, total_len / 8.0))
            d_pos = 0.0
            while d_pos + 35.0 <= total_len:
                p0 = _point_at_distance(pts, cum_d, d_pos)
                p_near = _point_at_distance(pts, cum_d, min(total_len, d_pos + 35.0))
                if p0 is None or p_near is None:
                    break

                b_init = forward_bearing_deg(p0[0], p0[1], p_near[0], p_near[1])
                if norm_target is not None:
                    az_err = azimuth_delta(b_init, norm_target) or 0.0
                    az_ok = az_err <= azimuth_tolerance_deg
                else:
                    az_err = 0.0
                    az_ok = True
                if az_ok:
                    # Measure the turn between 45 m and 140 m ahead of the camera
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
                        # Check whether an intersection node lies within ~160 m ahead
                        has_junc = str(tags.get("junction") or "") == "roundabout"
                        if node_ids and not has_junc:
                            for n_idx, nd_dist in enumerate(cum_d):
                                if d_pos + 8.0 <= nd_dist <= d_pos + 165.0 and node_ids[n_idx] in junction_nodes:
                                    has_junc = True
                                    break

                        if not require_junction_ahead or has_junc:
                            az_score = (
                                max(0.0, 1.0 - (az_err / max(1.0, azimuth_tolerance_deg)))
                                if norm_target is not None
                                else 0.65
                            )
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
                                    x for x in (ref, name, highway, f"heading {b_init:.0f}°", f"curve {curve_cls}") if x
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
    road_azimuth_deg: float | None = None,
    curve_direction: CurveDirection = "any",
    highway_filter: str = DEFAULT_HIGHWAY_FILTER,
    require_junction_ahead: bool = False,
    max_ways: int = MAX_GEOM_WAYS_CAP,
    user_agent: str = "OpenRaven-GEOINT/1.0",
    mirrors: tuple[str, ...] = OVERPASS_MIRRORS,
) -> dict[str, Any]:
    """
    Queries Overpass for vector road geometries within the convergence area and
    mathematically filters those whose azimuth, curve direction, and junctions match.
    """
    t0 = time.monotonic()
    if not (-90.0 <= center_lat <= 90.0 and -180.0 <= center_lng <= 180.0):
        return {"validated": False, "error": "Invalid coordinates.", "matches": [], "query_ql": ""}

    radius = int(max(200, min(5000, round(search_radius_m))))
    clamped_ways = int(max(50, min(MAX_GEOM_WAYS_CAP, int(max_ways))))
    clean_hw = highway_filter.strip().lower()
    if not _SAFE_HIGHWAY_RE.match(clean_hw):
        clean_hw = DEFAULT_HIGHWAY_FILTER

    query_ql = (
        f'[out:json][timeout:15];'
        f'way["highway"~"^({clean_hw})$"](around:{radius},{center_lat:.6f},{center_lng:.6f});'
        f'out body geom {clamped_ways};'
    )

    payload, endpoint, err = await post_overpass_hedged(
        query_ql,
        user_agent=user_agent,
        mirrors=mirrors,
        timeout_s=17.0,
    )
    if payload is not None and err is None:
        elements = payload.get("elements") or []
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

    return {
        "validated": True,
        "query_ql": query_ql,
        "endpoint_used": endpoint or (mirrors[0] if mirrors else ""),
        "ways_scanned": 0,
        "elements_found": 0,
        "extracted_points": [],
        "error": err or "No reachable Overpass mirror",
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }
