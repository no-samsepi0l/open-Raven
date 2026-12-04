"""Phase 4A: Zero-Street-View camera calibration (GeoCalib / EXIF+VP) and Ground-to-OSM BEV matcher."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
import math
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

from PIL import Image, ImageOps

from backend.providers.base import azimuth_delta, haversine_m
from backend.schemas.investigation import ExifMetadata
from backend.tools.osm_geometry_matcher import forward_bearing_deg
from backend.tools.osm_geospatial import OVERPASS_MIRRORS, post_overpass_hedged

logger = logging.getLogger(__name__)

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

CalibrationMethod = Literal["geocalib", "exif_vp", "vanishing_point", "default"]

_FLOAT_RE = re.compile(r"(\d+(?:\.\d+)?)")


@dataclass
class CameraCalibrationResult:
    """Estimated pinhole intrinsics and camera horizon geometry for Ground-to-OSM BEV projection."""

    fov_h_deg: float
    fov_v_deg: float
    focal_length_px: float
    pitch_deg: float
    roll_deg: float
    horizon_y_norm: float
    method: CalibrationMethod
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CrossViewOsmMatch:
    """Candidate pose scored by projecting the ground photo BEV against local OSM roads and buildings."""

    item_id: str
    lat: float
    lng: float
    heading_deg: float
    bev_score: int
    road_alignment: float
    building_alignment: float
    intersection_match: bool
    osm_geometry_score: int
    backend: str
    label: str
    distance_from_center_m: float = 0.0


def _module_installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def get_crossview_osm_status() -> dict[str, Any]:
    """Report availability of optional neural calibrators/matchers and the pure-CPU BEV OSM engine."""
    geocalib_installed = _module_installed("geocalib")
    osmloc_installed = _module_installed("osmloc")
    cpu_bev_available = np is not None and cv2 is not None
    return {
        "available": bool(cpu_bev_available or np is not None or geocalib_installed or osmloc_installed),
        "geocalib_installed": bool(geocalib_installed),
        "osmloc_installed": bool(osmloc_installed),
        "cpu_bev_available": bool(cpu_bev_available),
    }


def _pil_from_bytes(image_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(image_bytes)) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = (transposed if transposed is not None else img).convert("RGB")
        rgb.load()
        return rgb


def _default_calibration(width: int = 1280, height: int = 960) -> CameraCalibrationResult:
    w = max(64, int(width))
    h = max(64, int(height))
    fl_px = float(max(w, h)) * (28.0 / 36.0)
    fov_h = 2.0 * math.degrees(math.atan(w / (2.0 * fl_px)))
    fov_v = 2.0 * math.degrees(math.atan(h / (2.0 * fl_px)))
    return CameraCalibrationResult(
        fov_h_deg=round(max(20.0, min(125.0, fov_h)), 2),
        fov_v_deg=round(max(15.0, min(110.0, fov_v)), 2),
        focal_length_px=round(fl_px, 2),
        pitch_deg=0.0,
        roll_deg=0.0,
        horizon_y_norm=0.5,
        method="default",
        confidence=0.25,
    )


def _extract_35mm_equiv_focal(exif: ExifMetadata | None) -> float | None:
    """Estimate 35 mm full-frame equivalent focal length from EXIF tags."""
    if exif is None:
        return None
    raw_tags = exif.raw_tags or {}
    for key in (
        "FocalLengthIn35mmFilm",
        "FocalLengthIn35mmFormat",
        "EXIF FocalLengthIn35mmFilm",
    ):
        val = raw_tags.get(key)
        if val:
            m = _FLOAT_RE.search(str(val))
            if m:
                parsed = float(m.group(1))
                if 10.0 <= parsed <= 400.0:
                    return parsed

    fl = exif.focal_length_mm
    if fl is None or not math.isfinite(fl) or fl <= 0.0:
        return None
    if 12.0 <= fl <= 400.0:
        return float(fl)
    if 1.5 <= fl < 12.0:
        # Smartphone physical sensor focal length (typically 4..7 mm -> ~24..42 mm eq.)
        return max(18.0, min(65.0, float(fl) * 6.0))
    return None


def _try_geocalib_calibration(pil_img: Image.Image) -> CameraCalibrationResult | None:
    """Tier 1: Optional neural camera calibration via GeoCalib (only when installed and hub allowed)."""
    if (
        os.environ.get("OPEN_RAVEN_DISABLE_HUB", "0") == "1"
        or os.environ.get("OPEN_RAVEN_DISABLE_GEOCALIB", "0") == "1"
        or not _module_installed("geocalib")
        or np is None
    ):
        return None
    try:
        import torch
        from geocalib import GeoCalib  # type: ignore[import-not-found]

        w, h = pil_img.size
        model = GeoCalib(weights="pinhole").eval()
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
        with torch.inference_mode():
            res = model.calibrate(tensor)
        cam = res.get("camera")
        grav = res.get("gravity")
        if cam is None:
            return None
        f_vals = cam.f.detach().cpu().numpy().reshape(-1)
        fl_px = float(f_vals[0]) if len(f_vals) else float(max(w, h)) * (28.0 / 36.0)
        fl_px = max(float(max(w, h)) * 0.25, min(float(max(w, h)) * 6.0, fl_px))
        fov_h = 2.0 * math.degrees(math.atan(w / (2.0 * fl_px)))
        fov_v = 2.0 * math.degrees(math.atan(h / (2.0 * fl_px)))

        pitch_deg = 0.0
        roll_deg = 0.0
        if grav is not None:
            rp = getattr(grav, "rp", None)
            if rp is not None:
                rp_arr = rp.detach().cpu().numpy().reshape(-1)
                if len(rp_arr) >= 2:
                    roll_deg = float(math.degrees(rp_arr[0]))
                    pitch_deg = float(math.degrees(rp_arr[1]))
        pitch_deg = max(-35.0, min(35.0, pitch_deg))
        roll_deg = max(-20.0, min(20.0, roll_deg))
        horizon_y_norm = max(0.25, min(0.75, 0.5 + (fl_px * math.tan(math.radians(pitch_deg))) / max(1.0, float(h))))
        return CameraCalibrationResult(
            fov_h_deg=round(max(20.0, min(125.0, fov_h)), 2),
            fov_v_deg=round(max(15.0, min(110.0, fov_v)), 2),
            focal_length_px=round(fl_px, 2),
            pitch_deg=round(pitch_deg, 2),
            roll_deg=round(roll_deg, 2),
            horizon_y_norm=round(horizon_y_norm, 4),
            method="geocalib",
            confidence=0.90,
        )
    except Exception as exc:
        logger.debug("GeoCalib calibration skipped (%s) -> falling back to CPU EXIF/VP.", exc)
        return None


def _weighted_median(values: list[float], weights: list[float]) -> float:
    if not values:
        return 0.0
    pairs = sorted(zip(values, weights, strict=True), key=lambda kv: kv[0])
    total = sum(max(1e-6, w) for _, w in pairs)
    acc = 0.0
    half = 0.5 * total
    for v, w in pairs:
        acc += max(1e-6, w)
        if acc >= half:
            return float(v)
    return float(pairs[-1][0])


def calibrate_camera_intrinsics(
    image_bytes: bytes,
    exif: ExifMetadata | None = None,
) -> CameraCalibrationResult:
    """
    Estimate camera FOV, focal length, roll, pitch, and normalized horizon line.
      - Tier 1: GeoCalib (optional neural calibrator when installed and hub enabled).
      - Tier 2: Pure-CPU EXIF 35mm-eq focal length + OpenCV Canny/HoughLinesP vertical-edge roll
        and dominant perspective vanishing-point horizon estimation.
      - Safe fallback to 'default' if the image cannot be decoded.
    """
    if not image_bytes:
        return _default_calibration()

    try:
        pil_img = _pil_from_bytes(image_bytes)
    except Exception:
        return _default_calibration()

    w, h = pil_img.size
    if w < 32 or h < 32:
        return _default_calibration(w, h)

    # Tier 1: Optional neural GeoCalib
    geocalib_res = _try_geocalib_calibration(pil_img)
    if geocalib_res is not None:
        return geocalib_res

    # Tier 2: EXIF focal length + OpenCV Canny/HoughLinesP vertical roll + VP horizon
    fl_35mm = _extract_35mm_equiv_focal(exif)
    has_exif_fl = fl_35mm is not None
    eff_35mm = fl_35mm if fl_35mm is not None else 28.0
    focal_length_px = float(max(w, h)) * (eff_35mm / 36.0)
    focal_length_px = max(float(max(w, h)) * 0.30, min(float(max(w, h)) * 6.0, focal_length_px))
    fov_h_deg = max(20.0, min(125.0, 2.0 * math.degrees(math.atan(w / (2.0 * focal_length_px)))))
    fov_v_deg = max(15.0, min(110.0, 2.0 * math.degrees(math.atan(h / (2.0 * focal_length_px)))))

    roll_deg = 0.0
    horizon_y_norm = 0.48
    vp_intersections_count = 0
    vert_count = 0

    if cv2 is not None and np is not None:
        scale = min(1.0, 640.0 / float(max(w, h)))
        sw = max(64, int(round(w * scale)))
        sh = max(64, int(round(h * scale)))
        rgb = np.asarray(pil_img.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        edges = cv2.Canny(blurred, 50, 150)

        min_len = max(18, min(sw, sh) // 14)
        lines = cv2.HoughLinesP(
            edges,
            rho=1.0,
            theta=math.pi / 180.0,
            threshold=32,
            minLineLength=min_len,
            maxLineGap=10,
        )

        vert_devs: list[float] = []
        vert_ws: list[float] = []
        # Perspective segments: (x1, y1, x2, y2, angle_deg, length)
        persp_lines: list[tuple[float, float, float, float, float, float]] = []

        if lines is not None:
            flat_lines = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
            for seg in flat_lines[:240]:
                x1, y1, x2, y2 = (float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3]))
                dx = x2 - x1
                dy = y2 - y1
                length = math.hypot(dx, dy)
                if length < min_len:
                    continue
                # Angle in (-90, 90] degrees relative to horizontal (+x)
                ang = math.degrees(math.atan2(dy, dx))
                if ang > 90.0:
                    ang -= 180.0
                elif ang <= -90.0:
                    ang += 180.0

                abs_ang = abs(ang)
                if abs_ang >= 72.0:
                    # Near-vertical architectural line: deviation from vertical (+/-90 deg)
                    dev = (90.0 - ang) if ang > 0.0 else (-90.0 - ang)
                    if abs(dev) <= 18.0:
                        vert_devs.append(dev)
                        vert_ws.append(length)
                elif 10.0 <= abs_ang <= 68.0:
                    persp_lines.append((x1, y1, x2, y2, ang, length))

        vert_count = len(vert_devs)
        if vert_count >= 2:
            roll_deg = max(-15.0, min(15.0, _weighted_median(vert_devs, vert_ws)))

        # Keep top 48 longest perspective segments to bound O(K^2) VP intersections cleanly
        persp_lines.sort(key=lambda item: item[5], reverse=True)
        persp_top = persp_lines[:48]

        vp_ys: list[float] = []
        vp_ws: list[float] = []
        for i in range(len(persp_top)):
            x1, y1, x2, y2, a1, l1 = persp_top[i]
            for j in range(i + 1, len(persp_top)):
                x3, y3, x4, y4, a2, l2 = persp_top[j]
                # Require opposite or sufficiently distinct slopes for well-conditioned intersection
                if abs(a1 - a2) < 16.0:
                    continue
                denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
                if abs(denom) < 1e-6:
                    continue
                det1 = x1 * y2 - y1 * x2
                det2 = x3 * y4 - y3 * x4
                ix = (det1 * (x3 - x4) - (x1 - x2) * det2) / denom
                iy = (det1 * (y3 - y4) - (y1 - y2) * det2) / denom
                if -0.45 * sw <= ix <= 1.45 * sw and 0.15 * sh <= iy <= 0.85 * sh:
                    # Prefer opposite-sign perspective lines converging near horizontal center
                    sign_bonus = 1.6 if (a1 * a2 < 0.0) else 0.7
                    center_bonus = max(0.35, 1.0 - abs((ix / sw) - 0.5))
                    vp_ys.append(iy / float(sh))
                    vp_ws.append(min(l1, l2) * sign_bonus * center_bonus)

        vp_intersections_count = len(vp_ys)
        if vp_intersections_count >= 2:
            horizon_y_norm = max(0.25, min(0.75, _weighted_median(vp_ys, vp_ws)))
        else:
            # Soft sky-to-ground gradient transition estimate when few straight perspective lines exist
            row_edges = edges.mean(axis=1).astype(np.float32)
            # Scan middle band [25%..75%] for strongest structural transition
            y_lo = int(sh * 0.25)
            y_hi = int(sh * 0.75)
            if y_hi > y_lo + 4:
                cumsum = np.cumsum(row_edges)
                total_e = float(cumsum[-1])
                if total_e > 1e-3:
                    # Horizon sits roughly where upper low-edge sky meets lower textured ground
                    upper_frac = cumsum[y_lo:y_hi] / total_e
                    idx_tr = int(np.argmin(np.abs(upper_frac - 0.22)))
                    est_y = (y_lo + idx_tr) / float(sh)
                    horizon_y_norm = max(0.25, min(0.75, 0.55 * 0.48 + 0.45 * est_y))

    horizon_y_norm = max(0.25, min(0.75, horizon_y_norm))
    dy_px = (horizon_y_norm - 0.5) * float(h)
    pitch_deg = max(-35.0, min(35.0, math.degrees(math.atan2(dy_px, focal_length_px))))

    if has_exif_fl:
        method: CalibrationMethod = "exif_vp"
        conf = 0.64 + 0.02 * min(12, vp_intersections_count) + (0.04 if vert_count >= 3 else 0.0)
        conf = min(0.88, conf)
    elif vp_intersections_count >= 2 or vert_count >= 3:
        method = "vanishing_point"
        conf = 0.46 + 0.02 * min(12, vp_intersections_count) + (0.05 if vert_count >= 3 else 0.0)
        conf = min(0.76, conf)
    else:
        method = "default"
        conf = 0.30

    return CameraCalibrationResult(
        fov_h_deg=round(fov_h_deg, 2),
        fov_v_deg=round(fov_v_deg, 2),
        focal_length_px=round(focal_length_px, 2),
        pitch_deg=round(pitch_deg, 2),
        roll_deg=round(roll_deg, 2),
        horizon_y_norm=round(horizon_y_norm, 4),
        method=method,
        confidence=round(conf, 3),
    )


def build_query_bev_signature(
    image_bytes: bytes,
    calib: CameraCalibrationResult,
) -> dict[str, Any]:
    """
    Pure-CPU inverse-perspective projection of the lower image plane below `calib.horizon_y_norm`
    into a normalized metric Bird's-Eye View descriptor:
      - Open road corridor width, centering, and forward visibility
      - Left/right lateral building-facade density (`left_facade_ratio`, `right_facade_ratio`)
      - BEV road/edge orientation distribution (`bev_edge_hist`, `dominant_bev_axis_deg`)
      - Ahead-intersection openness (`ahead_intersection_score`, `likely_intersection_ahead`)
    """
    fallback: dict[str, Any] = {
        "valid": False,
        "road_corridor_width_m": 10.0,
        "road_center_offset_m": 0.0,
        "road_visibility_ratio": 0.5,
        "left_facade_ratio": 0.35,
        "right_facade_ratio": 0.35,
        "bev_edge_hist": [1.0 / 12.0] * 12,
        "dominant_bev_axis_deg": 0.0,
        "forward_edge_ratio": 0.5,
        "cross_edge_ratio": 0.2,
        "ahead_intersection_score": 0.25,
        "likely_intersection_ahead": False,
        "horizon_y_norm": float(calib.horizon_y_norm),
    }
    if not image_bytes or np is None or cv2 is None:
        return fallback

    try:
        pil_img = _pil_from_bytes(image_bytes)
    except Exception:
        return fallback

    orig_w, orig_h = pil_img.size
    scale = min(1.0, 512.0 / float(max(orig_w, orig_h)))
    w = max(64, int(round(orig_w * scale)))
    h = max(64, int(round(orig_h * scale)))
    rgb = np.asarray(pil_img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 1. Inverse-Perspective Mapping (ground plane z in [4, 70] m, x in [-35, +35] m, H_cam = 1.65 m)
    bev_n = 64
    lat_grid = np.linspace(-35.0, 35.0, bev_n, dtype=np.float32)  # left (-) to right (+)
    fwd_grid = np.linspace(70.0, 4.0, bev_n, dtype=np.float32)    # row 0 = far (70 m), row N-1 = near (4 m)
    xx, zz = np.meshgrid(lat_grid, fwd_grid)

    f_px = max(30.0, float(calib.focal_length_px) * scale)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    pitch_r = math.radians(max(-30.0, min(30.0, float(calib.pitch_deg))))
    roll_r = math.radians(max(-15.0, min(15.0, float(calib.roll_deg))))
    cp, sp = math.cos(pitch_r), math.sin(pitch_r)
    cr, sr = math.cos(roll_r), math.sin(roll_r)

    h_cam = 1.65
    y_p = h_cam * cp + zz * sp
    z_p = -h_cam * sp + zz * cp
    valid_z = z_p > 0.5
    safe_z = np.where(valid_z, z_p, 1.0)

    x_r = xx * cr + y_p * sr
    y_r = -xx * sr + y_p * cr
    map_u = (cx + f_px * (x_r / safe_z)).astype(np.float32)
    map_v = (cy + f_px * (y_r / safe_z)).astype(np.float32)

    horizon_px = float(calib.horizon_y_norm) * float(h)
    valid_mask = (
        valid_z
        & (map_u >= 0.0)
        & (map_u <= float(w - 1))
        & (map_v >= max(0.0, horizon_px + 1.0))
        & (map_v <= float(h - 1))
    )

    bev_rgb = cv2.remap(
        rgb,
        map_u,
        map_v,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    bev_hsv = cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2HSV)
    bev_gray = cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Road surface heuristic in BEV: low-to-moderate saturation asphalt/concrete/stone + non-foliage
    b_h = bev_hsv[:, :, 0]
    b_s = bev_hsv[:, :, 1]
    b_v = bev_hsv[:, :, 2]
    is_veg = (b_h >= 30) & (b_h <= 92) & (b_s >= 40) & (b_v >= 25)
    gx_b = cv2.Sobel(bev_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(bev_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_b = np.hypot(gx_b, gy_b)

    road_like = valid_mask & (~is_veg) & (b_s <= 78) & (b_v >= 28) & (b_v <= 235) & (mag_b <= 95.0)

    # Estimate road corridor width & centering in near-mid corridor (z in [5, 38] m)
    mid_rows = (fwd_grid >= 5.0) & (fwd_grid <= 38.0)
    corridor_widths: list[float] = []
    corridor_centers: list[float] = []
    m_per_col = 70.0 / float(bev_n - 1)
    for r_idx in np.where(mid_rows)[0]:
        row_valid = valid_mask[r_idx]
        if int(row_valid.sum()) < 4:
            continue
        row_road = road_like[r_idx] & (np.abs(lat_grid) <= 18.0)
        road_cols = np.where(row_road)[0]
        if len(road_cols) >= 2:
            corridor_widths.append(float(len(road_cols)) * m_per_col)
            corridor_centers.append(float(lat_grid[road_cols].mean()))

    road_corridor_width_m = float(np.median(corridor_widths)) if corridor_widths else 9.0
    road_corridor_width_m = max(3.5, min(28.0, road_corridor_width_m))
    road_center_offset_m = float(np.median(corridor_centers)) if corridor_centers else 0.0
    road_center_offset_m = max(-12.0, min(12.0, road_center_offset_m))

    central_mask = valid_mask & (np.abs(xx) <= 8.0) & (zz >= 5.0) & (zz <= 48.0)
    central_cnt = int(central_mask.sum())
    road_visibility_ratio = float((road_like & central_mask).sum()) / float(max(1, central_cnt))

    # 2. Lateral building-facade density (left vs right) combining ground-view upper flanks + BEV flanks
    def _estimate_side_facade(x0_frac: float, x1_frac: float, bev_lat_lo: float, bev_lat_hi: float) -> float:
        x0 = max(0, int(w * x0_frac))
        x1 = min(w, int(w * x1_frac))
        y0 = max(0, int(h * max(0.06, calib.horizon_y_norm - 0.36)))
        y1 = min(h, int(h * min(0.92, calib.horizon_y_norm + 0.14)))
        if x1 <= x0 + 4 or y1 <= y0 + 4:
            return 0.35
        patch_hsv = hsv[y0:y1, x0:x1]
        patch_gray = gray[y0:y1, x0:x1].astype(np.float32)
        ph, ps, pv = patch_hsv[:, :, 0], patch_hsv[:, :, 1], patch_hsv[:, :, 2]

        # Exclude bright blue/white sky and green vegetation to isolate man-made vertical facades
        sky_mask = ((ph >= 90) & (ph <= 135) & (pv >= 135)) | ((ps <= 22) & (pv >= 215))
        veg_mask = (ph >= 30) & (ph <= 92) & (ps >= 38) & (pv >= 24)
        non_natural = (~sky_mask) & (~veg_mask)

        pgx = np.abs(cv2.Sobel(patch_gray, cv2.CV_32F, 1, 0, ksize=3))
        pgy = np.abs(cv2.Sobel(patch_gray, cv2.CV_32F, 0, 1, ksize=3))
        # Architectural facades exhibit crisp vertical edges (strong |gx|) and horizontal rooflines/windows
        struct_edge = ((pgx >= 28.0) | (pgy >= 28.0)) & non_natural
        non_nat_ratio = float(non_natural.mean())
        edge_density = min(1.0, float(struct_edge.mean()) * 3.4)
        ground_facade = 0.58 * non_nat_ratio + 0.42 * edge_density

        # BEV lateral flank check (occupied non-road non-veg structure beside road)
        flank_mask = valid_mask & (xx >= bev_lat_lo) & (xx <= bev_lat_hi) & (zz >= 6.0) & (zz <= 52.0)
        flank_cnt = int(flank_mask.sum())
        if flank_cnt >= 12:
            flank_struct = flank_mask & (~road_like) & (~is_veg)
            bev_facade = float(flank_struct.sum()) / float(flank_cnt)
            return max(0.0, min(1.0, 0.72 * ground_facade + 0.28 * bev_facade))
        return max(0.0, min(1.0, ground_facade))

    left_facade_ratio = _estimate_side_facade(0.0, 0.34, -32.0, -5.0)
    right_facade_ratio = _estimate_side_facade(0.66, 1.0, 5.0, 32.0)

    # 3. BEV edge orientation distribution (0 deg = straight forward along camera axis, 90 deg = perpendicular crossroad)
    inner_valid = cv2.erode(valid_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    edge_mask = inner_valid & (mag_b >= 16.0)
    if int(edge_mask.sum()) >= 8:
        # Edge tangent direction in BEV: road running vertically in BEV (forward) has horizontal gradient (large gx, gy~0)
        # tangent_deg = 0° for vertical (forward) lines, ±90° for horizontal (cross) lines
        grad_ang = np.degrees(np.arctan2(gy_b[edge_mask], gx_b[edge_mask]))
        # Convert gradient angle to edge-line axis deviation from forward axis in [-90, 90)
        line_axis = ((grad_ang + 90.0) % 180.0) - 90.0  # 0 = forward, +-90 = perpendicular cross-street
        weights_e = mag_b[edge_mask]
        hist, _ = np.histogram(line_axis, bins=12, range=(-90.0, 90.0), weights=weights_e)
        hist_sum = float(hist.sum()) or 1.0
        bev_edge_hist = [round(float(v) / hist_sum, 4) for v in hist]

        bin_centers = np.linspace(-82.5, 82.5, 12)
        dominant_bev_axis_deg = float(bin_centers[int(np.argmax(hist))])
        forward_edge_ratio = float(weights_e[np.abs(line_axis) <= 24.0].sum()) / hist_sum
        cross_edge_ratio = float(weights_e[np.abs(line_axis) >= 64.0].sum()) / hist_sum
    else:
        bev_edge_hist = [round(1.0 / 12.0, 4)] * 12
        dominant_bev_axis_deg = 0.0
        forward_edge_ratio = 0.5
        cross_edge_ratio = 0.18

    # 4. Ahead-intersection openness (lateral expansion of road surface at z in [18..55] m + cross edges)
    far_wing_mask = valid_mask & (zz >= 18.0) & (zz <= 55.0) & (np.abs(xx) >= 9.0) & (np.abs(xx) <= 28.0)
    near_wing_mask = valid_mask & (zz >= 5.0) & (zz < 18.0) & (np.abs(xx) >= 9.0) & (np.abs(xx) <= 24.0)
    far_wing_open = float((road_like & far_wing_mask).sum()) / float(max(1, int(far_wing_mask.sum())))
    near_wing_open = float((road_like & near_wing_mask).sum()) / float(max(1, int(near_wing_mask.sum())))
    lateral_widening = max(0.0, far_wing_open - near_wing_open * 0.65)
    ahead_intersection_score = max(
        0.0,
        min(1.0, 0.55 * min(1.0, cross_edge_ratio * 2.1) + 0.45 * min(1.0, lateral_widening * 1.9)),
    )
    likely_intersection_ahead = ahead_intersection_score >= 0.50

    return {
        "valid": True,
        "road_corridor_width_m": round(road_corridor_width_m, 2),
        "road_center_offset_m": round(road_center_offset_m, 2),
        "road_visibility_ratio": round(road_visibility_ratio, 3),
        "left_facade_ratio": round(left_facade_ratio, 3),
        "right_facade_ratio": round(right_facade_ratio, 3),
        "bev_edge_hist": bev_edge_hist,
        "dominant_bev_axis_deg": round(dominant_bev_axis_deg, 1),
        "forward_edge_ratio": round(forward_edge_ratio, 3),
        "cross_edge_ratio": round(cross_edge_ratio, 3),
        "ahead_intersection_score": round(ahead_intersection_score, 3),
        "likely_intersection_ahead": bool(likely_intersection_ahead),
        "horizon_y_norm": round(float(calib.horizon_y_norm), 4),
    }


def _to_camera_local_m(
    lat: float,
    lng: float,
    pose_lat: float,
    pose_lng: float,
    sin_h: float,
    cos_h: float,
    m_per_deg_lng: float,
) -> tuple[float, float]:
    """Project (lat, lng) into camera-local metric coordinates (lateral_m, forward_m)."""
    d_north = (lat - pose_lat) * 111320.0
    dlng = ((lng - pose_lng + 540.0) % 360.0) - 180.0
    d_east = dlng * m_per_deg_lng
    forward_m = d_north * cos_h + d_east * sin_h
    lateral_m = -d_north * sin_h + d_east * cos_h
    return lateral_m, forward_m


def _extract_way_coords(way: dict[str, Any]) -> list[tuple[float, float]]:
    raw_geom = way.get("geometry") or []
    pts: list[tuple[float, float]] = []
    for g in raw_geom:
        if isinstance(g, dict) and "lat" in g and "lon" in g:
            pts.append((float(g["lat"]), float(g["lon"])))
        elif isinstance(g, (tuple, list)) and len(g) >= 2:
            pts.append((float(g[0]), float(g[1])))
    return pts


def score_osm_pose_against_bev(
    query_sig: dict[str, Any],
    pose_lat: float,
    pose_lng: float,
    heading_deg: float,
    osm_ways: list[dict[str, Any]],
    osm_buildings: list[dict[str, Any]],
    *,
    road_curve_ahead: str = "unknown",
) -> dict[str, Any]:
    """
    Project nearby OSM road polylines (`highway`) and building footprints (`building`) into
    camera-local metric coordinates (`forward_m in [0, 80]`, `lateral_m in [-40, +40]`) rotated
    by `heading_deg`, and score geometric agreement against `query_sig`.
    """
    h_rad = math.radians(heading_deg % 360.0)
    sin_h = math.sin(h_rad)
    cos_h = math.cos(h_rad)
    m_per_deg_lng = max(12000.0, 111320.0 * math.cos(math.radians(max(-80.0, min(80.0, pose_lat)))))

    q_left = float(query_sig.get("left_facade_ratio", 0.35))
    q_right = float(query_sig.get("right_facade_ratio", 0.35))
    q_offset = float(query_sig.get("road_center_offset_m", 0.0))
    q_wants_inter = bool(query_sig.get("likely_intersection_ahead", False))
    q_inter_score = float(query_sig.get("ahead_intersection_score", 0.25))

    # 1. Analyze OSM road segments in camera-local coordinates (forward [0, 80], lateral [-40, 40])
    aligned_len_m = 0.0
    cross_len_m = 0.0
    near_center_hit = False
    best_near_lat_err = 99.0
    near_lat_samples: list[float] = []
    far_lat_samples: list[float] = []
    node_way_info: dict[int, list[tuple[int, float]]] = {}
    node_local_pos: dict[int, tuple[float, float]] = {}

    for w_idx, way in enumerate(osm_ways):
        pts = _extract_way_coords(way)
        if len(pts) < 2:
            continue
        raw_nodes = way.get("nodes") or []
        local_pts = [
            _to_camera_local_m(lat, lng, pose_lat, pose_lng, sin_h, cos_h, m_per_deg_lng)
            for lat, lng in pts
        ]

        if len(raw_nodes) == len(local_pts):
            for idx_n, (nid, lp) in enumerate(zip(raw_nodes, local_pts, strict=True)):
                nid_int = int(nid)
                p_a = local_pts[max(0, idx_n - 1)]
                p_b = local_pts[min(len(local_pts) - 1, idx_n + 1)]
                ang_mod = math.degrees(math.atan2(p_b[0] - p_a[0], p_b[1] - p_a[1])) % 180.0
                node_way_info.setdefault(nid_int, []).append((w_idx, ang_mod))
                node_local_pos[nid_int] = lp
        else:
            # Quantize vertices to 2 m buckets for junction detection when node IDs are absent
            for idx_n, (lx, lz) in enumerate(local_pts):
                if -42.0 <= lx <= 42.0 and -5.0 <= lz <= 82.0:
                    p_a = local_pts[max(0, idx_n - 1)]
                    p_b = local_pts[min(len(local_pts) - 1, idx_n + 1)]
                    ang_mod = math.degrees(math.atan2(p_b[0] - p_a[0], p_b[1] - p_a[1])) % 180.0
                    key = int(round(lx * 0.5)) * 10000 + int(round(lz * 0.5))
                    node_way_info.setdefault(key, []).append((w_idx, ang_mod))
                    node_local_pos[key] = (lx, lz)

        for k in range(len(local_pts) - 1):
            x0, z0 = local_pts[k]
            x1, z1 = local_pts[k + 1]
            # Coarse AABB reject against camera-local window
            if max(z0, z1) < -10.0 or min(z0, z1) > 85.0 or max(x0, x1) < -42.0 or min(x0, x1) > 42.0:
                continue

            dx = x1 - x0
            dz = z1 - z0
            seg_len = math.hypot(dx, dz)
            if seg_len < 0.5:
                continue

            # Sample along segment every ~4 m to measure corridor presence accurately
            n_sub = max(2, min(25, int(math.ceil(seg_len / 4.0))))
            # Angle of segment relative to forward axis (+z): 0 deg = parallel, 90 deg = perpendicular
            seg_ang_deg = math.degrees(math.atan2(abs(dx), abs(dz)))
            cos2_fwd = math.cos(math.radians(seg_ang_deg)) ** 2
            sub_len = seg_len / float(n_sub)

            for s in range(n_sub):
                t = (s + 0.5) / float(n_sub)
                sx = x0 + dx * t
                sz = z0 + dz * t
                if not (0.0 <= sz <= 80.0 and -40.0 <= sx <= 40.0):
                    continue

                if seg_ang_deg <= 35.0:
                    lat_err = abs(sx - q_offset)
                    if lat_err <= 16.0:
                        weight_lat = math.exp(-0.5 * ((lat_err / 7.5) ** 2))
                        aligned_len_m += sub_len * cos2_fwd * weight_lat
                        if sz <= 32.0 and lat_err < best_near_lat_err:
                            best_near_lat_err = lat_err
                            if lat_err <= 9.0:
                                near_center_hit = True
                        if 4.0 <= sz <= 24.0 and lat_err <= 14.0:
                            near_lat_samples.append(sx)
                        elif 36.0 <= sz <= 74.0 and abs(sx) <= 28.0:
                            far_lat_samples.append(sx)
                elif seg_ang_deg >= 50.0:
                    if 8.0 <= sz <= 70.0 and abs(sx) <= 22.0:
                        cross_len_m += sub_len

    # Road alignment score in [0, 1]
    corridor_cov = min(1.0, aligned_len_m / 48.0)
    near_prox = math.exp(-0.5 * ((best_near_lat_err / 9.0) ** 2)) if best_near_lat_err < 90.0 else 0.0
    road_alignment = 0.65 * corridor_cov + 0.35 * near_prox
    if not near_center_hit and aligned_len_m < 12.0:
        road_alignment *= 0.45

    # Curve consistency check when forensic road curve is known
    curve_consistent: bool | None = None
    curve_adj = 0.0
    if road_curve_ahead in ("left", "right", "straight") and near_lat_samples and far_lat_samples:
        lat_shift = (sum(far_lat_samples) / len(far_lat_samples)) - (sum(near_lat_samples) / len(near_lat_samples))
        if road_curve_ahead == "right":
            curve_consistent = lat_shift >= 3.5
            curve_adj = 0.10 if lat_shift >= 3.5 else (-0.14 if lat_shift <= -4.5 else -0.02)
        elif road_curve_ahead == "left":
            curve_consistent = lat_shift <= -3.5
            curve_adj = 0.10 if lat_shift <= -3.5 else (-0.14 if lat_shift >= 4.5 else -0.02)
        else:  # straight
            curve_consistent = abs(lat_shift) <= 8.5
            curve_adj = 0.06 if abs(lat_shift) <= 8.5 else -0.10
    road_alignment = max(0.0, min(1.0, road_alignment + curve_adj))

    # Intersection ahead detection in OSM (3+ ways OR 2 ways meeting at >= 25 deg angle, or crossing road)
    has_junction_node = False
    for nid, entries in node_way_info.items():
        pos = node_local_pos.get(nid)
        if pos is None or not (8.0 <= pos[1] <= 70.0 and abs(pos[0]) <= 18.0):
            continue
        distinct_ways = {e[0] for e in entries}
        if len(distinct_ways) >= 3:
            has_junction_node = True
            break
        if len(distinct_ways) == 2:
            angs = [e[1] for e in entries]
            max_diff = max(
                min(abs(a - b), 180.0 - abs(a - b))
                for i_a, a in enumerate(angs)
                for b in angs[i_a + 1 :]
            )
            if max_diff >= 25.0:
                has_junction_node = True
                break
    osm_has_intersection_ahead = bool(has_junction_node or cross_len_m >= 14.0)
    intersection_match = bool(osm_has_intersection_ahead == q_wants_inter)

    # 2. Rasterize OSM building footprints into camera-local 80x80 grid (1 m/px: x in [-40,40), z in [0,80))
    osm_left_facade = 0.0
    osm_right_facade = 0.0
    has_any_buildings_in_dataset = len(osm_buildings) > 0

    if np is not None and has_any_buildings_in_dataset:
        grid_bldg = np.zeros((80, 80), dtype=np.uint8)
        for bldg in osm_buildings:
            b_pts = _extract_way_coords(bldg)
            if len(b_pts) < 3:
                continue
            local_poly = [
                _to_camera_local_m(lat, lng, pose_lat, pose_lng, sin_h, cos_h, m_per_deg_lng)
                for lat, lng in b_pts
            ]
            xs = [p[0] for p in local_poly]
            zs = [p[1] for p in local_poly]
            if max(zs) < 0.0 or min(zs) > 80.0 or max(xs) < -40.0 or min(xs) > 40.0:
                continue
            if cv2 is not None:
                poly_px = np.array(
                    [[int(round(lx + 40.0)), int(round(lz))] for lx, lz in local_poly],
                    dtype=np.int32,
                ).reshape((-1, 1, 2))
                cv2.fillPoly(grid_bldg, [poly_px], 1)
            else:
                # Pure-NumPy bounding-box footprint fallback
                x_lo = max(0, int(math.floor(min(xs) + 40.0)))
                x_hi = min(80, int(math.ceil(max(xs) + 40.0)))
                z_lo = max(0, int(math.floor(min(zs))))
                z_hi = min(80, int(math.ceil(max(zs))))
                grid_bldg[z_lo:z_hi, x_lo:x_hi] = 1

        # Left flank: lateral [-34, -4] -> cols [6, 36], forward [4, 64] -> rows [4, 64]
        # Right flank: lateral [+4, +34] -> cols [44, 74], forward [4, 64] -> rows [4, 64]
        left_occ = float(grid_bldg[4:64, 6:36].mean())
        right_occ = float(grid_bldg[4:64, 44:74].mean())
        # Dense urban facades cover ~35-55% of the 30m lateral strip; scale smoothly onto [0, 1]
        osm_left_facade = min(1.0, left_occ * 2.4)
        osm_right_facade = min(1.0, right_occ * 2.4)

    if has_any_buildings_in_dataset:
        diff_l = abs(osm_left_facade - q_left)
        diff_r = abs(osm_right_facade - q_right)
        # Bonus when left/right asymmetry agrees (e.g., buildings only on left side)
        q_asym = q_left - q_right
        o_asym = osm_left_facade - osm_right_facade
        asym_bonus = 0.08 if (abs(q_asym) >= 0.18 and abs(o_asym) >= 0.15 and q_asym * o_asym > 0.0) else 0.0
        building_alignment = max(0.0, min(1.0, 1.0 - 0.58 * (diff_l + diff_r) + asym_bonus))
    else:
        # No buildings returned in dataset: open rural query agrees well; dense urban query gets conservative score
        avg_q_fac = 0.5 * (q_left + q_right)
        building_alignment = max(0.32, min(0.85, 0.85 - 0.65 * avg_q_fac))

    # 3. Intersection & fused BEV score (0..100, capped at 95 for CPU geometric BEV)
    if osm_has_intersection_ahead:
        inter_agreement = 0.45 + 0.55 * q_inter_score
    else:
        inter_agreement = 0.45 + 0.55 * (1.0 - q_inter_score)

    osm_geometry_score = int(
        round(max(0.0, min(99.0, (0.76 * road_alignment + 0.24 * inter_agreement) * 100.0)))
    )
    fused = 0.50 * road_alignment + 0.35 * building_alignment + 0.15 * inter_agreement
    bev_score = int(round(max(0.0, min(95.0, fused * 100.0))))

    return {
        "bev_score": bev_score,
        "road_alignment": round(road_alignment, 3),
        "building_alignment": round(building_alignment, 3),
        "intersection_match": intersection_match,
        "osm_has_intersection_ahead": osm_has_intersection_ahead,
        "osm_geometry_score": osm_geometry_score,
        "osm_left_facade": round(osm_left_facade, 3),
        "osm_right_facade": round(osm_right_facade, 3),
        "curve_consistent": curve_consistent,
    }


def _build_candidate_poses(
    *,
    center_lat: float,
    center_lng: float,
    osm_ways: list[dict[str, Any]],
    candidate_points: list[dict[str, Any]] | None,
    road_azimuth_deg: float | None,
    max_poses: int = 24,
) -> list[tuple[str, float, float, list[float], str]]:
    """
    Build up to `max_poses` (default 24) candidate poses with up to 2 headings each (<= 48 total evaluations).
    Returns list of `(item_id, lat, lng, headings, label)`.
    """
    poses: list[tuple[str, float, float, list[float], str]] = []

    def _is_too_close(lat: float, lng: float, min_dist_m: float = 30.0) -> bool:
        return any(haversine_m(lat, lng, p[1], p[2]) < min_dist_m for p in poses)

    # 1. Start from caller-supplied candidate points (e.g., OSM geometry road matches already fetched)
    for idx, pt in enumerate(candidate_points or []):
        if len(poses) >= max_poses:
            break
        plat = pt.get("lat")
        plng = pt.get("lng")
        if not isinstance(plat, (int, float)) or not isinstance(plng, (int, float)):
            continue
        plat_f, plng_f = float(plat), float(plng)
        if _is_too_close(plat_f, plng_f, 25.0):
            continue

        headings: list[float] = []
        pt_bearing = pt.get("bearing_deg")
        if isinstance(pt_bearing, (int, float)):
            b = float(pt_bearing) % 360.0
            headings.append(b)
            headings.append((b + 180.0) % 360.0)
        elif road_azimuth_deg is not None:
            az = float(road_azimuth_deg) % 360.0
            headings = [az, (az + 180.0) % 360.0]
        else:
            headings = [0.0, 90.0]

        if road_azimuth_deg is not None and len(headings) == 2:
            headings.sort(key=lambda h: azimuth_delta(h, road_azimuth_deg) or 180.0)

        item_id = str(pt.get("osm_id") or f"bev_cand_{idx}")
        label = str(pt.get("label") or pt.get("road_name") or f"OSM road pose #{idx + 1}")
        poses.append((item_id, plat_f, plng_f, headings[:2], label))

    if len(poses) >= max_poses or not osm_ways:
        return poses[:max_poses]

    # 2. Extract junctions (shared nodes) + segment midpoints from fetched OSM road polylines
    node_ways: dict[int, list[tuple[float, float, float, str, str]]] = {}
    way_midpoints: list[tuple[float, str, float, float, float, str]] = []

    for w_idx, way in enumerate(osm_ways):
        pts = _extract_way_coords(way)
        if len(pts) < 2:
            continue
        tags = way.get("tags") or {}
        name = str(tags.get("name") or tags.get("ref") or tags.get("highway") or f"way_{w_idx}")
        way_id = f"way/{way.get('id', w_idx)}"
        raw_nodes = way.get("nodes") or []

        # Midpoint of polyline
        mid_i = len(pts) // 2
        p_prev = pts[max(0, mid_i - 1)]
        p_curr = pts[mid_i]
        bearing = forward_bearing_deg(p_prev[0], p_prev[1], p_curr[0], p_curr[1])
        dist_c = haversine_m(center_lat, center_lng, p_curr[0], p_curr[1])
        az_pen = 0.0
        if road_azimuth_deg is not None:
            d1 = azimuth_delta(bearing, road_azimuth_deg) or 90.0
            d2 = azimuth_delta((bearing + 180.0) % 360.0, road_azimuth_deg) or 90.0
            az_pen = min(d1, d2) * 8.0
        way_midpoints.append((dist_c + az_pen, way_id, p_curr[0], p_curr[1], bearing, name))

        if len(raw_nodes) == len(pts):
            for n_i, nid in enumerate(raw_nodes):
                p_a = pts[max(0, n_i - 1)]
                p_b = pts[min(len(pts) - 1, n_i + 1)]
                if p_a == p_b:
                    continue
                nb = forward_bearing_deg(p_a[0], p_a[1], p_b[0], p_b[1])
                node_ways.setdefault(int(nid), []).append((pts[n_i][0], pts[n_i][1], nb, way_id, name))

    # Prioritize true road junctions first (rich geometric disambiguation)
    junction_candidates: list[tuple[float, str, float, float, float, str]] = []
    for nid, entries in node_ways.items():
        if len(entries) < 2:
            continue
        jlat, jlng, jbearing, jwid, jname = entries[0]
        dist_c = haversine_m(center_lat, center_lng, jlat, jlng)
        names = list(dict.fromkeys(e[4] for e in entries if e[4]))[:2]
        lbl = " × ".join(names) if len(names) >= 2 else f"{jname} (junction)"
        junction_candidates.append((dist_c, f"junc/{nid}", jlat, jlng, jbearing, lbl))

    junction_candidates.sort(key=lambda item: item[0])
    way_midpoints.sort(key=lambda item: item[0])

    for _rank_key, pid, plat, plng, b, lbl in [*junction_candidates, *way_midpoints]:
        if len(poses) >= max_poses:
            break
        if _is_too_close(plat, plng, 40.0):
            continue
        headings = [b % 360.0, (b + 180.0) % 360.0]
        if road_azimuth_deg is not None:
            headings.sort(key=lambda h: azimuth_delta(h, road_azimuth_deg) or 180.0)
        poses.append((pid, plat, plng, headings, lbl))

    return poses[:max_poses]


async def match_ground_to_osm_bev(
    image_bytes: bytes,
    *,
    center_lat: float,
    center_lng: float,
    search_radius_m: float = 1200.0,
    exif: ExifMetadata | None = None,
    road_azimuth_deg: float | None = None,
    road_curve_ahead: str = "unknown",
    candidate_points: list[dict[str, Any]] | None = None,
    max_results: int = 5,
    user_agent: str = "OpenRaven-GEOINT/1.0",
    mirrors: tuple[str, ...] = OVERPASS_MIRRORS,
) -> tuple[CameraCalibrationResult, list[CrossViewOsmMatch]]:
    """
    Phase 4A zero-Street-View Ground-to-OSM Bird's-Eye View matcher:
      1. Calibrate camera intrinsics + horizon (`calibrate_camera_intrinsics`).
      2. Project the ground image into a normalized BEV descriptor (`build_query_bev_signature`).
      3. Query bounded OSM road polylines + building footprints via `post_overpass_hedged`.
      4. Score up to 24 candidate poses × 2 headings (<= 48 evaluations, < 1s CPU) and return top matches.
    """
    calib, query_sig = await asyncio.to_thread(
        lambda: (
            (c := calibrate_camera_intrinsics(image_bytes, exif=exif)),
            build_query_bev_signature(image_bytes, c),
        )
    )

    if not (-90.0 <= center_lat <= 90.0 and -180.0 <= center_lng <= 180.0):
        return calib, []

    road_r = int(max(150, min(1500, round(search_radius_m))))
    bldg_r = int(max(150, min(850, round(search_radius_m))))
    query_ql = (
        f"[out:json][timeout:12];"
        f"("
        f'way["highway"~"^(primary|secondary|tertiary|unclassified|residential|living_street|service)$"]'
        f"(around:{road_r},{center_lat:.6f},{center_lng:.6f});"
        f'way["building"](around:{bldg_r},{center_lat:.6f},{center_lng:.6f});'
        f");"
        f"out body geom 450;"
    )

    payload, _ep, err = await post_overpass_hedged(
        query_ql,
        user_agent=user_agent,
        mirrors=mirrors,
        timeout_s=11.0,
    )
    elements = (payload.get("elements") or []) if (payload is not None and err is None) else []
    osm_ways = [
        el
        for el in elements
        if el.get("type") == "way"
        and (el.get("tags") or {}).get("highway")
        and len(el.get("geometry") or []) >= 2
    ]
    osm_buildings = [
        el
        for el in elements
        if el.get("type") == "way"
        and (el.get("tags") or {}).get("building")
        and len(el.get("geometry") or []) >= 3
    ]

    if not osm_ways and not candidate_points:
        return calib, []

    def _evaluate_all_poses() -> list[CrossViewOsmMatch]:
        poses = _build_candidate_poses(
            center_lat=center_lat,
            center_lng=center_lng,
            osm_ways=osm_ways,
            candidate_points=candidate_points,
            road_azimuth_deg=road_azimuth_deg,
            max_poses=24,
        )
        scored: list[CrossViewOsmMatch] = []
        for item_id, plat, plng, headings, label in poses:
            best_for_pose: CrossViewOsmMatch | None = None
            for heading in headings[:2]:
                res = score_osm_pose_against_bev(
                    query_sig,
                    plat,
                    plng,
                    heading,
                    osm_ways,
                    osm_buildings,
                    road_curve_ahead=road_curve_ahead,
                )
                match_obj = CrossViewOsmMatch(
                    item_id=item_id,
                    lat=round(plat, 6),
                    lng=round(plng, 6),
                    heading_deg=round(heading % 360.0, 1),
                    bev_score=int(res["bev_score"]),
                    road_alignment=float(res["road_alignment"]),
                    building_alignment=float(res["building_alignment"]),
                    intersection_match=bool(res["intersection_match"]),
                    osm_geometry_score=int(res["osm_geometry_score"]),
                    backend="cpu_bev_osm",
                    label=label,
                    distance_from_center_m=round(haversine_m(center_lat, center_lng, plat, plng), 1),
                )
                if best_for_pose is None or (
                    match_obj.bev_score,
                    match_obj.road_alignment,
                    match_obj.building_alignment,
                ) > (
                    best_for_pose.bev_score,
                    best_for_pose.road_alignment,
                    best_for_pose.building_alignment,
                ):
                    best_for_pose = match_obj
            if best_for_pose is not None:
                scored.append(best_for_pose)

        scored.sort(
            key=lambda m: (m.bev_score, m.road_alignment, m.building_alignment, -m.distance_from_center_m),
            reverse=True,
        )
        return scored[:max_results]

    matches = await asyncio.to_thread(_evaluate_all_poses)
    return calib, matches
