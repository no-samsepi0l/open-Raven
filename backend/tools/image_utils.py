"""Image normalization: raw EXIF reading, PIL.ImageOps.exif_transpose(), and <= 2048px copy for Gemini."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageOps

from backend.schemas.investigation import ExifMetadata
from backend.tools.exif_extractor import extract_exif_from_raw_bytes, inspect_raw_image_header

GEMINI_MAX_SIDE_PX = 2048
GEMINI_TOOL_LOOP_MAX_SIDE_PX = 1536
ALLOWED_IMAGE_FORMATS = {"JPEG", "JPG", "PNG", "WEBP", "TIFF", "BMP"}


def resize_jpeg_bytes_max_side(
    jpeg_bytes: bytes,
    *,
    max_side: int = GEMINI_TOOL_LOOP_MAX_SIDE_PX,
    quality: int = 90,
) -> bytes:
    """
    Downsize an already-normalized JPEG copy if its longest side exceeds `max_side` (e.g., 1536 px
    for the multi-turn tool loop, where OCR micro-details were already extracted in two 2048 px passes).
    Performs no re-encoding if the image is already <= `max_side`.
    """
    if not jpeg_bytes:
        return jpeg_bytes
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            if max(img.width, img.height) <= max_side:
                return jpeg_bytes
            resized = img.convert("RGB")
            resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=quality, optimize=True)
            return buf.getvalue()
    except Exception:
        return jpeg_bytes


@dataclass
class PreparedImage:
    """Paired image ready for the UI (full-resolution transposed) and for Gemini (<=2048px)."""

    exif: ExifMetadata
    original_bytes: bytes
    original_ext: str
    original_media_type: str
    gemini_jpeg_bytes: bytes
    width: int
    height: int
    gemini_width: int
    gemini_height: int


def prepare_investigation_image(raw_bytes: bytes, max_gemini_side: int = GEMINI_MAX_SIDE_PX) -> PreparedImage:
    """
    Strict normalization pipeline:
    1. Read EXIF/XMP/GPS metadata from raw bytes.
    2. Apply PIL.ImageOps.exif_transpose() so pixels, UI display, and [0, 1000] bounding boxes align strictly.
    3. Keep the full-resolution transposed version (without residual Orientation tag) for UI zoom.
    4. Generate a JPEG copy resized to <= 2048px on the longest side for Gemini.
    """
    if not raw_bytes:
        raise ValueError("Empty image file.")

    raw_w, raw_h, fmt, orientation_tag = inspect_raw_image_header(raw_bytes)
    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise ValueError(f"Unsupported image format: {fmt}. Accepted formats: JPEG, PNG, WEBP.")

    with Image.open(io.BytesIO(raw_bytes)) as src_img:
        src_img.load()
        transposed = ImageOps.exif_transpose(src_img)
        if transposed is None:
            transposed = src_img.copy()

        transposed_w, transposed_h = transposed.size
        orientation_applied = orientation_tag != 1

        # 1. Extract EXIF from raw bytes
        exif = extract_exif_from_raw_bytes(
            raw_bytes,
            transposed_width=transposed_w,
            transposed_height=transposed_h,
            raw_width=raw_w,
            raw_height=raw_h,
            image_format=fmt,
            orientation_applied=orientation_applied,
        )

        # 2. Save full-resolution transposed original (prevents browser double rotation)
        orig_buf = io.BytesIO()
        if fmt == "PNG":
            transposed.save(orig_buf, format="PNG", optimize=True)
            orig_ext, orig_mime = "png", "image/png"
        elif fmt == "WEBP":
            transposed.save(orig_buf, format="WEBP", quality=94)
            orig_ext, orig_mime = "webp", "image/webp"
        else:
            rgb_full = transposed.convert("RGB")
            rgb_full.save(orig_buf, format="JPEG", quality=95, subsampling=0)
            orig_ext, orig_mime = "jpg", "image/jpeg"
        original_transposed_bytes = orig_buf.getvalue()

        # 3. Dedicated Gemini copy <= 2048px on the longest side (exact same aspect ratio -> aligned [0, 1000] bboxes)
        gemini_img = transposed.convert("RGB")
        if max(gemini_img.width, gemini_img.height) > max_gemini_side:
            gemini_img.thumbnail((max_gemini_side, max_gemini_side), Image.Resampling.LANCZOS)
        gemini_w, gemini_h = gemini_img.size

        gemini_buf = io.BytesIO()
        gemini_img.save(gemini_buf, format="JPEG", quality=92, optimize=True)
        gemini_jpeg_bytes = gemini_buf.getvalue()

    return PreparedImage(
        exif=exif,
        original_bytes=original_transposed_bytes,
        original_ext=orig_ext,
        original_media_type=orig_mime,
        gemini_jpeg_bytes=gemini_jpeg_bytes,
        width=transposed_w,
        height=transposed_h,
        gemini_width=gemini_w,
        gemini_height=gemini_h,
    )


def _project_equirectangular_gnomonic(
    rgb: Image.Image,
    *,
    yaw_offset_deg: float,
    pitch_deg: float = 4.0,
    hfov_deg: float = 92.0,
    out_width: int = 960,
    out_height: int = 680,
) -> Image.Image | None:
    """
    Rectilinear gnomonic projection (virtual pinhole camera) from a 360° equirectangular panorama.
    Fully straightens vertical lines and architectural edges (essential for VPR and RANSAC).
    Returns None if OpenCV/NumPy are not installed (falls back to Pillow).
    """
    try:
        import cv2
        import numpy as np
    except Exception:
        return None

    arr = np.asarray(rgb, dtype=np.uint8)
    src_h, src_w = arr.shape[:2]
    if src_w < 64 or src_h < 32:
        return None

    hfov_rad = math.radians(max(55.0, min(115.0, hfov_deg)))
    fx = (out_width * 0.5) / math.tan(hfov_rad * 0.5)

    u = (np.arange(out_width, dtype=np.float32) - (out_width - 1) * 0.5) / fx
    v = -((np.arange(out_height, dtype=np.float32) - (out_height - 1) * 0.5) / fx)
    uu, vv = np.meshgrid(u, v)

    # Camera ray vectors (x right, y up, z forward)
    x_c = uu
    y_c = vv
    z_c = np.ones_like(uu)
    norm = np.sqrt(x_c * x_c + y_c * y_c + z_c * z_c)
    x_c /= norm
    y_c /= norm
    z_c /= norm

    # Pitch rotation (pitch > 0 tilts slightly upward to avoid the car hood)
    p_rad = math.radians(pitch_deg)
    cp, sp = math.cos(p_rad), math.sin(p_rad)
    y_p = y_c * cp + z_c * sp
    z_p = -y_c * sp + z_c * cp

    # Spherical coordinates (lon in [-pi, pi], lat in [-pi/2, pi/2])
    yaw_rad = math.radians(yaw_offset_deg)
    lon = np.arctan2(x_c, z_p) + yaw_rad
    # Wrap lon into [-pi, pi]
    lon = (lon + math.pi) % (2.0 * math.pi) - math.pi
    lat = np.arcsin(np.clip(y_p, -1.0, 1.0))

    # Standard equirectangular mapping: horizontal center (x = W/2) = yaw 0° (front of panorama)
    map_x = ((lon / (2.0 * math.pi)) + 0.5) * (src_w - 1)
    map_y = (0.5 - (lat / math.pi)) * (src_h - 1)

    remapped = cv2.remap(
        arr,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    return Image.fromarray(remapped, mode="RGB")


def crop_equirectangular_view(
    panorama_bytes: bytes,
    *,
    center_azimuth_deg: float | None = None,
    pano_heading_deg: float | None = None,
    fov_fraction: float = 0.35,
    hfov_deg: float | None = None,
    max_width: int = 1280,
) -> bytes:
    """
    Extract a rectilinear perspective view (gnomonic projection without curved distortion)
    from a 360° equirectangular panorama to maximize VPR, LightGlue, and Gemini accuracy.
    """
    with Image.open(io.BytesIO(panorama_bytes)) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        w, h = rgb.size
        if w < h * 1.7:
            # Standard flat image: return resized if needed
            if max(w, h) > max_width:
                rgb.thumbnail((max_width, max_width), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=90)
            return out.getvalue()

        # Relative horizontal offset (0° = front axis of panorama, +90° = right, -90° = left)
        if center_azimuth_deg is not None and pano_heading_deg is not None:
            yaw_offset_deg = ((center_azimuth_deg - pano_heading_deg + 180.0) % 360.0) - 180.0
        else:
            yaw_offset_deg = 0.0

        out_w = min(max_width, max(512, int(w * max(0.24, min(0.42, fov_fraction)))))
        out_h = max(360, int(round(out_w * 0.72)))
        eff_hfov_deg = (
            max(55.0, min(115.0, float(hfov_deg)))
            if hfov_deg is not None
            else max(68.0, min(105.0, fov_fraction * 270.0))
        )

        rectilinear = _project_equirectangular_gnomonic(
            rgb,
            yaw_offset_deg=yaw_offset_deg,
            pitch_deg=4.0,
            hfov_deg=eff_hfov_deg,
            out_width=out_w,
            out_height=out_h,
        )
        if rectilinear is not None:
            cropped = rectilinear
        else:
            # Pillow fallback when OpenCV is unavailable
            center_x = int((((yaw_offset_deg + 180.0) % 360.0) / 360.0) * w)
            fallback_frac = eff_hfov_deg / 360.0 if hfov_deg is not None else fov_fraction
            crop_w = max(256, int(w * max(0.2, min(0.6, fallback_frac))))
            top_y = int(h * 0.15)
            bottom_y = int(h * 0.85)
            left_x = center_x - crop_w // 2
            if 0 <= left_x and left_x + crop_w <= w:
                cropped = rgb.crop((left_x, top_y, left_x + crop_w, bottom_y))
            else:
                left_wrapped = left_x % w
                canvas = Image.new("RGB", (crop_w, bottom_y - top_y))
                first_part_w = min(crop_w, w - left_wrapped)
                part1 = rgb.crop((left_wrapped, top_y, left_wrapped + first_part_w, bottom_y))
                canvas.paste(part1, (0, 0))
                if first_part_w < crop_w:
                    rem = crop_w - first_part_w
                    part2 = rgb.crop((0, top_y, rem, bottom_y))
                    canvas.paste(part2, (first_part_w, 0))
                cropped = canvas

        if max(cropped.width, cropped.height) > max_width:
            cropped.thumbnail((max_width, max_width), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        cropped.save(out, format="JPEG", quality=90)
        return out.getvalue()


def extract_multi_angle_views(
    panorama_bytes: bytes,
    *,
    pano_heading_deg: float | None = None,
    preferred_azimuth_deg: float | None = None,
    include_diagonals: bool = False,
) -> list[tuple[str, bytes]]:
    """
    For a 360° equirectangular panorama, extract rectilinear perspective (gnomonic) views:
      - Default (`include_diagonals=False`): 4 cardinal views covering forward/backward road axis (0°, 180°)
        and left/right side facades (-90°, +90°), placing `preferred_azimuth_deg` first when known without
        dropping any of the 4 cardinal directions.
      - Overlapping ring (`include_diagonals=True`): 6 overlapping views (0°, +60°, +120°, 180°, -120°, -60°)
        with `hfov=82°` (22° overlap) so corner facades at 45°/135°/225°/315° are never split.
    For a standard flat photo, simply return the single view.
    """
    with Image.open(io.BytesIO(panorama_bytes)) as img:
        w, h = img.size
        is_equirect = w >= h * 1.7

    if not is_equirect:
        return [("direct", panorama_bytes)]

    base_heading = pano_heading_deg if pano_heading_deg is not None else 0.0
    if include_diagonals:
        ring: list[tuple[str, float]] = [
            ("road_ahead", base_heading % 360.0),
            ("front_right_60", (base_heading + 60.0) % 360.0),
            ("rear_right_120", (base_heading + 120.0) % 360.0),
            ("road_behind", (base_heading + 180.0) % 360.0),
            ("rear_left_240", (base_heading - 120.0) % 360.0),
            ("front_left_300", (base_heading - 60.0) % 360.0),
        ]
        if preferred_azimuth_deg is not None:
            pref_norm = preferred_azimuth_deg % 360.0
            ring.sort(key=lambda item: abs(((item[1] - pref_norm + 180.0) % 360.0) - 180.0))
        angles = ring
        target_hfov: float | None = 82.0
    else:
        cardinals: list[tuple[str, float]] = [
            ("road_ahead", base_heading % 360.0),
            ("facade_right", (base_heading + 90.0) % 360.0),
            ("road_behind", (base_heading + 180.0) % 360.0),
            ("facade_left", (base_heading - 90.0) % 360.0),
        ]
        if preferred_azimuth_deg is not None:
            pref_norm = preferred_azimuth_deg % 360.0
            angles = [("target_azimuth", pref_norm)]
            for tag, ang in cardinals:
                diff = abs(((ang - pref_norm + 180.0) % 360.0) - 180.0)
                if diff >= 25.0:
                    angles.append((tag, ang))
        else:
            angles = cardinals
        target_hfov = None

    views: list[tuple[str, bytes]] = []
    for tag, angle in angles:
        crop = crop_equirectangular_view(
            panorama_bytes,
            center_azimuth_deg=angle,
            pano_heading_deg=base_heading,
            fov_fraction=0.34,
            hfov_deg=target_hfov,
            max_width=960,
        )
        views.append((tag, crop))
    return views


def build_contact_sheet(
    tiles: list[tuple[str, bytes]],
    *,
    tile_width: int = 480,
    tile_height: int = 340,
    max_cols: int = 3,
    max_tiles: int = 6,
) -> bytes:
    """
    Assemble up to `max_tiles` numbered views (#1..#N) into a single contact sheet (JPEG mosaic)
    using aspect-preserving `ImageOps.contain` padded onto a dark background and a dedicated header
    band above each tile so no image pixels are cropped or occluded.
    """
    if not tiles:
        raise ValueError("No tiles provided for the contact sheet.")

    count = min(max(1, int(max_tiles)), len(tiles))
    cols = min(max_cols, count) if count > 2 else count
    rows = math.ceil(count / cols)
    pad = 8
    header_h = 26
    cell_h = tile_height + header_h

    sheet_w = cols * tile_width + (cols + 1) * pad
    sheet_h = rows * cell_h + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(12, 14, 18))
    draw = ImageDraw.Draw(sheet)

    for idx, (label, img_bytes) in enumerate(tiles[:count]):
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (tile_width + pad)
        y0 = pad + row * (cell_h + pad)
        img_y0 = y0 + header_h

        # Dedicated header band above the tile so top pixels of the image are never occluded
        draw.rectangle([x0, y0, x0 + tile_width - 1, img_y0 - 1], fill=(9, 9, 11))
        badge_text = f" #{idx + 1} {label[:28]} "
        draw.text((x0 + 6, y0 + 7), badge_text, fill=(34, 211, 238))

        # Aspect-preserving contain padded onto dark background (never center-crops image edges)
        draw.rectangle([x0, img_y0, x0 + tile_width - 1, img_y0 + tile_height - 1], fill=(8, 9, 12))
        with Image.open(io.BytesIO(img_bytes)) as raw_tile:
            contained = ImageOps.contain(
                ImageOps.exif_transpose(raw_tile).convert("RGB"),
                (tile_width, tile_height),
                method=Image.Resampling.LANCZOS,
            )
            ox = x0 + (tile_width - contained.width) // 2
            oy = img_y0 + (tile_height - contained.height) // 2
            sheet.paste(contained, (ox, oy))

        # High-visibility cell border and header separator
        draw.line([(x0, img_y0), (x0 + tile_width - 1, img_y0)], fill=(6, 182, 212), width=1)
        draw.rectangle([x0, y0, x0 + tile_width - 1, y0 + cell_h - 1], outline=(6, 182, 212), width=2)

    out = io.BytesIO()
    sheet.save(out, format="JPEG", quality=88, optimize=True)
    return out.getvalue()


def build_high_res_bbox_crops_strip(
    full_res_bytes: bytes,
    boxes: list[tuple[str, int, int, int, int]] | list[tuple[str, int, int, int, int, bool]],
    *,
    margin_ratio: float = 0.14,
    tile_size: int = 440,
) -> bytes | None:
    """
    Crop up to 9 `[ymin, xmin, ymax, xmax]` bounding boxes on `[0, 1000]` from the full-resolution
    ORIGINAL image (already EXIF-transposed) with a context margin (+14%), automatically mirror
    boxes flagged `flip_h=True` (shop window reflections), and assemble a high-definition strip
    for Zoom OCR re-reading (GeoAgent / DeepEyes method).
    """
    if not boxes:
        return None

    with Image.open(io.BytesIO(full_res_bytes)) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
        w, h = rgb.size
        tiles: list[tuple[str, bytes]] = []

        for item in boxes[:9]:
            if len(item) == 6:
                label, ymin, xmin, ymax, xmax, flip_h = item  # type: ignore[misc]
            else:
                label, ymin, xmin, ymax, xmax = item  # type: ignore[misc]
                flip_h = False
            bw = max(10, xmax - xmin)
            bh = max(10, ymax - ymin)
            pad_x = int(bw * margin_ratio)
            pad_y = int(bh * margin_ratio)

            px0 = int(max(0, xmin - pad_x) / 1000.0 * w)
            py0 = int(max(0, ymin - pad_y) / 1000.0 * h)
            px1 = int(min(1000, xmax + pad_x) / 1000.0 * w)
            py1 = int(min(1000, ymax + pad_y) / 1000.0 * h)
            if px1 - px0 < 12 or py1 - py0 < 12:
                continue

            crop = rgb.crop((px0, py0, px1, py1))
            if flip_h:
                crop = ImageOps.mirror(crop)
            # Cleanly upscale small text to maximize OCR legibility in Gemini
            scale = min(3.5, tile_size / max(1, max(crop.width, crop.height)))
            target_w = max(96, int(crop.width * scale))
            target_h = max(64, int(crop.height * scale))
            upscaled = crop.resize((target_w, target_h), Image.Resampling.LANCZOS)

            canvas = Image.new("RGB", (tile_size, tile_size), color=(8, 9, 12))
            ox = (tile_size - target_w) // 2
            oy = (tile_size - target_h) // 2
            canvas.paste(upscaled, (ox, oy))

            buf = io.BytesIO()
            canvas.save(buf, format="JPEG", quality=92)
            tile_lbl = f"MIR:{label[:14]}" if flip_h else label[:18]
            tiles.append((tile_lbl, buf.getvalue()))

    if not tiles:
        return None

    return build_contact_sheet(tiles, tile_width=tile_size, tile_height=tile_size, max_cols=3, max_tiles=9)


def crop_bbox_for_zoom(
    full_res_bytes: bytes,
    bbox_0_1000: tuple[int, int, int, int],
    *,
    flip_horizontal: bool = False,
    enhance_contrast: bool = False,
    margin_ratio: float = 0.16,
    max_size: int = 960,
) -> bytes | None:
    """
    Crop a [ymin, xmin, ymax, xmax] (0..1000) region from the native full-resolution image
    for the active `zoom_inspect_image` tool (DeepEyes / GeoVista pattern), with optional
    horizontal mirroring (window reflections) and contrast/sharpness boost for plates/signs.
    """
    if not full_res_bytes:
        return None
    ymin, xmin, ymax, xmax = bbox_0_1000
    ymin = max(0, min(990, int(ymin)))
    xmin = max(0, min(990, int(xmin)))
    ymax = max(ymin + 10, min(1000, int(ymax)))
    xmax = max(xmin + 10, min(1000, int(xmax)))

    with Image.open(io.BytesIO(full_res_bytes)) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
        w, h = rgb.size
        bw = max(12, xmax - xmin)
        bh = max(12, ymax - ymin)
        pad_x = int(bw * margin_ratio)
        pad_y = int(bh * margin_ratio)
        px0 = int(max(0, xmin - pad_x) / 1000.0 * w)
        py0 = int(max(0, ymin - pad_y) / 1000.0 * h)
        px1 = int(min(1000, xmax + pad_x) / 1000.0 * w)
        py1 = int(min(1000, ymax + pad_y) / 1000.0 * h)
        if px1 - px0 < 10 or py1 - py0 < 10:
            return None

        crop = rgb.crop((px0, py0, px1, py1))
        if flip_horizontal:
            crop = ImageOps.mirror(crop)
        # Gentle upscale (up to 3x) if the native crop is small to densify visual tokens
        longest = max(crop.width, crop.height)
        if longest < max_size:
            scale = min(3.0, max_size / max(1, longest))
            if scale > 1.15:
                crop = crop.resize(
                    (max(64, int(crop.width * scale)), max(64, int(crop.height * scale))),
                    Image.Resampling.LANCZOS,
                )
        elif longest > max_size:
            crop.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        if enhance_contrast:
            from PIL import ImageEnhance, ImageFilter

            crop = ImageOps.autocontrast(crop, cutoff=1)
            crop = ImageEnhance.Contrast(crop).enhance(1.22)
            crop = crop.filter(ImageFilter.SHARPEN)

        out = io.BytesIO()
        crop.save(out, format="JPEG", quality=93, optimize=True)
        return out.getvalue()


def build_exhaustiveness_inspection_sheet(
    full_res_bytes: bytes,
    priority_boxes: list[tuple[str, int, int, int, int]] | None = None,
    *,
    tile_width: int = 520,
    tile_height: int = 390,
) -> bytes | None:
    """
    Generate a 6-zone HD contact sheet from the full-resolution image to enforce exhaustive
    inspection of the four quadrants, the zoomed central street background / horizon, and
    subtle signs or reflections missed during a global scan:
      #1 TOP-LEFT      [0..540, 0..540]
      #2 TOP-RIGHT     [0..540, 460..1000]
      #3 BOTTOM-LEFT   [460..1000, 0..540]   (shopfronts, mirror reflections, sidewalk, vegetation)
      #4 BOTTOM-RIGHT  [460..1000, 460..1000] (roadway, markings, drain grates, curbs)
      #5 CENTER-FAR    [240..760, 270..730]  (distant intersection, mirrors, scooters, small signs)
      #6 TOP-AXIS / PRIORITY CROP (overhead hanging signs or zoomed priority crop)
    """
    if not full_res_bytes:
        return None

    with Image.open(io.BytesIO(full_res_bytes)) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
        w, h = rgb.size
        if w < 120 or h < 120:
            return None

        sectors: list[tuple[str, int, int, int, int]] = [
            ("Q1 Top-Left", 0, 0, 540, 540),
            ("Q2 Top-Right", 0, 460, 540, 1000),
            ("Q3 Bot-Left/Refl", 460, 0, 1000, 540),
            ("Q4 Bot-Right/Road", 460, 460, 1000, 1000),
            ("Z5 Far-Junction", 240, 270, 760, 730),
        ]
        if priority_boxes:
            lbl, ymin, xmin, ymax, xmax = priority_boxes[0]
            pad_x = max(25, int((xmax - xmin) * 0.25))
            pad_y = max(25, int((ymax - ymin) * 0.25))
            sectors.append(
                (
                    f"Z6 {lbl[:13]}",
                    max(0, ymin - pad_y),
                    max(0, xmin - pad_x),
                    min(1000, ymax + pad_y),
                    min(1000, xmax + pad_x),
                )
            )
        else:
            sectors.append(("Z6 Top-Center", 0, 240, 520, 760))

        tiles: list[tuple[str, bytes]] = []
        for label, ymin, xmin, ymax, xmax in sectors:
            px0 = int(xmin / 1000.0 * w)
            py0 = int(ymin / 1000.0 * h)
            px1 = max(px0 + 16, int(xmax / 1000.0 * w))
            py1 = max(py0 + 16, int(ymax / 1000.0 * h))
            crop = rgb.crop((px0, py0, min(w, px1), min(h, py1)))
            fitted = ImageOps.contain(crop, (tile_width, tile_height), method=Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (tile_width, tile_height), color=(10, 11, 14))
            canvas.paste(fitted, ((tile_width - fitted.width) // 2, (tile_height - fitted.height) // 2))
            buf = io.BytesIO()
            canvas.save(buf, format="JPEG", quality=91)
            tiles.append((label, buf.getvalue()))

    return build_contact_sheet(tiles, tile_width=tile_width, tile_height=tile_height, max_cols=3)


def build_hd_quadrant_crops(
    full_res_bytes: bytes,
    *,
    max_side: int = 1024,
) -> list[tuple[str, bytes]]:
    """
    Split the native full-resolution image into 4 overlapping HD quadrant JPEGs sent as
    SEPARATE image parts (never squished into a single low-res mosaic) so forensic scans
    can read micro-details (windshield stickers, curb stone texture, small signs, reflections,
    distant wooden poles/roofs) across all 4 corners:
      - Q1 Top-Left     [0..560, 0..560]
      - Q2 Top-Right    [0..560, 440..1000]
      - Q3 Bottom-Left  [440..1000, 0..560]
      - Q4 Bottom-Right [440..1000, 440..1000]
    """
    if not full_res_bytes:
        return []

    sectors: list[tuple[str, int, int, int, int]] = [
        ("Q1 Top-Left [0..560, 0..560]", 0, 0, 560, 560),
        ("Q2 Top-Right [0..560, 440..1000]", 0, 440, 560, 1000),
        ("Q3 Bottom-Left [440..1000, 0..560]", 440, 0, 1000, 560),
        ("Q4 Bottom-Right [440..1000, 440..1000]", 440, 440, 1000, 1000),
    ]

    with Image.open(io.BytesIO(full_res_bytes)) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
        w, h = rgb.size
        if w < 120 or h < 120:
            return []

        quadrants: list[tuple[str, bytes]] = []
        for label, ymin, xmin, ymax, xmax in sectors:
            px0 = int(xmin / 1000.0 * w)
            py0 = int(ymin / 1000.0 * h)
            px1 = min(w, max(px0 + 32, int(xmax / 1000.0 * w)))
            py1 = min(h, max(py0 + 32, int(ymax / 1000.0 * h)))
            crop = rgb.crop((px0, py0, px1, py1))
            longest = max(crop.width, crop.height)
            if longest < 768:
                scale = min(2.0, 768.0 / max(1, longest))
                if scale > 1.1:
                    crop = crop.resize(
                        (max(64, int(crop.width * scale)), max(64, int(crop.height * scale))),
                        Image.Resampling.LANCZOS,
                    )
            elif longest > max_side:
                crop.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=92, optimize=True)
            quadrants.append((label, buf.getvalue()))
        return quadrants
