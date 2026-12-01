"""Normalisation d'image : lecture EXIF brute, PIL.ImageOps.exif_transpose(), et copie <= 2048px pour Gemini."""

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
    Allège une copie JPEG déjà normalisée si son grand côté dépasse `max_side` (ex. 1536 px
    pour la boucle multi-tours d'outils, où les micro-détails OCR ont déjà été extraits en 2 passes 2048 px).
    Ne fait aucun ré-encodage si l'image est déjà <= `max_side`.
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
    """Couple image prête pour l'UI (pleine résolution transposée) et pour Gemini (<=2048px)."""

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
    Pipeline strict de normalisation :
    1. Lit les métadonnées EXIF/XMP/GPS sur les octets bruts.
    2. Applique PIL.ImageOps.exif_transpose() afin d'aligner strictement pixels, UI et bounding boxes [0, 1000].
    3. Conserve la version transposée pleine résolution (sans tag Orientation résiduel) pour le zoom UI.
    4. Génère une copie JPEG redimensionnée à <= 2048px sur le grand côté pour Gemini.
    """
    if not raw_bytes:
        raise ValueError("Fichier image vide.")

    raw_w, raw_h, fmt, orientation_tag = inspect_raw_image_header(raw_bytes)
    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise ValueError(f"Format d'image non supporté : {fmt}. Formats acceptés : JPEG, PNG, WEBP.")

    with Image.open(io.BytesIO(raw_bytes)) as src_img:
        src_img.load()
        transposed = ImageOps.exif_transpose(src_img)
        if transposed is None:
            transposed = src_img.copy()

        transposed_w, transposed_h = transposed.size
        orientation_applied = orientation_tag != 1

        # 1. Extraction EXIF sur octets bruts
        exif = extract_exif_from_raw_bytes(
            raw_bytes,
            transposed_width=transposed_w,
            transposed_height=transposed_h,
            raw_width=raw_w,
            raw_height=raw_h,
            image_format=fmt,
            orientation_applied=orientation_applied,
        )

        # 2. Sauvegarde de l'originale transposée pleine résolution (sans double rotation navigateur)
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

        # 3. Copie dédiée Gemini <= 2048px sur le grand côté (même ratio exact -> BBoxes [0, 1000] alignées)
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


def crop_equirectangular_view(
    panorama_bytes: bytes,
    *,
    center_azimuth_deg: float | None = None,
    pano_heading_deg: float | None = None,
    fov_fraction: float = 0.35,
    max_width: int = 1280,
) -> bytes:
    """
    Découpe une fenêtre horizontale utile depuis un panorama 360° équirectangulaire
    afin d'améliorer la comparaison géométrique dans Gemini.
    """
    with Image.open(io.BytesIO(panorama_bytes)) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        w, h = rgb.size
        if w < h * 1.7:
            # Image plate standard : renvoie redimensionnée si besoin
            if max(w, h) > max_width:
                rgb.thumbnail((max_width, max_width), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=90)
            return out.getvalue()

        # Calcul du décalage horizontal en fonction de l'azimut souhaité vs heading du panorama
        if center_azimuth_deg is not None and pano_heading_deg is not None:
            rel_deg = (center_azimuth_deg - pano_heading_deg) % 360.0
            center_x = int((rel_deg / 360.0) * w)
        else:
            center_x = w // 2

        crop_w = max(256, int(w * max(0.2, min(0.6, fov_fraction))))
        # Écarte le ciel extrême et le capot véhicule (bande verticale centrale 15%..85%)
        top_y = int(h * 0.15)
        bottom_y = int(h * 0.85)
        left_x = center_x - crop_w // 2

        if 0 <= left_x and left_x + crop_w <= w:
            cropped = rgb.crop((left_x, top_y, left_x + crop_w, bottom_y))
        else:
            # Gestion circulaire (wrap-around 360°)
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
) -> list[tuple[str, bytes]]:
    """
    Pour un panorama 360° équirectangulaire, découpe les façades latérales gauche (-90°) et droite (+90°)
    par rapport à l'axe de la rue (plus la direction préférée si connue) afin de voir les façades perpendiculaires.
    Pour une photo plate classique, retourne simplement la vue unique.
    """
    with Image.open(io.BytesIO(panorama_bytes)) as img:
        w, h = img.size
        is_equirect = w >= h * 1.7

    if not is_equirect:
        return [("vue_directe", panorama_bytes)]

    base_heading = pano_heading_deg if pano_heading_deg is not None else 0.0
    if preferred_azimuth_deg is not None:
        angles = [
            ("azimut_cible", preferred_azimuth_deg),
            ("facade_gauche", (base_heading - 85.0) % 360.0),
            ("facade_droite", (base_heading + 85.0) % 360.0),
        ]
    else:
        angles = [
            ("facade_gauche", (base_heading - 85.0) % 360.0),
            ("facade_droite", (base_heading + 85.0) % 360.0),
        ]

    views: list[tuple[str, bytes]] = []
    for tag, angle in angles:
        crop = crop_equirectangular_view(
            panorama_bytes,
            center_azimuth_deg=angle,
            pano_heading_deg=base_heading,
            fov_fraction=0.34,
            max_width=1024,
        )
        views.append((tag, crop))
    return views


def build_contact_sheet(
    tiles: list[tuple[str, bytes]],
    *,
    tile_width: int = 480,
    tile_height: int = 340,
    max_cols: int = 3,
) -> bytes:
    """
    Assemble 2 à 6 vues street-level numérotées (#1..#N) en une planche-contact unique (mosaïque JPEG)
    pour réaliser un triage visuel multi-angles en 1 seul appel Gemini (économie de quota 5x).
    """
    if not tiles:
        raise ValueError("Aucune tuile fournie pour la planche-contact.")

    count = min(6, len(tiles))
    cols = min(max_cols, count) if count > 2 else count
    rows = math.ceil(count / cols)
    pad = 8

    sheet_w = cols * tile_width + (cols + 1) * pad
    sheet_h = rows * tile_height + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(12, 14, 18))
    draw = ImageDraw.Draw(sheet)

    for idx, (label, img_bytes) in enumerate(tiles[:count]):
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (tile_width + pad)
        y0 = pad + row * (tile_height + pad)

        with Image.open(io.BytesIO(img_bytes)) as raw_tile:
            tile_img = ImageOps.fit(
                ImageOps.exif_transpose(raw_tile).convert("RGB"),
                (tile_width, tile_height),
                method=Image.Resampling.LANCZOS,
            )
            sheet.paste(tile_img, (x0, y0))

        # Bordure et badge haute visibilité (#1, #2, ...)
        draw.rectangle([x0, y0, x0 + tile_width - 1, y0 + tile_height - 1], outline=(6, 182, 212), width=2)
        badge_text = f" #{idx + 1} {label[:18]} "
        badge_w = min(tile_width - 12, max(84, len(badge_text) * 8 + 12))
        draw.rectangle([x0 + 6, y0 + 6, x0 + 6 + badge_w, y0 + 30], fill=(9, 9, 11), outline=(6, 182, 212), width=1)
        draw.text((x0 + 12, y0 + 12), badge_text, fill=(34, 211, 238))

    out = io.BytesIO()
    sheet.save(out, format="JPEG", quality=88, optimize=True)
    return out.getvalue()


def build_high_res_bbox_crops_strip(
    full_res_bytes: bytes,
    boxes: list[tuple[str, int, int, int, int]],
    *,
    margin_ratio: float = 0.14,
    tile_size: int = 440,
) -> bytes | None:
    """
    Découpe dans l'image ORIGINALE pleine résolution (déjà transposée EXIF) jusqu'à 6 bounding boxes
    [ymin, xmin, ymax, xmax] sur [0, 1000] avec une marge de contexte (+14%), puis les assemble en une
    planche haute définition pour relecture Zoom OCR (méthode GeoAgent / Locus).
    """
    if not boxes:
        return None

    with Image.open(io.BytesIO(full_res_bytes)) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
        w, h = rgb.size
        tiles: list[tuple[str, bytes]] = []

        for label, ymin, xmin, ymax, xmax in boxes[:9]:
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
            # Agrandit proprement les petits textes pour maximiser la lisibilité OCR dans Gemini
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
            tiles.append((label[:18], buf.getvalue()))

    if not tiles:
        return None

    return build_contact_sheet(tiles, tile_width=tile_size, tile_height=tile_size, max_cols=3)


def build_exhaustiveness_inspection_sheet(
    full_res_bytes: bytes,
    priority_boxes: list[tuple[str, int, int, int, int]] | None = None,
    *,
    tile_width: int = 520,
    tile_height: int = 390,
) -> bytes | None:
    """
    Génère une planche-contact HD 6 zones à partir de l'image pleine résolution afin de forcer
    l'inspection exhaustive des quatre quadrants, du fond de rue / horizon central zoomé et des
    enseignes ou reflets subtils ignorés lors du survol global :
      #1 HAUT-GAUCHE   [0..540, 0..540]
      #2 HAUT-DROITE   [0..540, 460..1000]
      #3 BAS-GAUCHE    [460..1000, 0..540]   (vitrines, reflets miroirs, trottoir, végétation)
      #4 BAS-DROITE    [460..1000, 460..1000] (chaussée, marquages, grilles d'égout, bordures)
      #5 FOND CENTRAL  [240..760, 270..730]  (carrefour au loin, miroirs, scooters, petits panneaux)
      #6 AXE HAUT / CROP PRIORITAIRE (enseignes suspendues axiales ou découpe prioritaire zoomée)
    """
    if not full_res_bytes:
        return None

    with Image.open(io.BytesIO(full_res_bytes)) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
        w, h = rgb.size
        if w < 120 or h < 120:
            return None

        sectors: list[tuple[str, int, int, int, int]] = [
            ("Q1 Haut-Gauche", 0, 0, 540, 540),
            ("Q2 Haut-Droite", 0, 460, 540, 1000),
            ("Q3 Bas-Gauche/Reflet", 460, 0, 1000, 540),
            ("Q4 Bas-Droite/Sol", 460, 460, 1000, 1000),
            ("Z5 Fond-Carrefour", 240, 270, 760, 730),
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
            sectors.append(("Z6 Haut-Centre", 0, 240, 520, 760))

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
