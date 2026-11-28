"""Extraction EXIF / GPS / XMP sur les octets bruts AVANT toute transformation d'image."""

from __future__ import annotations

import io
from typing import Any

import exifread
from PIL import Image

from backend.schemas.investigation import ExifMetadata


def _ratio_to_float(ratio: Any) -> float | None:
    try:
        if hasattr(ratio, "num") and hasattr(ratio, "den"):
            return float(ratio.num) / float(ratio.den) if ratio.den else None
        return float(ratio)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms_to_decimal(values: list[Any], ref: str | None) -> float | None:
    if not values or len(values) < 3:
        return None
    deg = _ratio_to_float(values[0])
    minutes = _ratio_to_float(values[1])
    seconds = _ratio_to_float(values[2])
    if deg is None or minutes is None or seconds is None:
        return None
    decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
    if ref and ref.strip().upper() in ("S", "W"):
        decimal = -abs(decimal)
    return round(decimal, 7)


def _extract_raw_xmp_summary(raw_bytes: bytes) -> dict[str, str]:
    """Détecte les champs XMP textuels courants (CreateDate, CreatorTool, GPS) sans dépendance lourde."""
    xmp_start = raw_bytes.find(b"<x:xmpmeta")
    if xmp_start == -1:
        return {}
    xmp_end = raw_bytes.find(b"</x:xmpmeta>", xmp_start)
    if xmp_end == -1:
        return {}
    chunk = raw_bytes[xmp_start : min(xmp_end + 12, xmp_start + 32768)].decode("utf-8", errors="ignore")
    tags: dict[str, str] = {}
    for key in ("xmp:CreatorTool", "xmp:CreateDate", "photoshop:City", "photoshop:Country"):
        marker = f"{key}="
        idx = chunk.find(marker)
        if idx != -1:
            quote = chunk[idx + len(marker) : idx + len(marker) + 1]
            if quote in ('"', "'"):
                end_q = chunk.find(quote, idx + len(marker) + 1)
                if end_q != -1:
                    tags[f"XMP:{key}"] = chunk[idx + len(marker) + 1 : end_q][:160]
    return tags


def extract_exif_from_raw_bytes(
    raw_bytes: bytes,
    *,
    transposed_width: int,
    transposed_height: int,
    raw_width: int,
    raw_height: int,
    image_format: str,
    orientation_applied: bool,
) -> ExifMetadata:
    """Lit les métadonnées EXIF/XMP/GPS sur les octets bruts avant exif_transpose()."""
    tags = exifread.process_file(io.BytesIO(raw_bytes), details=False, strict=False)
    xmp_tags = _extract_raw_xmp_summary(raw_bytes)

    raw_tags: dict[str, str] = {}
    for key, value in tags.items():
        if key in ("JPEGThumbnail", "TIFFThumbnail", "EXIF MakerNote"):
            continue
        raw_tags[str(key)] = str(value).strip()[:200]
    raw_tags.update(xmp_tags)

    gps_lat: float | None = None
    gps_lng: float | None = None
    if "GPS GPSLatitude" in tags and "GPS GPSLongitude" in tags:
        lat_ref = str(tags.get("GPS GPSLatitudeRef", "N"))
        lng_ref = str(tags.get("GPS GPSLongitudeRef", "E"))
        gps_lat = _dms_to_decimal(getattr(tags["GPS GPSLatitude"], "values", []), lat_ref)
        gps_lng = _dms_to_decimal(getattr(tags["GPS GPSLongitude"], "values", []), lng_ref)

    gps_altitude: float | None = None
    if "GPS GPSAltitude" in tags:
        alt_vals = getattr(tags["GPS GPSAltitude"], "values", [])
        if alt_vals:
            alt_val = _ratio_to_float(alt_vals[0])
            if alt_val is not None:
                alt_ref = str(tags.get("GPS GPSAltitudeRef", "0")).strip()
                gps_altitude = round(-abs(alt_val) if alt_ref == "1" else alt_val, 2)

    gps_direction: float | None = None
    if "GPS GPSImgDirection" in tags:
        dir_vals = getattr(tags["GPS GPSImgDirection"], "values", [])
        if dir_vals:
            dir_val = _ratio_to_float(dir_vals[0])
            if dir_val is not None:
                gps_direction = round(dir_val % 360.0, 1)

    focal_length: float | None = None
    if "EXIF FocalLength" in tags:
        fl_vals = getattr(tags["EXIF FocalLength"], "values", [])
        if fl_vals:
            fl_val = _ratio_to_float(fl_vals[0])
            if fl_val is not None:
                focal_length = round(fl_val, 2)

    camera_make = str(tags["Image Make"]).strip() if "Image Make" in tags else None
    camera_model = str(tags["Image Model"]).strip() if "Image Model" in tags else None
    dt_original = (
        str(tags["EXIF DateTimeOriginal"]).strip()
        if "EXIF DateTimeOriginal" in tags
        else (str(tags["Image DateTime"]).strip() if "Image DateTime" in tags else None)
    )

    aspect = round(transposed_width / max(1, transposed_height), 4)
    return ExifMetadata(
        has_exif=bool(raw_tags),
        width=transposed_width,
        height=transposed_height,
        raw_width=raw_width,
        raw_height=raw_height,
        orientation_applied=orientation_applied,
        aspect_ratio=aspect,
        format=image_format,
        camera_make=camera_make or None,
        camera_model=camera_model or None,
        datetime_original=dt_original or None,
        gps_lat=gps_lat,
        gps_lng=gps_lng,
        gps_altitude_m=gps_altitude,
        gps_img_direction_deg=gps_direction,
        focal_length_mm=focal_length,
        raw_tags=raw_tags,
    )


def inspect_raw_image_header(raw_bytes: bytes) -> tuple[int, int, str, int]:
    """Retourne (width, height, format, orientation_tag) sans décoder inutilement."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        raw_w, raw_h = img.size
        fmt = (img.format or "JPEG").upper()
        exif_obj = img.getexif()
        orientation = int(exif_obj.get(274, 1)) if exif_obj else 1
    return raw_w, raw_h, fmt, orientation
