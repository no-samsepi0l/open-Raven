"""Pure-Python PMTiles v3 HTTP Range reader and Mapbox Vector Tile (MVT) protobuf decoder.

Zero external binary dependencies (stdlib + httpx only) — powers both Overture Maps Places
(`places.pmtiles` via HTTP Range requests) and Mapillary v4 Vector Tiles (`z=14`).
"""

from __future__ import annotations

import gzip
import logging
import math
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# PMTiles v3 compression enum (spec Chapter 3.3, byte offsets 97 & 98)
PMTILES_COMP_UNKNOWN = 0
PMTILES_COMP_NONE = 1
PMTILES_COMP_GZIP = 2
PMTILES_COMP_BROTLI = 3
PMTILES_COMP_ZSTD = 4

# In-memory cache for PMTiles headers + root directories (avoids repeating the initial 16 KiB fetch)
_PMTILES_HEADER_CACHE: dict[str, tuple[float, PMTilesHeader, list[PMTilesDirEntry]]] = {}
_PMTILES_CACHE_TTL_S = 1800.0


@dataclass(frozen=True)
class PMTilesHeader:
    """Parsed 127-byte PMTiles v3 binary header."""

    spec_version: int
    root_dir_offset: int
    root_dir_length: int
    json_metadata_offset: int
    json_metadata_length: int
    leaf_dirs_offset: int
    leaf_dirs_length: int
    tile_data_offset: int
    tile_data_length: int
    internal_compression: int
    tile_compression: int
    tile_type: int
    min_zoom: int
    max_zoom: int


@dataclass(frozen=True)
class PMTilesDirEntry:
    """Single PMTiles v3 directory entry (tile blob or leaf directory pointer when run_length == 0)."""

    tile_id: int
    offset: int
    length: int
    run_length: int


def latlng_to_tile_xy(lat: float, lng: float, zoom: int) -> tuple[int, int]:
    """Convert WGS84 `(lat, lng)` to slippy-map tile indices `(x, y)` at integer `zoom`."""
    clamped_lat = max(-85.05112878, min(85.05112878, float(lat)))
    n = 1 << zoom
    x = int(math.floor(((float(lng) + 180.0) / 360.0) * n))
    lat_rad = math.radians(clamped_lat)
    y = int(math.floor((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n))
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def tile_xy_to_latlng(z: int, x_float: float, y_float: float) -> tuple[float, float]:
    """Convert fractional slippy-map tile coordinates `(x_float, y_float)` back to WGS84 `(lat, lng)`."""
    n = float(1 << z)
    lng = (x_float / n) * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y_float / n)))
    return math.degrees(lat_rad), lng


def _rot(n: int, x: int, y: int, rx: int, ry: int) -> tuple[int, int]:
    if ry == 0:
        if rx == 1:
            x = n - 1 - x
            y = n - 1 - y
        return y, x
    return x, y


def zxy_to_tile_id(z: int, x: int, y: int) -> int:
    """Convert `(z, x, y)` to the PMTiles v3 Hilbert-curve `tile_id`."""
    if z == 0:
        return 0
    # Cumulative tile count for all zoom levels strictly below `z`: sum_{i=0}^{z-1} 4^i = (4^z - 1) // 3
    base_id = ((1 << (2 * z)) - 1) // 3
    n = 1 << z
    d = 0
    s = n >> 1
    cx, cy = x, y
    while s > 0:
        rx = 1 if (cx & s) > 0 else 0
        ry = 1 if (cy & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        cx, cy = _rot(s, cx, cy, rx, ry)
        s >>= 1
    return base_id + d


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed protobuf/PMTiles varint (overflow).")
    raise ValueError("Truncated varint.")


def _zigzag_decode(val: int) -> int:
    return (val >> 1) ^ -(val & 1)


def _decompress_payload(raw: bytes, compression: int) -> bytes:
    if compression in (PMTILES_COMP_NONE, PMTILES_COMP_UNKNOWN):
        # Auto-detect gzip magic header even when compression flag is unknown
        if len(raw) >= 2 and raw[0] == 0x1F and raw[1] == 0x8B:
            return gzip.decompress(raw)
        return raw
    if compression == PMTILES_COMP_GZIP:
        return gzip.decompress(raw)
    if compression == PMTILES_COMP_ZSTD:
        try:
            from compression import zstd as _stdlib_zstd  # type: ignore[import-not-found]

            return _stdlib_zstd.decompress(raw)
        except ImportError:
            pass
        except Exception as exc:
            raise ValueError(f"PMTiles zstd payload decompression failed ({exc}).") from exc
        try:
            import zstandard  # type: ignore[import-not-found]

            return zstandard.ZstdDecompressor().decompress(raw)
        except Exception as exc:
            raise ValueError(
                f"PMTiles zstd payload unsupported without compression.zstd or zstandard ({exc})."
            ) from exc
    if compression == PMTILES_COMP_BROTLI:
        try:
            import brotli  # type: ignore[import-not-found]

            return brotli.decompress(raw)
        except Exception as exc:
            raise ValueError(f"PMTiles brotli payload unsupported without brotli ({exc}).") from exc
    return raw


def parse_pmtiles_header(header_bytes: bytes) -> PMTilesHeader:
    """Parse the fixed 127-byte PMTiles v3 binary header."""
    if len(header_bytes) < 127 or header_bytes[:7] != b"PMTiles":
        raise ValueError("Invalid PMTiles v3 header magic or length.")
    spec_version = header_bytes[7]
    if spec_version != 3:
        raise ValueError(f"Unsupported PMTiles spec version: {spec_version}")

    (
        root_dir_offset,
        root_dir_length,
        json_metadata_offset,
        json_metadata_length,
        leaf_dirs_offset,
        leaf_dirs_length,
        tile_data_offset,
        tile_data_length,
    ) = struct.unpack_from("<8Q", header_bytes, 8)

    internal_compression = header_bytes[97]
    tile_compression = header_bytes[98]
    tile_type = header_bytes[99]
    min_zoom = header_bytes[100]
    max_zoom = header_bytes[101]

    return PMTilesHeader(
        spec_version=spec_version,
        root_dir_offset=root_dir_offset,
        root_dir_length=root_dir_length,
        json_metadata_offset=json_metadata_offset,
        json_metadata_length=json_metadata_length,
        leaf_dirs_offset=leaf_dirs_offset,
        leaf_dirs_length=leaf_dirs_length,
        tile_data_offset=tile_data_offset,
        tile_data_length=tile_data_length,
        internal_compression=internal_compression,
        tile_compression=tile_compression,
        tile_type=tile_type,
        min_zoom=min_zoom,
        max_zoom=max_zoom,
    )


def parse_pmtiles_directory(dir_bytes: bytes, compression: int = PMTILES_COMP_GZIP) -> list[PMTilesDirEntry]:
    """Decode a PMTiles v3 columnar varint directory into sorted entries."""
    raw = _decompress_payload(dir_bytes, compression)
    if not raw:
        return []
    pos = 0
    num_entries, pos = _read_varint(raw, pos)
    if num_entries == 0:
        return []

    tile_ids: list[int] = []
    last_id = 0
    for _ in range(num_entries):
        delta, pos = _read_varint(raw, pos)
        last_id += delta
        tile_ids.append(last_id)

    run_lengths: list[int] = []
    for _ in range(num_entries):
        rl, pos = _read_varint(raw, pos)
        run_lengths.append(rl)

    lengths: list[int] = []
    for _ in range(num_entries):
        ln, pos = _read_varint(raw, pos)
        lengths.append(ln)

    offsets: list[int] = []
    for i in range(num_entries):
        val, pos = _read_varint(raw, pos)
        if i > 0 and val == 0:
            offsets.append(offsets[i - 1] + lengths[i - 1])
        else:
            offsets.append(val - 1)

    return [
        PMTilesDirEntry(
            tile_id=tile_ids[i],
            offset=offsets[i],
            length=lengths[i],
            run_length=run_lengths[i],
        )
        for i in range(num_entries)
    ]


def find_pmtiles_entry(entries: list[PMTilesDirEntry], target_tile_id: int) -> PMTilesDirEntry | None:
    """Binary-search a PMTiles v3 directory for `target_tile_id` (handling RLE runs and leaf pointers)."""
    lo, hi = 0, len(entries) - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        entry = entries[mid]
        if target_tile_id < entry.tile_id:
            hi = mid - 1
        elif target_tile_id > entry.tile_id:
            lo = mid + 1
        else:
            return entry

    if hi >= 0:
        cand = entries[hi]
        if cand.run_length == 0:
            # Pointer to a leaf directory covering [cand.tile_id, next_entry.tile_id)
            return cand
        if target_tile_id - cand.tile_id < cand.run_length:
            return cand
    return None


async def fetch_pmtiles_tile(
    url: str,
    z: int,
    x: int,
    y: int,
    *,
    client: httpx.AsyncClient,
) -> bytes | None:
    """Fetch and decompress a single tile `(z, x, y)` from a remote PMTiles v3 archive via HTTP Range."""
    now = time.monotonic()
    cached = _PMTILES_HEADER_CACHE.get(url)
    if cached is not None and now < cached[0]:
        header, root_entries = cached[1], cached[2]
    else:
        resp = await client.get(url, headers={"Range": "bytes=0-16383"})
        if resp.status_code not in (200, 206) or len(resp.content) < 127:
            return None
        header = parse_pmtiles_header(resp.content[:127])
        root_start = header.root_dir_offset
        root_end = root_start + header.root_dir_length
        if root_end <= len(resp.content):
            root_raw = resp.content[root_start:root_end]
        else:
            r2 = await client.get(url, headers={"Range": f"bytes={root_start}-{root_end - 1}"})
            if r2.status_code not in (200, 206):
                return None
            root_raw = r2.content
        root_entries = parse_pmtiles_directory(root_raw, header.internal_compression)
        _PMTILES_HEADER_CACHE[url] = (now + _PMTILES_CACHE_TTL_S, header, root_entries)

    if z < header.min_zoom or z > header.max_zoom:
        return None

    tile_id = zxy_to_tile_id(z, x, y)
    entries = root_entries

    for _depth in range(4):
        entry = find_pmtiles_entry(entries, tile_id)
        if entry is None:
            return None
        if entry.run_length > 0:
            start = header.tile_data_offset + entry.offset
            end = start + entry.length - 1
            t_resp = await client.get(url, headers={"Range": f"bytes={start}-{end}"})
            if t_resp.status_code not in (200, 206) or not t_resp.content:
                return None
            return _decompress_payload(t_resp.content, header.tile_compression)
        # Follow leaf directory pointer
        leaf_start = header.leaf_dirs_offset + entry.offset
        leaf_end = leaf_start + entry.length - 1
        l_resp = await client.get(url, headers={"Range": f"bytes={leaf_start}-{leaf_end}"})
        if l_resp.status_code not in (200, 206) or not l_resp.content:
            return None
        entries = parse_pmtiles_directory(l_resp.content, header.internal_compression)

    return None


# --- Pure-Python Mapbox Vector Tile (MVT 2.1) Protobuf Wire Decoder ---


def _skip_protobuf_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        ln, pos = _read_varint(buf, pos)
        return pos + ln
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _decode_packed_uint32(buf: bytes) -> list[int]:
    vals: list[int] = []
    pos = 0
    n = len(buf)
    while pos < n:
        v, pos = _read_varint(buf, pos)
        vals.append(v)
    return vals


def _decode_mvt_value(buf: bytes) -> Any:
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:  # string_value
            ln, pos = _read_varint(buf, pos)
            return buf[pos : pos + ln].decode("utf-8", errors="replace")
        if field_num == 2 and wire_type == 5:  # float_value
            return struct.unpack_from("<f", buf, pos)[0]
        if field_num == 3 and wire_type == 1:  # double_value
            return struct.unpack_from("<d", buf, pos)[0]
        if field_num == 4 and wire_type == 0:  # int_value
            v, pos = _read_varint(buf, pos)
            return v - (1 << 64) if v >= (1 << 63) else v
        if field_num == 5 and wire_type == 0:  # uint_value
            v, pos = _read_varint(buf, pos)
            return v
        if field_num == 6 and wire_type == 0:  # sint_value
            v, pos = _read_varint(buf, pos)
            return _zigzag_decode(v)
        if field_num == 7 and wire_type == 0:  # bool_value
            v, pos = _read_varint(buf, pos)
            return bool(v)
        pos = _skip_protobuf_field(buf, pos, wire_type)
    return None


def _decode_mvt_geometry_points(
    geom_cmds: list[int],
    *,
    z: int,
    x: int,
    y: int,
    extent: int,
) -> list[tuple[float, float]]:
    """Decode MVT MoveTo/LineTo commands into a list of `(lat, lng)` WGS84 vertices."""
    pts: list[tuple[float, float]] = []
    cx = 0
    cy = 0
    i = 0
    n = len(geom_cmds)
    inv_ext = 1.0 / float(max(1, extent))
    while i < n:
        cmd_int = geom_cmds[i]
        i += 1
        cmd_id = cmd_int & 0x07
        cmd_cnt = cmd_int >> 3
        if cmd_id in (1, 2):  # MoveTo (1) or LineTo (2)
            for _ in range(cmd_cnt):
                if i + 1 >= n:
                    break
                cx += _zigzag_decode(geom_cmds[i])
                cy += _zigzag_decode(geom_cmds[i + 1])
                i += 2
                lat, lng = tile_xy_to_latlng(z, x + cx * inv_ext, y + cy * inv_ext)
                pts.append((round(lat, 6), round(lng, 6)))
        elif cmd_id == 7:  # ClosePath
            continue
        else:
            break
    return pts


def _decode_mvt_layer(buf: bytes, *, z: int, x: int, y: int) -> tuple[str, list[dict[str, Any]]]:
    pos = 0
    n = len(buf)
    layer_name = ""
    extent = 4096
    keys: list[str] = []
    values: list[Any] = []
    raw_features: list[bytes] = []

    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:  # name
            ln, pos = _read_varint(buf, pos)
            layer_name = buf[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
        elif field_num == 2 and wire_type == 2:  # features
            ln, pos = _read_varint(buf, pos)
            raw_features.append(buf[pos : pos + ln])
            pos += ln
        elif field_num == 3 and wire_type == 2:  # keys
            ln, pos = _read_varint(buf, pos)
            keys.append(buf[pos : pos + ln].decode("utf-8", errors="replace"))
            pos += ln
        elif field_num == 4 and wire_type == 2:  # values
            ln, pos = _read_varint(buf, pos)
            values.append(_decode_mvt_value(buf[pos : pos + ln]))
            pos += ln
        elif field_num == 5 and wire_type == 0:  # extent
            extent, pos = _read_varint(buf, pos)
        else:
            pos = _skip_protobuf_field(buf, pos, wire_type)

    features: list[dict[str, Any]] = []
    geom_type_names = {0: "Unknown", 1: "Point", 2: "LineString", 3: "Polygon"}

    for fbuf in raw_features:
        fpos = 0
        fn = len(fbuf)
        fid = 0
        ftags: list[int] = []
        gtype = 0
        gcmds: list[int] = []
        while fpos < fn:
            tag, fpos = _read_varint(fbuf, fpos)
            fnum = tag >> 3
            wtype = tag & 0x07
            if fnum == 1 and wtype == 0:
                fid, fpos = _read_varint(fbuf, fpos)
            elif fnum == 2 and wtype == 2:
                ln, fpos = _read_varint(fbuf, fpos)
                ftags.extend(_decode_packed_uint32(fbuf[fpos : fpos + ln]))
                fpos += ln
            elif fnum == 2 and wtype == 0:
                v, fpos = _read_varint(fbuf, fpos)
                ftags.append(v)
            elif fnum == 3 and wtype == 0:
                gtype, fpos = _read_varint(fbuf, fpos)
            elif fnum == 4 and wtype == 2:
                ln, fpos = _read_varint(fbuf, fpos)
                gcmds.extend(_decode_packed_uint32(fbuf[fpos : fpos + ln]))
                fpos += ln
            elif fnum == 4 and wtype == 0:
                v, fpos = _read_varint(fbuf, fpos)
                gcmds.append(v)
            else:
                fpos = _skip_protobuf_field(fbuf, fpos, wtype)

        props: dict[str, Any] = {}
        for ti in range(0, len(ftags) - 1, 2):
            ki, vi = ftags[ti], ftags[ti + 1]
            if 0 <= ki < len(keys) and 0 <= vi < len(values):
                props[keys[ki]] = values[vi]

        pts = _decode_mvt_geometry_points(gcmds, z=z, x=x, y=y, extent=extent)
        if not pts:
            continue
        # Representative centroid for polygons/lines, exact coordinate for points
        lat_avg = round(sum(p[0] for p in pts) / len(pts), 6)
        lng_avg = round(sum(p[1] for p in pts) / len(pts), 6)
        features.append(
            {
                "id": fid,
                "geometry_type": geom_type_names.get(gtype, "Unknown"),
                "lat": lat_avg,
                "lng": lng_avg,
                "points": pts[:32],
                "properties": props,
            }
        )

    return layer_name, features


def decode_mvt_tile(raw_bytes: bytes, *, z: int, x: int, y: int) -> dict[str, list[dict[str, Any]]]:
    """Decode raw (or gzip/zlib-compressed) Mapbox Vector Tile bytes into `{layer_name: [features]}`."""
    if not raw_bytes:
        return {}
    data = raw_bytes
    if len(data) >= 2 and data[0] == 0x1F and data[1] == 0x8B:
        data = gzip.decompress(data)
    elif len(data) >= 2 and data[0] == 0x78 and data[1] in (0x01, 0x9C, 0xDA):
        data = zlib.decompress(data)

    layers: dict[str, list[dict[str, Any]]] = {}
    pos = 0
    n = len(data)
    while pos < n:
        tag, pos = _read_varint(data, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 3 and wire_type == 2:  # repeated Layer layers = 3
            ln, pos = _read_varint(data, pos)
            lname, feats = _decode_mvt_layer(data[pos : pos + ln], z=z, x=x, y=y)
            if lname:
                layers.setdefault(lname, []).extend(feats)
            pos += ln
        else:
            pos = _skip_protobuf_field(data, pos, wire_type)
    return layers
