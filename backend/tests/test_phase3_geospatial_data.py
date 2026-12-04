"""Phase 3 tests: QLever OSM Planet, Overture Places PMTiles/MVT, iNaturalist/GBIF flora, Copernicus 61-ray DEM, Open-Meteo batch, and GeoMeta RAG."""

from __future__ import annotations

import gzip
import json
import struct

import httpx
import pytest

from backend.agents.geo_hypothesizer import _select_declarations_for_stage
from backend.core.config import Settings
from backend.schemas.investigation import VisualClue
from backend.tools.dem_horizon import (
    ElevationRasterPatch,
    build_copernicus_glo30_url,
    classify_horizon_angles,
    compute_skyline_profile_correlation,
    compute_skyline_signature,
)
from backend.tools.flora_biogeography import (
    lookup_flora_biogeography,
    point_in_geojson_geometry,
    summarize_geojson_range_zones,
)
from backend.tools.geometa_rag import (
    build_forensic_geometa_brief,
    get_geometa_kb_size,
    search_geometa_kb,
)
from backend.tools.mvt_pmtiles import (
    PMTILES_COMP_GZIP,
    decode_mvt_tile,
    latlng_to_tile_xy,
    parse_pmtiles_directory,
    parse_pmtiles_header,
    zxy_to_tile_id,
)
from backend.tools.overture_places import search_overture_places
from backend.tools.qlever_osm import (
    build_qlever_spatial_join_sparql,
    parse_wkt_centroid,
    search_qlever_osm_spatial,
)
from backend.tools.spatial_intersection import (
    build_flora_footprint_element,
    score_points_against_physical_constraints,
)
from backend.tools.tool_registry import build_default_tool_bundle
from backend.tools.weather_archive import (
    evaluate_shadow_ratio_band,
    verify_historical_weather_batch,
)


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _zigzag_encode(n: int) -> int:
    return (n << 1) ^ (n >> 31)


def _pb_field_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _pb_field_varint(field_num: int, val: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _build_synthetic_mvt_point_tile(layer_name: str, features: list[tuple[int, int, dict[str, str]]]) -> bytes:
    """Build a valid binary Mapbox Vector Tile 2.1 containing Point features at tile-local `(px, py)` in [0..4096]."""
    keys: list[str] = []
    vals: list[str] = []
    key_idx: dict[str, int] = {}
    val_idx: dict[str, int] = {}

    layer_buf = bytearray()
    layer_buf.extend(_pb_field_bytes(1, layer_name.encode("utf-8")))
    layer_buf.extend(_pb_field_varint(5, 4096))  # extent

    for fid, (px, py, props) in enumerate(features, start=1):
        tags_raw = bytearray()
        for k, v in props.items():
            if k not in key_idx:
                key_idx[k] = len(keys)
                keys.append(k)
            if v not in val_idx:
                val_idx[v] = len(vals)
                vals.append(v)
            tags_raw.extend(_encode_varint(key_idx[k]))
            tags_raw.extend(_encode_varint(val_idx[v]))

        # MoveTo(1) with count=1 -> command int = (1 << 3) | 1 = 9
        geom_raw = bytearray()
        geom_raw.extend(_encode_varint(9))
        geom_raw.extend(_encode_varint(_zigzag_encode(px)))
        geom_raw.extend(_encode_varint(_zigzag_encode(py)))

        feat_buf = bytearray()
        feat_buf.extend(_pb_field_varint(1, fid))
        feat_buf.extend(_pb_field_bytes(2, bytes(tags_raw)))
        feat_buf.extend(_pb_field_varint(3, 1))  # Point
        feat_buf.extend(_pb_field_bytes(4, bytes(geom_raw)))
        layer_buf.extend(_pb_field_bytes(2, bytes(feat_buf)))

    for k in keys:
        layer_buf.extend(_pb_field_bytes(3, k.encode("utf-8")))
    for v in vals:
        v_msg = _pb_field_bytes(1, v.encode("utf-8"))
        layer_buf.extend(_pb_field_bytes(4, v_msg))

    return _pb_field_bytes(3, bytes(layer_buf))


def _build_synthetic_pmtiles_v3(z: int, x: int, y: int, mvt_raw: bytes) -> bytes:
    """Build a valid PMTiles v3 binary archive with a 127-byte header, gzipped root directory, and gzipped MVT tile."""
    tile_id = zxy_to_tile_id(z, x, y)
    tile_gz = gzip.compress(mvt_raw)

    # Columnar PMTiles v3 directory: 1 entry (tile_id, run_length=1, length=len(tile_gz), offset=0+1)
    dir_raw = (
        _encode_varint(1)
        + _encode_varint(tile_id)
        + _encode_varint(1)
        + _encode_varint(len(tile_gz))
        + _encode_varint(1)  # offset = val - 1 = 0
    )
    dir_gz = gzip.compress(dir_raw)

    root_offset = 127
    root_len = len(dir_gz)
    tile_data_offset = root_offset + root_len
    tile_data_len = len(tile_gz)

    header = bytearray(127)
    header[0:7] = b"PMTiles"
    header[7] = 3
    struct.pack_into(
        "<8Q",
        header,
        8,
        root_offset,
        root_len,
        0,
        0,
        0,
        0,
        tile_data_offset,
        tile_data_len,
    )
    header[97] = PMTILES_COMP_GZIP  # internal_compression
    header[98] = PMTILES_COMP_GZIP  # tile_compression
    header[99] = 1  # MVT
    header[100] = 0  # min_zoom
    header[101] = 15  # max_zoom

    return bytes(header) + dir_gz + tile_gz


@pytest.mark.asyncio
async def test_pmtiles_v3_mvt_decoder_and_overture_places_search() -> None:
    """Verify bit-exact PMTiles v3 HTTP Range decoding, MVT 2.1 protobuf parsing, and Overture Places filtering."""
    lat, lng = 48.8566, 2.3522
    tx, ty = latlng_to_tile_xy(lat, lng, 14)

    mvt_bytes = _build_synthetic_mvt_point_tile(
        "place",
        [
            (2048, 2048, {"name": "Boulangerie Du Pont", "category": "bakery"}),
            (2200, 2100, {"name": "Pharmacie Centrale", "category": "pharmacy"}),
        ],
    )
    decoded = decode_mvt_tile(mvt_bytes, z=14, x=tx, y=ty)
    assert "place" in decoded
    assert len(decoded["place"]) == 2
    assert decoded["place"][0]["properties"]["name"] == "Boulangerie Du Pont"

    archive = _build_synthetic_pmtiles_v3(14, tx, ty, mvt_bytes)
    header = parse_pmtiles_header(archive[:127])
    assert header.spec_version == 3
    entries = parse_pmtiles_directory(
        archive[header.root_dir_offset : header.root_dir_offset + header.root_dir_length],
        header.internal_compression,
    )
    assert len(entries) == 1
    assert entries[0].tile_id == zxy_to_tile_id(14, tx, ty)

    def _handler(req: httpx.Request) -> httpx.Response:
        if "catalog.json" in str(req.url):
            return httpx.Response(200, json={"latest": "2026-11-18.0"})
        rng = req.headers.get("range") or req.headers.get("Range") or ""
        if rng.startswith("bytes="):
            start_s, end_s = rng[6:].split("-", 1)
            s_idx = int(start_s)
            e_idx = min(len(archive) - 1, int(end_s))
            return httpx.Response(206, content=archive[s_idx : e_idx + 1])
        return httpx.Response(200, content=archive)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res = await search_overture_places(
            center_lat=lat,
            center_lng=lng,
            radius_m=1500.0,
            name_query="Boulangerie",
            http_client=client,
        )
    assert res["available"] is True
    assert res["release"] == "2026-11-18.0"
    assert res["result_count"] == 1
    assert res["places"][0]["name"] == "Boulangerie Du Pont"
    assert res["places"][0]["category"] == "bakery"


@pytest.mark.asyncio
async def test_qlever_osm_sparql_builder_validation_and_spatial_join() -> None:
    """Verify QLever OSM Planet libspatialjoin SPARQL syntax, injection guards, WKT centroid parsing, and query execution."""
    sparql = build_qlever_spatial_join_sparql(
        center_lat=47.9990,
        center_lng=7.8421,
        search_radius_km=20.0,
        primary_tag="shop=bakery",
        secondary_tag="railway=tram_stop",
        proximity_m=150,
        limit=10,
    )
    assert "qlss:libspatialjoin" in sparql
    assert "qlss:maxDistance 150" in sparql
    assert 'osmkey:shop "bakery"' in sparql
    assert 'osmkey:railway "tram_stop"' in sparql

    # Injection guard on malformed OSM tag key
    bad = await search_qlever_osm_spatial(
        center_lat=48.0,
        center_lng=7.8,
        primary_tag="shop;DROP=bakery",
    )
    assert bad["validated"] is False
    assert bad["elements_found"] == 0

    assert parse_wkt_centroid("POINT(7.8421 47.9990)") == (47.999, 7.8421)
    assert parse_wkt_centroid("POLYGON((7.84 47.99, 7.86 47.99, 7.86 48.01, 7.84 48.01))") == (48.0, 7.85)

    def _mock_qlever(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": {
                    "bindings": [
                        {
                            "item": {"value": "https://www.openstreetmap.org/node/12345"},
                            "name": {"value": "Bäckerei Schmidt"},
                            "near_name": {"value": "Bertoldsbrunnen"},
                            "geom": {"value": "POINT(7.8498 47.9949)"},
                        }
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_qlever)) as client:
        res = await search_qlever_osm_spatial(
            center_lat=47.9990,
            center_lng=7.8421,
            search_radius_km=15.0,
            primary_tag="shop=bakery",
            secondary_tag="railway=tram_stop",
            proximity_m=150,
            http_client=client,
        )
    assert res["validated"] is True
    assert res["elements_found"] == 1
    assert "Bäckerei Schmidt" in str(res["extracted_points"][0]["label"])
    assert "Bertoldsbrunnen" in str(res["extracted_points"][0]["label"])


@pytest.mark.asyncio
async def test_flora_biogeography_polygons_ornamental_flag_and_venn_fusion() -> None:
    """Verify iNaturalist S3 GeoModel polygon point-in-polygon (with holes), GBIF facets, and spatial_intersection fusion."""
    med_polygon = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        # Outer Mediterranean box covering Italy/Southern France
                        [[2.0, 38.0], [16.0, 38.0], [16.0, 45.0], [2.0, 45.0], [2.0, 38.0]],
                        # Interior hole around (10, 41)
                        [[9.5, 40.5], [10.5, 40.5], [10.5, 41.5], [9.5, 41.5], [9.5, 40.5]],
                    ],
                },
            }
        ],
    }
    assert point_in_geojson_geometry(43.5, 11.2, med_polygon) is True  # Tuscany inside outer
    assert point_in_geojson_geometry(41.0, 10.0, med_polygon) is False  # Inside hole -> excluded!
    assert point_in_geojson_geometry(59.3, 18.0, med_polygon) is False  # Stockholm outside

    zones = summarize_geojson_range_zones(med_polygon)
    assert len(zones) == 1
    assert 41.0 <= zones[0]["center_lat"] <= 42.0

    def _mock_flora(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "api.inaturalist.org" in url:
            if "trachycarpus" in url.lower():
                return httpx.Response(200, json={"results": [{"id": 64321, "name": "Trachycarpus fortunei", "rank": "species", "observations_count": 20000}]})
            return httpx.Response(200, json={"results": [{"id": 54021, "name": "Pinus pinea", "preferred_common_name": "Italian Stone Pine", "rank": "species", "observations_count": 42000}]})
        if "inaturalist-open-data.s3" in url:
            return httpx.Response(200, json=med_polygon)
        if "api.gbif.org/v1/species/match" in url:
            return httpx.Response(200, json={"usageKey": 5285579})
        if "api.gbif.org/v1/occurrence/search" in url:
            return httpx.Response(
                200,
                json={
                    "count": 1000,
                    "facets": [{"field": "COUNTRY", "counts": [{"name": "IT", "count": 480}, {"name": "ES", "count": 320}]}],
                },
            )
        return httpx.Response(200, json={"results": [{"name": "Pinus pinea", "family": "Pinaceae", "accepted": True}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_flora)) as client:
        pine = await lookup_flora_biogeography(
            "Pinus pinea",
            candidate_points=[
                {"label": "Florence", "lat": 43.77, "lng": 11.25},
                {"label": "Oslo", "lat": 59.91, "lng": 10.75},
            ],
            http_client=client,
        )
        palm = await lookup_flora_biogeography(
            "Trachycarpus fortunei",
            candidate_points=[{"label": "Zurich", "lat": 47.37, "lng": 8.54}],
            http_client=client,
        )

    assert pine["found"] is True
    assert pine["has_geomodel_polygon"] is True
    assert pine["is_common_urban_ornamental"] is False
    assert pine["candidate_checks"][0]["verdict"] == "SUPPORTED"
    assert pine["candidate_checks"][1]["verdict"] == "OUT_OF_RANGE"

    assert palm["is_common_urban_ornamental"] is True
    assert palm["candidate_checks"][0]["verdict"] == "ORNAMENTAL_CAUTION"

    # Data-driven fusion into spatial_intersection.py
    flora_el = build_flora_footprint_element(
        species_name="Pinus pinea",
        range_zones=pine["range_zones"],
        parent_lat=43.77,
        parent_lng=11.25,
        parent_radius_m=50_000.0,
    )
    assert flora_el is not None
    assert flora_el.category == "vegetation"

    scored_pts = score_points_against_physical_constraints(
        [{"label": "Florence", "lat": 43.77, "lng": 11.25}, {"label": "Oslo", "lat": 59.91, "lng": 10.75}],
        flora_geojsons=[("Pinus pinea", med_polygon, False)],
    )
    assert scored_pts[0]["physical_score_delta"] > 0.0
    assert scored_pts[1]["physical_score_delta"] < 0.0


def test_dem_61_ray_skyline_and_copernicus_glo30_url() -> None:
    """Verify Copernicus GLO-30 COG URL formatting, 61-ray skyline extraction, and skyline profile correlation."""
    assert "Copernicus_DSM_COG_10_N45_00_E006_00_DEM" in build_copernicus_glo30_url(45.83, 6.86)
    assert "Copernicus_DSM_COG_10_S34_00_W059_00_DEM" in build_copernicus_glo30_url(-33.5, -58.4)

    # Synthetic mountain peak strictly north (bearing 0°) of observer
    zoom = 11
    obs_lat, obs_lng = 45.80, 6.80
    cx, cy = latlng_to_tile_xy(obs_lat, obs_lng, zoom)
    tx_min, ty_min = cx - 1, cy - 1
    w, h = 768, 768
    grid = [500.0] * (w * h)
    # Place a tall 3200 m conical peak directly north of center pixel
    obs_px = int(((obs_lng + 180.0) / 360.0 * (2**zoom) - tx_min) * 256)
    import math as _m

    obs_yf = (1.0 - _m.log(_m.tan(_m.radians(obs_lat)) + 1.0 / _m.cos(_m.radians(obs_lat))) / _m.pi) / 2.0 * (2**zoom)
    obs_py = int((obs_yf - ty_min) * 256)
    peak_px, peak_py = obs_px, max(40, obs_py - 80)
    for py in range(max(0, peak_py - 30), min(h, peak_py + 30)):
        for px in range(max(0, peak_px - 30), min(w, peak_px + 30)):
            d = _m.hypot(px - peak_px, py - peak_py)
            if d < 28:
                grid[py * w + px] = 500.0 + (2700.0 * (1.0 - d / 28.0))

    patch = ElevationRasterPatch(zoom=zoom, tx_min=tx_min, ty_min=ty_min, width=w, height=h, grid_m=grid)
    sig = compute_skyline_signature(patch, obs_lat=obs_lat, obs_lng=obs_lng, heading_deg=0.0, num_rays=61)
    assert sig is not None
    assert sig["num_rays"] == 61
    assert len(sig["highres_skyline_61_deg"]) == 61
    assert len(sig["ray_angles_deg"]) == 5
    assert sig["profile_shape"] == "central_peak"
    assert sig["max_elevation_angle_deg"] > 5.0
    assert abs(sig["peak_azimuth_offset_deg"]) <= 6.0

    # Correlation check: identical profile ~1.0 vs inverted valley much lower
    peak_prof = [1.0, 3.0, 9.0, 14.0, 9.0, 3.0, 1.0]
    valley_prof = [14.0, 9.0, 3.0, 1.0, 3.0, 9.0, 14.0]
    assert compute_skyline_profile_correlation(peak_prof, peak_prof) == 1.0
    assert compute_skyline_profile_correlation(peak_prof, valley_prof) < 0.35
    assert classify_horizon_angles([1.0] * 61) == "flat"


@pytest.mark.asyncio
async def test_open_meteo_batch_weather_and_shadowfinder_band() -> None:
    """Verify single-call Open-Meteo batch archive falsification + Bellingcat ShadowFinder ratio evaluation."""

    def _mock_meteo(req: httpx.Request) -> httpx.Response:
        # 3 locations in one batch response (JSON array)
        return httpx.Response(
            200,
            json=[
                {
                    "latitude": 48.85,
                    "longitude": 2.35,
                    "hourly": {
                        "time": [f"2024-07-15T{h:02d}:00" for h in range(24)],
                        "temperature_2m": [24.0] * 24,
                        "precipitation": [0.0] * 24,
                        "cloud_cover": [8.0] * 24,
                        "snow_depth": [0.0] * 24,
                        "direct_radiation": [680.0] * 24,
                    },
                },
                {
                    "latitude": 51.50,
                    "longitude": -0.12,
                    "hourly": {
                        "time": [f"2024-07-15T{h:02d}:00" for h in range(24)],
                        "temperature_2m": [15.0] * 24,
                        "precipitation": [4.5] * 24,
                        "cloud_cover": [98.0] * 24,
                        "snow_depth": [0.0] * 24,
                        "direct_radiation": [20.0] * 24,
                    },
                },
            ],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_meteo)) as client:
        res = await verify_historical_weather_batch(
            candidates=[
                {"label": "Paris", "lat": 48.85, "lng": 2.35},
                {"label": "London", "lat": 51.50, "lng": -0.12},
            ],
            date_iso="2024-07-15",
            hour_local=14,
            observed_condition="clear_sunny",
            http_client=client,
        )

    assert res["available"] is True
    assert res["candidates_checked"] == 2
    by_lbl = {r["label"]: r for r in res["results"]}
    assert by_lbl["Paris"]["verdict"] == "CONSISTENT"
    assert by_lbl["London"]["verdict"] == "CONTRADICTED"

    # ShadowFinder check: at 12:00 UTC on June 21 near Tropic of Cancer (23.4°N, 0°E), sun is nearly overhead (~89°, shadow ratio ~0.02)
    # while at 60°N (Oslo), solar elevation is ~53.4° (shadow ratio ~0.74)
    shadow_eval = evaluate_shadow_ratio_band(
        candidates=[
            {"label": "Oslo_60N", "lat": 60.0, "lng": 0.0},
            {"label": "Tropic_23N", "lat": 23.4, "lng": 0.0},
        ],
        datetime_str="2024:06:21 12:00:00",
        observed_shadow_ratio=0.74,
        utc_offset_str="+00:00",
    )
    assert len(shadow_eval) == 2
    assert shadow_eval[0]["label"] == "Oslo_60N"
    assert shadow_eval[0]["verdict"] == "CONSISTENT"


def test_local_geometa_rag_and_cycle1_conditional_tool_wiring() -> None:
    """Verify offline GeoMeta RAG accuracy, forensic briefing generation, and conditional Cycle 1 Phase 3 tool activation."""
    assert get_geometa_kb_size() >= 30

    cz = search_geometa_kb("white bollard with double orange amber reflector", category="bollard")
    assert cz["match_count"] >= 1
    assert cz["country_rankings"][0]["country"] in ("Czechia", "Slovakia")

    tw = search_geometa_kb("concrete utility pole diagonal yellow black stripes reaching ground", category="utility_pole")
    assert tw["country_rankings"][0]["country"] == "Taiwan"

    be = search_geometa_kb("white EU license plate with dark red maroon lettering", category="license_plate")
    assert be["country_rankings"][0]["country"] == "Belgium"

    hu = search_geometa_kb("double acute vowels ő ű utca street sign", category="language_script")
    assert hu["country_rankings"][0]["country"] == "Hungary"

    # Forensic briefing injection (< 5 ms offline)
    clues = [
        VisualClue(
            id="clue_01",
            category="bollard",
            label="Cylindrical white bollard with thin red ring",
            description="Round plastic French roadside bollard with narrow red band",
            geo_implication="France",
            confidence=0.92,
        ),
        VisualClue(
            id="clue_02",
            category="utility_pole",
            label="Slotted concrete pole with blue sticker",
            description="Tapered concrete utility pole with small square holes",
            geo_implication="France",
            confidence=0.88,
        ),
    ]
    brief = build_forensic_geometa_brief(clues)
    assert "LOCAL GEOMETA REFERENCE HINTS" in brief
    assert "France" in brief

    # Conditional Cycle 1 Phase 3 tool selection
    bundle = build_default_tool_bundle(Settings(GEMINI_API_KEY="test-key"))
    c1_enriched = _select_declarations_for_stage(
        bundle.declarations,
        "region_city",
        has_mountain_horizon=True,
        has_landmark_or_predefined=True,
        has_flora_clue=True,
        has_exif_datetime=True,
        has_brand_or_sign=True,
    )
    c1_names = {d.name for d in c1_enriched}
    assert {
        "geometa_lookup",
        "flora_biogeography_search",
        "historical_weather_verify",
        "qlever_osm_spatial_search",
        "dem_horizon_search",
        "wikidata_spatial_search",
    }.issubset(c1_names)
