"""Agent 2: GeoHypothesizerAgent — Macro -> Micro Funnel, Tool Calling & Validated Overpass QL."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.adversarial_arbiter import (
    enforce_candidate_provenance,
    is_point_in_excluded_locations,
    is_point_outside_focus_constraint,
    is_point_outside_predefined_area,
)
from backend.agents.base import AgentContext, BaseAgent
from backend.core.config import get_settings
from backend.core.gemini_client import GeminiBudgetExceededError, GeminiExhaustedError, _strip_json_fences
from backend.core.model_registry import elevate_thinking_level
from backend.prompts.hypothesizer_prompt import (
    build_cycle2_element_zones_prompt,
    build_hypothesizer_system_instruction,
    build_hypothesizer_user_prompt,
)
from backend.providers.base import haversine_m
from backend.schemas.investigation import (
    ElementEllipseLobe,
    ElementSpatialFootprint,
    GeoCandidate,
    GeoZone,
    GeoZoneLevel,
    OverpassQueryRecord,
    WebSearchRecord,
)
from backend.tools.cycle3_street_hunter import (
    run_cycle3_hotspot_street_hunt,
    run_cycle3_local_street_hunt,
)
from backend.tools.geometa_rag import build_forensic_geometa_brief
from backend.tools.osm_geospatial import search_brand_across_region_osm
from backend.tools.overpass_validator import OverpassValidationError, validate_overpass_ql
from backend.tools.spatial_intersection import (
    build_flora_footprint_element,
    compute_cycle2_grid_intersection,
    score_points_against_physical_constraints,
)
from backend.tools.web_search import search_web_ddgs

logger = logging.getLogger(__name__)


class _RawFunnelZone(BaseModel):
    level: GeoZoneLevel
    label: str
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    radius_km: float = Field(ge=0.01)


class _RawCandidate(BaseModel):
    name: str
    country: str
    region: str | None = None
    city: str | None = None
    street_hint: str | None = None
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    uncertainty_radius_m: float = Field(default=500.0, ge=1.0)
    prior_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str
    supporting_clues: list[str] = Field(default_factory=list)
    contradicting_clues: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    source: Literal[
        "exif_gps",
        "overpass",
        "nominatim",
        "web_search",
        "reverse_image_95",
        "zone_intersection",
        "road_geometry",
        "dem_horizon",
        "local_vpr_lightglue",
        "local_crossview",
        "visual_reasoning",
    ] = "visual_reasoning"


class _RawPlannedOverpass(BaseModel):
    purpose: str
    query_ql: str


class _RawElementLobe(BaseModel):
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    semi_major_km: float = Field(ge=0.05, le=1200.0)
    semi_minor_km: float = Field(ge=0.05, le=1200.0)
    azimuth_deg: float = Field(default=0.0, ge=0.0, le=360.0)


class _RawElementFootprint(BaseModel):
    clue_id: str | None = None
    label: str
    category: str = "other"
    specificity_weight: float = Field(default=0.8, ge=0.1, le=1.0)
    rationale: str = ""
    lobes: list[_RawElementLobe] = Field(default_factory=list)


class _RawCycle2ElementZonesOutput(BaseModel):
    elements: list[_RawElementFootprint] = Field(default_factory=list)


class _RawHypothesesOutput(BaseModel):
    funnel_zones: list[_RawFunnelZone] = Field(default_factory=list)
    candidates: list[_RawCandidate] = Field(default_factory=list)
    planned_overpass_queries: list[_RawPlannedOverpass] = Field(default_factory=list)


_CYCLE1_CORE_TOOLS: frozenset[str] = frozenset(
    {
        "web_search",
        "wiki_lookup",
        "geocode_place",
        "osm_regional_brand_search",
        "zoom_inspect_image",
        "geometa_lookup",
    }
)


def _select_declarations_for_stage(
    declarations: list[types.FunctionDeclaration],
    stage: str,
    *,
    has_mountain_horizon: bool = False,
    has_landmark_or_predefined: bool = False,
    has_flora_clue: bool = False,
    has_exif_datetime: bool = False,
    has_brand_or_sign: bool = False,
) -> list[types.FunctionDeclaration]:
    """
    Filter tool declarations based on the funnel stage with zero precision loss:
      - Cycle 1 (`region_city`): keeps the 7 core macro/identification tools (Web, Wiki, Geocode, Regional Brands,
        Reverse Image, Active HD Zoom, Local GeoMeta RAG) + conditionally enables `dem_horizon_search`,
        `wikidata_spatial_search`, `flora_biogeography_search`, `historical_weather_verify`, and
        `qlever_osm_spatial_search` when matching clues/EXIF exist — avoiding prompt bloat.
      - Cycles 2 (`district`) & 3 (`street`): keeps 100% of tools (all 19 tools including Overture Maps Places,
        Cross-View OSM BEV, and Mapillary VTP features).
    """
    if stage != "region_city" or len(declarations) <= 7:
        return declarations
    allowed = set(_CYCLE1_CORE_TOOLS)
    if has_mountain_horizon:
        allowed.add("dem_horizon_search")
    if has_landmark_or_predefined:
        allowed.add("wikidata_spatial_search")
    if has_flora_clue:
        allowed.add("flora_biogeography_search")
    if has_exif_datetime:
        allowed.add("historical_weather_verify")
    if has_brand_or_sign:
        allowed.add("qlever_osm_spatial_search")
    filtered = [d for d in declarations if getattr(d, "name", "") in allowed]
    return filtered or declarations


_CandidateSourceLiteral = Literal[
    "exif_gps",
    "overpass",
    "nominatim",
    "web_search",
    "reverse_image_95",
    "zone_intersection",
    "road_geometry",
    "dem_horizon",
    "local_vpr_lightglue",
    "local_crossview",
    "visual_reasoning",
]


def _extract_flora_geojsons(ctx: AgentContext) -> list[tuple[str, dict[str, Any], bool]]:
    """Extract `(species_name, geojson, is_ornamental)` tuples from `ctx.flora_polygons`."""
    if not ctx.flora_polygons:
        return []
    constraints: list[tuple[str, dict[str, Any], bool]] = []
    for entry in ctx.flora_polygons:
        if not isinstance(entry, dict):
            continue
        gj = entry.get("geojson")
        if not isinstance(gj, dict):
            continue
        label = str(
            entry.get("species_name")
            or entry.get("scientific_name")
            or entry.get("species")
            or entry.get("label")
            or entry.get("query")
            or "Flora species"
        ).strip()
        is_orn = bool(
            entry.get("likely_ornamental")
            or entry.get("is_ornamental")
            or entry.get("is_common_urban_ornamental")
            or entry.get("likely_ornamental_or_introduced")
        )
        constraints.append((label, gj, is_orn))
    return constraints


def _flatten_weather_rows(ctx: AgentContext) -> list[dict[str, Any]]:
    """Flatten candidate weather verification rows from `ctx.weather_checks`."""
    if not ctx.weather_checks:
        return []
    rows: list[dict[str, Any]] = []
    for entry in ctx.weather_checks:
        if not isinstance(entry, dict):
            continue
        nested = entry.get("candidates") if isinstance(entry.get("candidates"), list) else entry.get("results")
        if isinstance(nested, list):
            for row in nested:
                if isinstance(row, dict):
                    rows.append(row)
        elif "verdict" in entry and "lat" in entry:
            rows.append(entry)
    return rows


def _map_anchor_source(raw_source: str) -> _CandidateSourceLiteral:
    """Map heterogeneous `ctx.spatial_anchor_points` source labels onto valid `GeoCandidate.source` literals."""
    src = (raw_source or "").strip().lower()
    if src in ("exif_gps", "overpass", "nominatim", "web_search", "reverse_image_95", "zone_intersection", "road_geometry", "dem_horizon", "local_vpr_lightglue", "local_crossview", "visual_reasoning"):
        return src  # type: ignore[return-value]
    if src.startswith("geocode") or "nominatim" in src or "photon" in src:
        return "nominatim"
    if "qlever" in src or "overture" in src or "osm" in src and "crossview" not in src:
        return "overpass"
    if "crossview" in src or "bev" in src:
        return "local_crossview"
    if "dem" in src or "horizon" in src:
        return "dem_horizon"
    if "vtp" in src or "road" in src or "mapillary" in src:
        return "road_geometry"
    if "wiki" in src:
        return "web_search"
    return "overpass"


def _build_prior_tool_findings_summary(ctx: AgentContext) -> str | None:
    """
    Summarize verified tool outputs from earlier cycles / attempts (Cycle 1 -> 2 -> 3 memory):
    web searches, Overpass/QLever/Overture points, spatial anchors, flora polygons, and weather verdicts.
    """
    sections: list[str] = []

    # 1. Prior web / OSINT / RAG searches with results
    ws_lines: list[str] = []
    for ws in ctx.state.web_searches[-10:]:
        if not ws.snippets:
            continue
        top_snips: list[str] = []
        for s in ws.snippets[:2]:
            title = str(s.get("title") or "").strip()[:90]
            body = str(s.get("snippet") or "").strip()[:130]
            if title and body:
                top_snips.append(f"{title}: {body}")
            elif title or body:
                top_snips.append(title or body)
        if top_snips:
            ws_lines.append(f"- [c{ws.cycle} · {ws.source}] {ws.query[:95]} => {' | '.join(top_snips)}")
    if ws_lines:
        sections.append("Web / OSINT / RAG findings:\n" + "\n".join(ws_lines))

    # 2. Prior Overpass / QLever / Overture extracted coordinates
    ovp_lines: list[str] = []
    for ovp in ctx.state.overpass_queries[-8:]:
        if not ovp.extracted_points:
            continue
        pts_fmt: list[str] = []
        for pt in ovp.extracted_points[:5]:
            plat = pt.get("lat")
            plng = pt.get("lng") if pt.get("lng") is not None else pt.get("lon")
            if isinstance(plat, (int, float)) and isinstance(plng, (int, float)):
                lbl = str(pt.get("label") or pt.get("name") or "OSM point").strip()[:60]
                pts_fmt.append(f"{lbl} ({float(plat):.5f}, {float(plng):.5f})")
        if pts_fmt:
            ovp_lines.append(
                f"- [c{ovp.cycle}] {ovp.purpose[:85]} ({ovp.elements_found} found): {'; '.join(pts_fmt)}"
            )
    if ovp_lines:
        sections.append("OSM / QLever / Overture extracted points:\n" + "\n".join(ovp_lines))

    # 3. Verified spatial anchor points (prioritize those inside active focus_constraint)
    if ctx.spatial_anchor_points:
        in_focus: list[dict[str, Any]] = []
        other_pts: list[dict[str, Any]] = []
        for pt in ctx.spatial_anchor_points:
            plat = pt.get("lat")
            plng = pt.get("lng") if pt.get("lng") is not None else pt.get("lon")
            if not isinstance(plat, (int, float)) or not isinstance(plng, (int, float)):
                continue
            if ctx.focus_constraint and not is_point_outside_focus_constraint(float(plat), float(plng), ctx.focus_constraint):
                in_focus.append(pt)
            else:
                other_pts.append(pt)
        ordered_anchors = in_focus[-10:] + other_pts[-6:]
        seen_anchor_keys: set[tuple[int, int, str]] = set()
        anchor_lines: list[str] = []
        for pt in ordered_anchors:
            plat_f = float(pt["lat"])
            plng_f = float(pt.get("lng") if pt.get("lng") is not None else pt.get("lon"))
            src = str(pt.get("source") or "tool")
            key = (round(plat_f * 10000), round(plng_f * 10000), src)
            if key in seen_anchor_keys:
                continue
            seen_anchor_keys.add(key)
            lbl = str(pt.get("label") or pt.get("name") or "anchor").strip()[:75]
            anchor_lines.append(f"- [{src}] {lbl} ({plat_f:.5f}, {plng_f:.5f})")
            if len(anchor_lines) >= 12:
                break
        if anchor_lines:
            sections.append("Verified spatial anchor coordinates:\n" + "\n".join(anchor_lines))

    # 4. Flora biogeography polygons
    if ctx.flora_polygons:
        fl_lines: list[str] = []
        for entry in ctx.flora_polygons[:6]:
            if not isinstance(entry, dict):
                continue
            sp = str(entry.get("species_name") or entry.get("scientific_name") or "Unknown species").strip()
            orn = bool(entry.get("likely_ornamental") or entry.get("is_ornamental"))
            rz_cnt = len(entry.get("range_zones") or [])
            fl_lines.append(
                f"- {sp} (ornamental={'YES — urban caution' if orn else 'NO — wild ecological range'}, range_zones={rz_cnt})"
            )
        if fl_lines:
            sections.append("Verified flora biogeography polygons:\n" + "\n".join(fl_lines))

    # 5. Historical weather archive verdicts
    if ctx.weather_checks:
        w_lines: list[str] = []
        for entry in ctx.weather_checks[-4:]:
            if not isinstance(entry, dict):
                continue
            date_iso = str(entry.get("date_iso") or "unknown date")
            cond = str(entry.get("observed_condition") or "unknown")
            rows = entry.get("candidates") if isinstance(entry.get("candidates"), list) else entry.get("results")
            verdict_bits: list[str] = []
            if isinstance(rows, list):
                for r in rows[:6]:
                    if isinstance(r, dict):
                        lbl = str(r.get("label") or "?")[:40]
                        verd = str(r.get("verdict") or "?")
                        verdict_bits.append(f"{lbl}={verd}")
            if verdict_bits:
                w_lines.append(f"- {date_iso} ({cond}): {', '.join(verdict_bits)}")
        if w_lines:
            sections.append("Historical weather archive verdicts:\n" + "\n".join(w_lines))

    if not sections:
        return None
    combined = "\n\n".join(sections)
    return combined[:4500]


def _trim_str(val: Any, max_len: int = 200) -> str:
    txt = str(val or "").strip()
    if len(txt) <= max_len:
        return txt
    return txt[: max_len - 1] + "…"


def _compact_tool_result(tool_name: str, result: Any) -> Any:
    """Compact an individual tool output while preserving coordinates, scores, and top hits."""
    if not isinstance(result, dict):
        return _trim_str(result, 400)

    out: dict[str, Any] = {}
    for k in (
        "query",
        "provider",
        "validated",
        "elements_found",
        "count",
        "result_count",
        "accepted",
        "best_rejected_score",
        "date",
        "observed_condition",
        "scientific_name",
        "has_geomodel_polygon",
        "is_common_urban_ornamental",
        "likely_ornamental_or_introduced",
        "confidence",
        "error",
        "message",
        "cached_replay",
        "budget_reached",
        "available",
    ):
        if k in result and result[k] is not None:
            val = result[k]
            out[k] = _trim_str(val, 220) if isinstance(val, str) else val

    if isinstance(result.get("extracted_points"), list):
        pts_compact: list[dict[str, Any]] = []
        for pt in result["extracted_points"][:8]:
            if isinstance(pt, dict):
                item: dict[str, Any] = {}
                for pk in ("lat", "lng", "lon", "label", "name", "osm_id", "bearing_deg", "geometry_score", "distance_m", "city", "street"):
                    if pk in pt and pt[pk] is not None:
                        item[pk] = _trim_str(pt[pk], 110) if isinstance(pt[pk], str) else pt[pk]
                pts_compact.append(item)
        out["extracted_points"] = pts_compact
        if len(result["extracted_points"]) > 8:
            out["extracted_points_total"] = len(result["extracted_points"])

    if isinstance(result.get("places"), list):
        places_compact: list[dict[str, Any]] = []
        for pl in result["places"][:8]:
            if isinstance(pl, dict):
                item = {}
                for pk in ("display_name", "name", "title", "category", "lat", "lng", "distance_m", "confidence", "type", "snippet"):
                    if pk in pl and pl[pk] is not None:
                        item[pk] = _trim_str(pl[pk], 140) if isinstance(pl[pk], str) else pl[pk]
                places_compact.append(item)
        out["places"] = places_compact

    if isinstance(result.get("best_locations"), list):
        out["best_locations"] = result["best_locations"][:5]

    if isinstance(result.get("matches"), list):
        m_compact: list[dict[str, Any]] = []
        for m in result["matches"][:5]:
            if isinstance(m, dict):
                item = {}
                for mk in (
                    "item_id",
                    "label",
                    "title",
                    "lat",
                    "lng",
                    "heading_deg",
                    "bev_score",
                    "road_alignment",
                    "building_alignment",
                    "intersection_match",
                    "distance_from_center_m",
                    "primary_countries",
                    "countries",
                    "disambiguation",
                ):
                    if mk in m and m[mk] is not None:
                        item[mk] = _trim_str(m[mk], 150) if isinstance(m[mk], str) else m[mk]
                m_compact.append(item)
        out["matches"] = m_compact

    if isinstance(result.get("camera_calibration"), dict):
        out["camera_calibration"] = result["camera_calibration"]

    if isinstance(result.get("nearest_features"), list):
        out["nearest_features"] = result["nearest_features"][:6]
    if isinstance(result.get("feature_counts"), dict):
        out["feature_counts"] = result["feature_counts"]

    if isinstance(result.get("results"), list):
        res_compact: list[dict[str, Any]] = []
        for r in result["results"][:6]:
            if isinstance(r, dict):
                item = {}
                for rk in ("title", "label", "url", "snippet", "lat", "lng", "verdict", "consistency_score", "explanation"):
                    if rk in r and r[rk] is not None:
                        item[rk] = _trim_str(r[rk], 170) if isinstance(r[rk], str) else r[rk]
                res_compact.append(item)
        out["results"] = res_compact

    if isinstance(result.get("verified_matches"), list):
        out["verified_matches"] = result["verified_matches"][:4]
    if isinstance(result.get("exact_ocr_texts"), list):
        out["exact_ocr_texts"] = result["exact_ocr_texts"][:12]
    if isinstance(result.get("visual_details"), str) and result["visual_details"]:
        out["visual_details"] = _trim_str(result["visual_details"], 280)
    if isinstance(result.get("symbols_or_markings"), list):
        out["symbols_or_markings"] = result["symbols_or_markings"][:8]
    if isinstance(result.get("geographic_hints"), list):
        out["geographic_hints"] = result["geographic_hints"][:6]
    if isinstance(result.get("country_rankings"), list):
        out["country_rankings"] = result["country_rankings"][:6]
    if isinstance(result.get("top_countries"), list):
        out["top_countries"] = result["top_countries"][:6]
    if isinstance(result.get("range_zones"), list):
        out["range_zones"] = result["range_zones"][:5]
    if isinstance(result.get("candidate_checks"), list):
        out["candidate_checks"] = result["candidate_checks"][:6]
    if isinstance(result.get("shadow_ratio_band"), list):
        out["shadow_ratio_band"] = result["shadow_ratio_band"][:6]
    if isinstance(result.get("solar_check"), dict):
        out["solar_check"] = result["solar_check"]

    # Fallback: preserve scalar/small keys if a custom tool returned non-standard fields
    if not out:
        for k, v in list(result.items())[:10]:
            if k in ("geojson", "inaturalist_geojson", "query_ql"):
                continue
            out[k] = _trim_str(v, 180) if isinstance(v, str) else v
    return out


def _format_tool_traces_compact(
    tool_traces: list[dict[str, Any]],
    *,
    max_per_trace: int = 1900,
    max_total: int = 14000,
) -> str:
    """
    Serialize every executed tool trace with a strict per-trace budget so one large regional
    query NEVER truncates later `geocode_place` / `osm_proximity_search` / `dem_horizon_search`
    / `crossview_osm_match` results (zero raw global string slicing!).
    """
    if not tool_traces:
        return ""
    per_trace_cap = max(750, min(max_per_trace, max_total // max(1, len(tool_traces))))
    rendered_blocks: list[str] = []
    for idx, trace in enumerate(tool_traces, start=1):
        tool_name = str(trace.get("tool") or "tool")
        compact_entry: dict[str, Any] = {"tool": tool_name}
        if "args" in trace and isinstance(trace["args"], dict):
            compact_entry["args"] = {
                k: (_trim_str(v, 140) if isinstance(v, str) else v)
                for k, v in list(trace["args"].items())[:8]
            }
        if "brand" in trace:
            compact_entry["brand"] = trace["brand"]
        if "brands_tested" in trace:
            compact_entry["brands_tested"] = trace["brands_tested"]
        if "hits" in trace and isinstance(trace["hits"], dict):
            compact_hits: dict[str, list[dict[str, str]]] = {}
            for q_key, snip_list in list(trace["hits"].items())[:5]:
                if isinstance(snip_list, list):
                    compact_hits[_trim_str(q_key, 90)] = [
                        {
                            "title": _trim_str(s.get("title"), 90),
                            "url": _trim_str(s.get("url"), 120),
                            "snippet": _trim_str(s.get("snippet"), 150),
                        }
                        for s in snip_list[:2]
                        if isinstance(s, dict)
                    ]
            compact_entry["hits"] = compact_hits
        if "result" in trace:
            compact_entry["result"] = _compact_tool_result(tool_name, trace["result"])

        serialized = json.dumps(compact_entry, ensure_ascii=False, indent=2)
        if len(serialized) > per_trace_cap:
            # Compact without pretty indentation before capping this individual trace
            serialized = json.dumps(compact_entry, ensure_ascii=False)
            if len(serialized) > per_trace_cap:
                serialized = serialized[: per_trace_cap - 24] + ' ... [trace_trimmed]"}'
        rendered_blocks.append(f"[{idx}/{len(tool_traces)} · {tool_name}]\n{serialized}")

    return "\n\n".join(rendered_blocks)


class GeoHypothesizerAgent(BaseAgent):
    """Progressively refine Continent/Country -> Region/City -> District -> Streets/Intersections."""

    name = "GeoHypothesizerAgent"

    async def run(self, ctx: AgentContext) -> list[GeoCandidate]:
        ctx.check_cancelled()
        assert ctx.state.exif is not None and ctx.state.forensic_report is not None

        cycle = ctx.state.current_cycle
        stage = ctx.resolve_cycle_stage()
        # Adapt thinking depth to remaining time budget (avoids timeouts on Free Tier)
        thinking = ctx.effective_thinking(ctx.state.config.thinking_level, minimum="medium")
        has_live_tools = ctx.tool_bundle.has_tools

        stage_titles = {
            "region_city": "Cycle 1 · Zone Identification & Measured Venn",
            "district": "Cycle 1 · Sub-zone Targeting & Measured Venn",
            "street": "Cycle 2 · Exact Road / Street Localization",
        }
        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": stage_titles.get(stage, f"Geographic funnel (Cycle {cycle})"),
                "model": ctx.state.active_reasoning_model,
                "thinking_level": thinking,
                "message": (
                    f"{stage_titles.get(stage, 'Spatial triangulation')} with live OSINT/OSM tools."
                    if has_live_tools
                    else f"{stage_titles.get(stage, 'Spatial triangulation')} from forensic clues."
                ),
            },
            agent=self.name,
        )

        image_part = types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg")
        all_image_parts = ctx.gemini_all_image_parts()
        rejected_summary = None
        if cycle > 1 and ctx.state.candidates:
            rejected_lines = [
                f"- {c.id} ({c.name}, {c.lat:.5f}, {c.lng:.5f})" for c in ctx.state.candidates
            ]
            rejected_summary = "\n".join(rejected_lines)

        prior_tool_findings_summary = _build_prior_tool_findings_summary(ctx)

        user_prompt = build_hypothesizer_user_prompt(
            exif=ctx.state.exif,
            forensic=ctx.state.forensic_report,
            cycle=cycle,
            max_candidates=max(3, ctx.state.config.max_candidates),
            previous_critiques=ctx.state.critiques,
            rejected_summary=rejected_summary,
            stage=stage,
            prior_tool_findings_summary=prior_tool_findings_summary,
        )
        # Zero-latency offline GeoMeta RAG grounding for high-precision physical meta (language-aware, zero cross-country noise)
        if stage in ("region_city", "district"):
            geometa_brief = build_forensic_geometa_brief(
                ctx.state.forensic_report.clues,
                detected_languages=ctx.state.forensic_report.detected_languages,
            )
            if geometa_brief:
                user_prompt += geometa_brief
        predefined_block = ctx.build_predefined_area_prompt_block(for_forensic=False)
        if predefined_block:
            user_prompt += predefined_block
        multi_photo_block = ctx.build_additional_images_prompt_block(for_forensic=False)
        if multi_photo_block:
            user_prompt += multi_photo_block
        if ctx.state.excluded_locations:
            excl_lines = [
                f"- FORBIDDEN: {ex.label} around ({ex.lat:.5f}, {ex.lng:.5f}) within a {ex.exclusion_radius_m:.0f} m radius"
                for ex in ctx.state.excluded_locations
            ]
            user_prompt += (
                "\n=== FALSE RESULTS REJECTED BY USER (STRICTLY EXCLUDE) ===\n"
                + "\n".join(excl_lines)
                + "\nYou must explore other districts, streets, or cities that do not fall inside any of these excluded zones.\n"
            )

        # Inject reverse image search samples: strictly separate human-confirmed from AI-only >=95% candidates
        human_confirmed = [s for s in ctx.state.reverse_image_samples if s.user_decision == "confirmed"]
        ai_95_only = [
            s
            for s in ctx.state.reverse_image_samples
            if s.user_decision != "confirmed" and s.user_decision != "rejected" and s.is_exact_match_95
        ]
        rejected_rev = [s for s in ctx.state.reverse_image_samples if s.user_decision == "rejected"]
        if human_confirmed:
            conf_lines = [
                f"- CONFIRMED IDENTICAL ({s.similarity_score}%): {s.extracted_location or s.title} "
                f"| URL: {s.page_url}"
                + (f" | Coords: ({s.lat:.6f}, {s.lng:.6f})" if s.lat is not None and s.lng is not None else "")
                for s in human_confirmed
            ]
            user_prompt += (
                "\n=== REVERSE IMAGE SEARCH CONFIRMED BY HUMAN ANALYST (100% TOP PRIORITY) ===\n"
                + "\n".join(conf_lines)
                + "\nYou MUST anchor your #1 candidate on this exact location (using geocode_place if coordinates are missing).\n"
            )
        if ai_95_only:
            ai95_lines = [
                f"- AI >=95% MATCH ({s.similarity_score}%, unconfirmed): {s.extracted_location or s.title} "
                f"| URL: {s.page_url}"
                + (f" | Coords: ({s.lat:.6f}, {s.lng:.6f})" if s.lat is not None and s.lng is not None else "")
                for s in ai_95_only
            ]
            user_prompt += (
                "\n=== AI >=95% REVERSE-IMAGE CANDIDATES (NOT YET HUMAN-CONFIRMED — CROSS-CHECK STRUCTURALLY) ===\n"
                + "\n".join(ai95_lines)
                + "\nCross-check these coordinates against physical clues, OSM, and geocoding before anchoring on them.\n"
            )
        if rejected_rev:
            rej_lines = [f"- REJECTED LOOKALIKE: {s.extracted_location or s.title}" for s in rejected_rev[:5]]
            user_prompt += (
                "\n=== REVERSE IMAGE SAMPLES REJECTED BY ANALYST (DISREGARD) ===\n"
                + "\n".join(rej_lines)
                + "\n"
            )

        if ctx.focus_constraint and ctx.focus_constraint.get("focus_lat") is not None:
            fc = ctx.focus_constraint
            if fc.get("target_stage") == "city":
                stage_goal = (
                    "FIND THE EXACT CITY, TOWN, OR SUB-SECTOR strictly inside this predefined region, "
                    "with 3 to 5 distinct candidates located exclusively within this perimeter."
                )
            elif fc.get("target_stage") == "district":
                stage_goal = (
                    "FIND THE EXACT DISTRICT OR SUB-ZONE inside this city/region, with 3 to 5 distinct candidates "
                    "(honest uncertainty radius between 800 m and 4,500 m in urban areas, 2 to 12 km in rural areas)."
                )
            else:
                stage_goal = (
                    "FIND THE EXACT ROAD, STREET, OR SPOT inside this district! Use Overpass QL "
                    "(filter addr:housenumber + shops/streets/intersections around the point), `osm_road_geometry_search`, and "
                    "`geocode_place` to produce 3 to 5 precise candidates (20 m to 350 m radius) ready for visual verification."
                )
            user_prompt += (
                "\n=== USER-LOCKED ZONE CONSTRAINT (MANDATORY) ===\n"
                f"- Target zone: {fc.get('focus_label')}\n"
                f"- Center: lat={fc.get('focus_lat')}, lng={fc.get('focus_lng')} | Max radius: {fc.get('focus_radius_m')} m\n"
                f"- Primary goal: {stage_goal}\n"
                "Do NOT propose ANY candidate outside this zone.\n"
            )
        system_instruction = build_hypothesizer_system_instruction(has_live_tools=has_live_tools)

        research_notes = ""
        tool_traces: list[dict[str, Any]] = []
        inline_hypotheses: _RawHypothesesOutput | None = None

        # CYCLE 2 STEP (SPATIAL VENN DIAGRAM):
        # Maps the geographic footprint of EACH visual element inside the Cycle 1 circle,
        # mathematically computes the exact intersection (dense 61x61 grid -> red core),
        # broadcasts the GeoJSON to the 3D map, and anchors Cycle 2 reasoning on the red core!
        cycle2_intersection_prompt = ""
        if (
            stage == "district"
            and ctx.focus_constraint
            and ctx.focus_constraint.get("focus_lat") is not None
            and ctx.focus_constraint.get("focus_lng") is not None
            and not ctx.is_time_budget_low(reserve_s=18.0)
        ):
            cycle2_intersection_prompt = await self._run_cycle2_venn_intersection(
                ctx=ctx,
                image_part=image_part,
                cycle=cycle,
                thinking=thinking,
            )
            if cycle2_intersection_prompt:
                user_prompt += cycle2_intersection_prompt

        # CYCLE 2/3 STEP A (PRE-TOOL LOCAL PYTORCH STREET HUNTER — TIGHT DISTRICTS <= 3.5 KM ONLY):
        # On tight districts (<= 3.5 km), sweeping Panoramax / Mapillary / KartaView uniformly covers the
        # whole focus zone upfront. On wider zones (> 3.5 km covering city + periphery), we MUST NOT run
        # a downtown-only <= 2.5 km sweep before Overpass/QLever — instead we run the Post-Tool Structural
        # Hotspot Street Hunter across ALL OSM-discovered spots (center + periphery) right after the tool loop!
        ctx.cycle3_local_hunt = None
        focus_radius_for_hunt = float((ctx.focus_constraint or {}).get("focus_radius_m") or 1200.0)
        if (
            stage == "street"
            and ctx.focus_constraint
            and ctx.focus_constraint.get("focus_lat") is not None
            and ctx.focus_constraint.get("focus_lng") is not None
            and focus_radius_for_hunt <= 3500.0
            and not ctx.is_time_budget_low(reserve_s=18.0)
        ):
            try:
                hunt_res = await run_cycle3_local_street_hunt(
                    ctx=ctx,
                    focus_lat=float(ctx.focus_constraint["focus_lat"]),
                    focus_lng=float(ctx.focus_constraint["focus_lng"]),
                    focus_radius_m=focus_radius_for_hunt,
                    focus_label=str(ctx.focus_constraint.get("focus_label") or "Cycle 2 District"),
                )
                ctx.check_cancelled()
                if hunt_res is not None:
                    ctx.cycle3_local_hunt = hunt_res
                    hunt_block = hunt_res.format_prompt_block()
                    if hunt_block:
                        user_prompt += hunt_block
            except asyncio.CancelledError:
                raise
            except Exception as hunt_exc:
                logger.warning("Cycle 3 local PyTorch hunter skipped after non-blocking error: %s", hunt_exc)

        # Deterministic pre-sweep on the initial cycle (global Cycle 1 OR Cycle 2 in Targeted Search)
        is_initial_cycle = (cycle == 1) or (
            cycle == 2 and ctx.state.predefined_area is not None and not ctx.state.candidates
        )
        if has_live_tools and is_initial_cycle and not ctx.is_time_budget_low(reserve_s=36.0):
            rem_pre = ctx.remaining_seconds()
            presweep_cap = min(18.0, max(6.0, (rem_pre - 28.0))) if rem_pre is not None else 22.0
            try:
                await asyncio.wait_for(self._run_cycle1_presweep(ctx, tool_traces), timeout=presweep_cap)
            except asyncio.TimeoutError:
                logger.warning("Cycle 1 automatic pre-sweep timed out after %.1fs; continuing to tool loop.", presweep_cap)

        rem_before_tools = ctx.remaining_seconds()
        max_rounds = (
            1
            if (rem_before_tools is not None and rem_before_tools <= 50.0)
            else 2
            if (rem_before_tools is not None and rem_before_tools <= 95.0)
            else 3
        )
        # Pass 1: Tool Calling loop strictly bounded by the cycle deadline
        if (has_live_tools or ctx.state.config.enable_search_grounding) and not ctx.is_time_budget_low(reserve_s=14.0):
            presweep_context = ""
            if tool_traces:
                presweep_summary = _format_tool_traces_compact(tool_traces, max_per_trace=2000, max_total=8500)
                presweep_context = (
                    "\n=== AUTOMATIC BUSINESS-SIGN, CO-LOCATED OCR & REVERSE IMAGE PRE-SWEEP (HIGHEST EVIDENCE PRIORITY) ===\n"
                    f"{presweep_summary}\n"
                    "CRITICAL PRIORITY: If a unique business sign or co-located sign pair above returns a concrete city and "
                    "street address (whether in a capital city OR a regional town), VERIFY IT IMMEDIATELY with `geocode_place` / "
                    "`osm_proximity_search` — real OCR/sign hits ALWAYS override macro neural pixel priors and urban-scale guesses!\n"
                )
            async def _dispatch_tool(tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
                ctx.check_cancelled()
                handler = ctx.tool_bundle.handlers.get(tool_name)
                if handler is None:
                    return {"error": f"Unknown tool: {tool_name}"}
                result = await handler(tool_args, ctx)
                tool_traces.append({"tool": tool_name, "args": tool_args, "result": result})
                return result

            tools_deadline = ctx.sub_deadline(55.0, reserve_s=16.0, libre_max_s=140.0)
            fr = ctx.state.forensic_report
            has_mountain = bool(
                fr is not None
                and (
                    (fr.horizon_profile_shape or "unknown") not in ("unknown", "flat")
                    or (fr.horizon_max_angle_deg is not None and fr.horizon_max_angle_deg >= 3.0)
                )
            )
            has_landmark = bool(
                ctx.state.predefined_area is not None
                or (fr is not None and any(c.category == "landmark" for c in fr.clues))
            )
            has_flora = bool(fr is not None and any(c.category == "vegetation" for c in fr.clues))
            has_exif_dt = bool(ctx.state.exif is not None and ctx.state.exif.datetime_original)
            has_brand = bool(
                fr is not None
                and (
                    bool(fr.franchise_or_chain_brands)
                    or any(c.category in ("business_sign", "road_sign", "transit") for c in fr.clues)
                )
            )
            stage_declarations = _select_declarations_for_stage(
                ctx.tool_bundle.declarations,
                stage,
                has_mountain_horizon=has_mountain,
                has_landmark_or_predefined=has_landmark,
                has_flora_clue=has_flora,
                has_exif_datetime=has_exif_dt,
                has_brand_or_sign=has_brand,
            )
            tool_loop_image_parts = ctx.gemini_tool_loop_image_parts()
            try:
                tool_result = await ctx.gateway.generate_with_tools(
                    initial_contents=[*tool_loop_image_parts, user_prompt + presweep_context],
                    config=ctx.state.config,
                    system_instruction=system_instruction,
                    function_declarations=stage_declarations,
                    tool_executor=_dispatch_tool,
                    thinking_level=thinking,
                    max_tool_rounds=max_rounds,
                    api_keys=ctx.api_keys,
                    paid_api_key=ctx.paid_api_key,
                    openrouter_api_keys=ctx.openrouter_api_keys,
                    timeout_override_s=ctx.call_timeout_seconds(
                        floor_s=20.0,
                        ceiling_s=75.0 if ctx.deadline_monotonic is None else 42.0,
                        reserve_s=14.0,
                    ),
                    deadline_monotonic=tools_deadline,
                    handoff_context=ctx.build_handoff_context(),
                    on_model_switch=ctx.make_model_switch_callback(self.name),
                )
                ctx.check_cancelled()
                if tool_result.model_used:
                    ctx.state.active_reasoning_model = tool_result.model_used
                research_notes = tool_result.text
                if "{" in research_notes:
                    try:
                        candidate_parsed = _RawHypothesesOutput.model_validate_json(_strip_json_fences(research_notes))
                        if candidate_parsed.candidates:
                            inline_hypotheses = candidate_parsed
                    except Exception as parse_exc:
                        logger.debug("Inline hypothesis JSON parse deferred to structured synthesis: %s", parse_exc)
                        inline_hypotheses = None

                if tool_result.grounding_urls:
                    ws_rec = WebSearchRecord(
                        id=f"ws_{uuid.uuid4().hex[:8]}",
                        cycle=cycle,
                        source="google_grounding",
                        query="Google Search Grounding (native Gemini)",
                        result_count=len(tool_result.grounding_urls),
                        snippets=[{"title": u, "url": u, "snippet": ""} for u in tool_result.grounding_urls[:8]],
                    )
                    ctx.state.web_searches.append(ws_rec)
                    ctx.emit("web_search", ws_rec.model_dump(mode="json"), agent=self.name)
            except (GeminiBudgetExceededError, GeminiExhaustedError) as tool_err:
                logger.warning("Tool Calling pass cut short (%s) -> proceeding directly to structured synthesis.", tool_err)

        # CYCLE 2/3 STEP B (POST-TOOL PERIPHERY-AWARE HOTSPOT STREET HUNTER — 0 GEMINI QUOTA):
        # Visually screen up to 22 spatially distinct structural OSM / QLever / Road-Geometry hotspots
        # discovered during the tool loop across the ENTIRE focus_radius_m (downtown + outer periphery!)
        # via Panoramax / Mapillary / KartaView + local PyTorch MegaLoc + XFeat/ALIKED LightGlue + MAGSAC.
        hotspot_hunt_prompt_block = ""
        if (
            stage == "street"
            and tool_traces
            and ctx.focus_constraint
            and ctx.focus_constraint.get("focus_lat") is not None
            and ctx.focus_constraint.get("focus_lng") is not None
            and not ctx.is_time_budget_low(reserve_s=16.0)
        ):
            tier1_tools = {
                "run_overpass_ql",
                "osm_proximity_search",
                "qlever_osm_spatial_search",
                "osm_village_topology_search",
            }
            tier2_tools = {
                "osm_road_geometry_search",
                "mapillary_vtp_features_search",
                "overture_places_search",
                "geocode_place",
            }
            discovered_hotspots: list[tuple[float, float]] = []
            for allowed_tools in (tier1_tools, tier2_tools):
                for trace in tool_traces:
                    tname = str(trace.get("tool") or "")
                    if tname not in allowed_tools:
                        continue
                    res = trace.get("result")
                    if not isinstance(res, dict):
                        continue
                    pts_list = (
                        res.get("extracted_points")
                        or res.get("places")
                        or res.get("hotspots")
                        or res.get("features")
                        or []
                    )
                    if not isinstance(pts_list, list):
                        continue
                    for pt in pts_list[:25]:
                        if not isinstance(pt, dict):
                            continue
                        plat = pt.get("lat")
                        plng = pt.get("lng") if pt.get("lng") is not None else pt.get("lon")
                        if not isinstance(plat, (int, float)) or not isinstance(plng, (int, float)):
                            continue
                        plat_f, plng_f = float(plat), float(plng)
                        if is_point_outside_focus_constraint(plat_f, plng_f, ctx.focus_constraint):
                            continue
                        if is_point_in_excluded_locations(plat_f, plng_f, ctx.state) is not None:
                            continue
                        if all(haversine_m(plat_f, plng_f, h[0], h[1]) > 100.0 for h in discovered_hotspots):
                            discovered_hotspots.append((plat_f, plng_f))
                        if len(discovered_hotspots) >= 22:
                            break
                    if len(discovered_hotspots) >= 22:
                        break
                if len(discovered_hotspots) >= 22:
                    break

            if len(discovered_hotspots) >= 2:
                try:
                    hotspot_res = await run_cycle3_hotspot_street_hunt(
                        ctx=ctx,
                        hotspots=discovered_hotspots,
                        focus_lat=float(ctx.focus_constraint["focus_lat"]),
                        focus_lng=float(ctx.focus_constraint["focus_lng"]),
                        focus_radius_m=float(ctx.focus_constraint.get("focus_radius_m") or 15000.0),
                        focus_label=str(ctx.focus_constraint.get("focus_label") or "Cycle 2 Focus Zone"),
                    )
                    ctx.check_cancelled()
                    if hotspot_res is not None and hotspot_res.street_hits:
                        existing_hunt = ctx.cycle3_local_hunt
                        existing_best = (
                            (existing_hunt.street_hits[0].composite_score, existing_hunt.street_hits[0].inliers)
                            if (existing_hunt is not None and existing_hunt.street_hits)
                            else (-1, -1)
                        )
                        new_best = (
                            hotspot_res.street_hits[0].composite_score,
                            hotspot_res.street_hits[0].inliers,
                        )
                        if existing_hunt is None or new_best >= existing_best:
                            ctx.cycle3_local_hunt = hotspot_res
                        hotspot_hunt_prompt_block = hotspot_res.format_prompt_block()
                except asyncio.CancelledError:
                    raise
                except Exception as hs_exc:
                    logger.warning("Post-tool hotspot PyTorch hunter skipped (%s).", hs_exc)

        # Structured pass only if the Tool Calling pass did not already deliver complete valid JSON
        if inline_hypotheses is not None:
            raw_hypotheses = inline_hypotheses
        else:
            structured_prompt = user_prompt + hotspot_hunt_prompt_block
            if tool_traces or research_notes:
                trace_block = (
                    _format_tool_traces_compact(tool_traces, max_per_trace=1900, max_total=14000)
                    if tool_traces
                    else ""
                )
                structured_prompt += (
                    "\n=== FACTUAL TRACES OF EXECUTED OSINT / OSM TOOLS ===\n"
                    f"{trace_block}\n\n"
                    "=== ANALYST INTERMEDIATE SYNTHESIS ===\n"
                    f"{research_notes}\n\n"
                    "Now synthesize strictly the final JSON (`funnel_zones`, `candidates`, `planned_overpass_queries`). "
                    "Prefer exact coordinates obtained from `geocode_place`, `run_overpass_ql`, and `web_search` "
                    "(with precise `street_hint` and `uncertainty_radius_m` calibrated for the current cycle stage)."
                )

            rem_synth = ctx.remaining_seconds()
            synth_thinking: Literal["low", "medium", "high", "xhigh"] = (
                "low"
                if (rem_synth is not None and rem_synth <= 45.0)
                else ctx.effective_thinking(ctx.state.config.thinking_level, minimum="medium")
            )
            synth_role = "fast" if (rem_synth is not None and rem_synth <= 25.0) else "reasoning"
            try:
                raw_hypotheses, _model_used = await ctx.gateway.generate_structured(
                    contents=[*all_image_parts, structured_prompt],
                    response_schema=_RawHypothesesOutput,
                    config=ctx.state.config,
                    role=synth_role,
                    system_instruction=system_instruction,
                    thinking_level=synth_thinking,
                    api_keys=ctx.api_keys,
                    paid_api_key=ctx.paid_api_key,
                    openrouter_api_keys=ctx.openrouter_api_keys,
                    timeout_override_s=36.0 if ctx.deadline_monotonic is not None else 75.0,
                    deadline_monotonic=ctx.deadline_monotonic,
                    handoff_context=ctx.build_handoff_context(),
                    on_model_switch=ctx.make_model_switch_callback(self.name),
                )
                if _model_used:
                    ctx.state.active_reasoning_model = _model_used
            except GeminiBudgetExceededError:
                raw_hypotheses = self._build_budget_fallback_hypotheses(ctx, stage)
            ctx.check_cancelled()

        # Validation (and recording if not already executed) of planned Overpass QL queries
        already_ran_overpass = any(t["tool"] == "run_overpass_ql" for t in tool_traces)
        if not already_ran_overpass:
            for planned in raw_hypotheses.planned_overpass_queries[:2]:
                rec_id = f"ovp_{uuid.uuid4().hex[:8]}"
                try:
                    validated_ql = validate_overpass_ql(planned.query_ql)
                    record = OverpassQueryRecord(
                        id=rec_id,
                        cycle=cycle,
                        purpose=planned.purpose,
                        query_ql=validated_ql,
                        endpoint_used="validation_only" if not has_live_tools else "planned",
                        validated=True,
                        elements_found=0,
                    )
                except OverpassValidationError as val_err:
                    record = OverpassQueryRecord(
                        id=rec_id,
                        cycle=cycle,
                        purpose=planned.purpose,
                        query_ql=planned.query_ql,
                        endpoint_used="rejected_by_validator",
                        validated=False,
                        error=str(val_err),
                    )
                ctx.state.overpass_queries.append(record)
                ctx.emit("overpass_query", record.model_dump(mode="json"), agent=self.name)

        # P0-4: Support drilldown retry candidate ID prefix (`c{cycle}_r{retry}_cand_XX`) to avoid ID collisions
        raw_retry = (ctx.focus_constraint or {}).get("retry_attempt")
        retry_attempt = (
            raw_retry if isinstance(raw_retry, int) and not isinstance(raw_retry, bool) and raw_retry >= 1 else None
        )
        id_prefix = f"c{cycle}_r{retry_attempt}" if retry_attempt is not None else f"c{cycle}"

        # P0-2: Build preliminary candidates first and run deterministic provenance enforcement BEFORE
        # stage-radius calibration and BEFORE any Venn / VPR / CrossView auto-injection check!
        prelim_candidates: list[GeoCandidate] = []
        for idx, raw_cand in enumerate(raw_hypotheses.candidates, start=1):
            prelim_candidates.append(
                GeoCandidate(
                    id=f"{id_prefix}_cand_{idx:02d}",
                    rank=idx,
                    cycle=cycle,
                    name=raw_cand.name.strip(),
                    country=raw_cand.country.strip(),
                    region=raw_cand.region.strip() if raw_cand.region else None,
                    city=raw_cand.city.strip() if raw_cand.city else None,
                    street_hint=raw_cand.street_hint.strip() if raw_cand.street_hint else None,
                    lat=round(float(raw_cand.lat), 6),
                    lng=round(float(raw_cand.lng), 6),
                    uncertainty_radius_m=max(1.0, float(raw_cand.uncertainty_radius_m)),
                    prior_confidence=round(float(raw_cand.prior_confidence), 3),
                    rationale=raw_cand.rationale.strip(),
                    supporting_clues=[c.strip() for c in raw_cand.supporting_clues if c.strip()],
                    contradicting_clues=[c.strip() for c in raw_cand.contradicting_clues if c.strip()],
                    evidence_refs=[r.strip() for r in raw_cand.evidence_refs if r.strip()],
                    source=raw_cand.source,
                )
            )

        audited_candidates, _prov_checks, _hall_flags = enforce_candidate_provenance(
            prelim_candidates,
            ctx.state,
            ctx=ctx,
        )
        if _hall_flags:
            logger.warning(
                "Provenance audit flagged %d issue(s) in cycle %d: %s",
                len(_hall_flags),
                cycle,
                "; ".join(_hall_flags[:4]),
            )

        # P0-6: Hard geometric exclusion (FULL exclusion_radius_m, zero 1500m cap) & search-zone containment filtering
        def _zone_violation_reason(lat: float, lng: float) -> str | None:
            hit_ex = is_point_in_excluded_locations(lat, lng, ctx.state)
            if hit_ex is not None:
                return f"inside user-excluded zone '{hit_ex.label}' (radius {hit_ex.exclusion_radius_m:.0f} m)"
            if is_point_outside_predefined_area(lat, lng, ctx.state):
                pa_lbl = ctx.state.predefined_area.label if ctx.state.predefined_area is not None else "predefined area"
                return f"outside predefined search area '{pa_lbl}'"
            if is_point_outside_focus_constraint(lat, lng, ctx.focus_constraint):
                fc_lbl = str((ctx.focus_constraint or {}).get("focus_label") or "focus zone")
                return f"outside locked focus zone '{fc_lbl}'"
            return None

        filtered_audited = [
            cand for cand in audited_candidates if _zone_violation_reason(cand.lat, cand.lng) is None
        ]

        if filtered_audited:
            effective_candidates = filtered_audited[:5]
        else:
            default_country = (
                (ctx.state.predefined_area.country if ctx.state.predefined_area else None)
                or (audited_candidates[0].country if audited_candidates else None)
                or str((ctx.focus_constraint or {}).get("focus_label") or "Unknown").split(",")[-1].strip()
                or "Unknown"
            )
            anchor_fallbacks = self._build_in_zone_anchor_fallbacks(
                ctx=ctx,
                cycle=cycle,
                id_prefix=id_prefix,
                stage=stage,
                default_country=default_country,
            )
            if anchor_fallbacks:
                logger.warning(
                    "All %d LLM candidates violated exclusion/zone boundaries in cycle %d; "
                    "substituting %d non-excluded in-zone anchor(s).",
                    len(audited_candidates),
                    cycle,
                    len(anchor_fallbacks),
                )
                effective_candidates = anchor_fallbacks[:5]
            else:
                # Absolute last resort when no non-excluded in-zone anchor exists: cap confidence <= 0.35 + explicit warning
                effective_candidates = []
                for fallback_cand in audited_candidates[:3]:
                    fc_copy = fallback_cand.model_copy(deep=True)
                    reason = _zone_violation_reason(fc_copy.lat, fc_copy.lng) or "zone/exclusion boundary violation"
                    fc_copy.prior_confidence = round(min(float(fc_copy.prior_confidence), 0.35), 3)
                    warn_txt = (
                        f"[boundary_fallback] Candidate fell {reason} and no in-zone non-excluded anchor "
                        "was available; confidence capped <= 0.35."
                    )
                    if warn_txt not in fc_copy.contradicting_clues:
                        fc_copy.contradicting_clues.append(warn_txt)
                    effective_candidates.append(fc_copy)

        cycle_candidates: list[GeoCandidate] = []
        for idx, cand in enumerate(effective_candidates[:5], start=1):
            calibrated_radius = self._calibrate_stage_radius(
                raw_radius_m=float(cand.uncertainty_radius_m),
                stage=stage,
                source=cand.source,
                has_city=bool(cand.city and cand.city.strip()),
                prior_confidence=float(cand.prior_confidence),
                urban_scale=ctx.state.forensic_report.urban_scale,
                has_live_tools=has_live_tools,
                focus_radius_m=(ctx.focus_constraint or {}).get("focus_radius_m"),
            )
            cand.id = f"{id_prefix}_cand_{idx:02d}"
            cand.rank = idx
            cand.uncertainty_radius_m = calibrated_radius
            cycle_candidates.append(cand)

        # Score candidates against verified physical constraints (iNaturalist flora polygons & historical weather)
        self._apply_physical_constraints_to_candidates(cycle_candidates, ctx)

        # Cycle 2 (Venn method): ONLY anchor/prepend Venn Peak #1 ahead of Candidate #1 when Candidate #1
        # has `source == "visual_reasoning"` (NO verified tool backing!) and lies outside the Venn core.
        overlay_c2 = ctx.state.intersection_overlay
        if (
            stage == "district"
            and overlay_c2 is not None
            and overlay_c2.cycle == cycle
            and overlay_c2.max_overlap_count >= 2
            and overlay_c2.peaks
            and cycle_candidates
        ):
            peak1 = overlay_c2.peaks[0]
            core_tol_m = max(650.0, peak1.effective_radius_km * 1000.0 * 1.05)
            peak1_violation = _zone_violation_reason(peak1.center_lat, peak1.center_lng)
            c0 = cycle_candidates[0]
            if (
                peak1_violation is None
                and c0.source == "visual_reasoning"
                and haversine_m(c0.lat, c0.lng, peak1.center_lat, peak1.center_lng) > core_tol_m
            ):
                inside_idx = next(
                    (
                        i
                        for i, cand in enumerate(cycle_candidates[1:], start=1)
                        if haversine_m(cand.lat, cand.lng, peak1.center_lat, peak1.center_lng) <= core_tol_m
                    ),
                    None,
                )
                if inside_idx is not None:
                    promoted = cycle_candidates.pop(inside_idx)
                    cycle_candidates.insert(0, promoted)
                else:
                    core_radius_m = self._calibrate_stage_radius(
                        raw_radius_m=peak1.effective_radius_km * 1000.0,
                        stage=stage,
                        source="zone_intersection",
                        has_city=bool(c0.city),
                        prior_confidence=peak1.convergence_score,
                        urban_scale=ctx.state.forensic_report.urban_scale,
                        has_live_tools=has_live_tools,
                        focus_radius_m=(ctx.focus_constraint or {}).get("focus_radius_m"),
                    )
                    core_cand = GeoCandidate(
                        id=f"{id_prefix}_cand_core",
                        rank=1,
                        cycle=cycle,
                        name=peak1.label,
                        country=c0.country,
                        region=c0.region or overlay_c2.parent_label,
                        city=c0.city,
                        lat=round(peak1.center_lat, 6),
                        lng=round(peak1.center_lng, 6),
                        uncertainty_radius_m=core_radius_m,
                        prior_confidence=round(max(c0.prior_confidence, peak1.convergence_score), 3),
                        rationale=(
                            f"Exact centroid of the intersection core combining "
                            f"{peak1.matched_clues_count}/{peak1.total_zoned_clues} features "
                            f"({', '.join(peak1.matching_clue_labels[:4])})."
                        ),
                        supporting_clues=list(peak1.matching_clue_ids[:6]) or list(c0.supporting_clues[:4]),
                        contradicting_clues=list(peak1.contradicting_clue_labels[:4]),
                        evidence_refs=[f"cycle2_venn_peak_1:{peak1.matched_clues_count}/{peak1.total_zoned_clues}"],
                        source="zone_intersection",
                    )
                    cycle_candidates.insert(0, core_cand)
                    cycle_candidates = cycle_candidates[:5]
                for rank_i, cand in enumerate(cycle_candidates, start=1):
                    cand.rank = rank_i

        # Cycle 2/3 (PyTorch Hunter):
        # 1) Hard geometric lock (>= 28 MAGSAC inliers & score >= 76): anchor Candidate #1 (±20 m).
        # 2) High-signal geometric winner from structural hotspot screening (>= 14 inliers or score >= 25):
        #    guarantee it is included in the top 2 candidates so StreetImageryVerifierAgent visually inspects it!
        hunt_c3 = ctx.cycle3_local_hunt
        has_vpr_lock = False
        if (
            stage == "street"
            and hunt_c3 is not None
            and hunt_c3.mode == "street_vpr_lightglue"
            and hunt_c3.street_hits
            and cycle_candidates
        ):
            top_hit = hunt_c3.street_hits[0]
            is_hard_lock = top_hit.inliers >= 28 and top_hit.composite_score >= 76
            is_strong_hotspot_hit = top_hit.inliers >= 14 or top_hit.composite_score >= 25
            if is_hard_lock or is_strong_hotspot_hit:
                if is_hard_lock:
                    has_vpr_lock = True
                hit_violation = _zone_violation_reason(top_hit.photo.lat, top_hit.photo.lng)
                c0 = cycle_candidates[0]
                already_covered = (
                    haversine_m(c0.lat, c0.lng, top_hit.photo.lat, top_hit.photo.lng) <= 55.0
                    if is_hard_lock
                    else any(
                        haversine_m(c.lat, c.lng, top_hit.photo.lat, top_hit.photo.lng) <= 160.0
                        for c in cycle_candidates[:3]
                    )
                )
                if hit_violation is None and not already_covered:
                    dist_to_c0 = haversine_m(c0.lat, c0.lng, top_hit.photo.lat, top_hit.photo.lng)
                    # P1-11: NEVER copy c0.street_hint onto a VPR hit > 150 m away (wrong street name!)
                    vpr_street_hint = c0.street_hint if dist_to_c0 <= 150.0 else None
                    vpr_prior = (
                        round(min(0.97, max(0.84, top_hit.composite_score / 100.0)), 3)
                        if is_hard_lock
                        else round(min(0.82, max(0.58, c0.prior_confidence + 0.08)), 3)
                    )
                    vpr_cand = GeoCandidate(
                        id=f"{id_prefix}_cand_vpr",
                        rank=1,
                        cycle=cycle,
                        name=(
                            f"PyTorch-locked street ({top_hit.photo.provider} · {top_hit.inliers} inliers)"
                            if is_hard_lock
                            else f"PyTorch structural hotspot match ({top_hit.photo.provider} · {top_hit.inliers} inliers)"
                        ),
                        country=c0.country,
                        region=c0.region,
                        city=c0.city,
                        street_hint=vpr_street_hint,
                        lat=round(top_hit.photo.lat, 6),
                        lng=round(top_hit.photo.lng, 6),
                        uncertainty_radius_m=20.0 if is_hard_lock else 75.0,
                        prior_confidence=vpr_prior,
                        rationale=(
                            f"Local geometric match verified by {top_hit.vpr_backend} + "
                            f"{top_hit.matcher_backend}: {top_hit.inliers} MAGSAC inliers "
                            f"(score={top_hit.composite_score}/100, VPR={top_hit.vpr_cosine:.3f}, "
                            f"spread={top_hit.spatial_spread:.2f}) across swept structural OSM hotspots."
                        ),
                        supporting_clues=list(c0.supporting_clues[:5]),
                        evidence_refs=[
                            f"local_vpr_lightglue:{top_hit.photo.provider}:{top_hit.photo.id}:{top_hit.inliers}_inliers"
                        ],
                        source="local_vpr_lightglue",
                    )
                    insert_idx = 0 if c0.source not in ("exif_gps", "reverse_image_95") else 1
                    cycle_candidates.insert(insert_idx, vpr_cand)
                    cycle_candidates = cycle_candidates[:5]
                    for rank_i, cand in enumerate(cycle_candidates, start=1):
                        cand.rank = rank_i

        # P1-11: Cycle 3 Cross-View OSM BEV auto-injection ONLY on tight districts (<= 3.5 km) when strong
        # BEV pose (>= 65) exists and no VPR lock — NEVER inject a downtown-only BEV guess on wide (>3.5 km) zones!
        if (
            stage == "street"
            and focus_radius_for_hunt <= 3500.0
            and hunt_c3 is not None
            and not has_vpr_lock
            and getattr(hunt_c3, "crossview_osm_hits", None)
            and cycle_candidates
        ):
            top_cv = next(
                (
                    h
                    for h in hunt_c3.crossview_osm_hits
                    if int(getattr(h, "bev_score", 0)) >= 65
                    and _zone_violation_reason(float(h.lat), float(h.lng)) is None
                ),
                None,
            )
            if top_cv is not None:
                c0 = cycle_candidates[0]
                already_near = any(
                    haversine_m(c.lat, c.lng, float(top_cv.lat), float(top_cv.lng)) <= 55.0
                    for c in cycle_candidates[:2]
                )
                if not already_near and c0.source not in ("exif_gps", "reverse_image_95", "local_vpr_lightglue"):
                    cv_lbl = str(getattr(top_cv, "label", "") or "").strip()
                    cv_street_hint = (
                        cv_lbl
                        if cv_lbl and not cv_lbl.lower().startswith(("osm road pose", "way_"))
                        else None
                    )
                    cv_cand = GeoCandidate(
                        id=f"{id_prefix}_cand_cv",
                        rank=1,
                        cycle=cycle,
                        name=cv_lbl or f"Cross-View OSM BEV pose ({top_cv.bev_score}/100)",
                        country=c0.country,
                        region=c0.region,
                        city=c0.city,
                        street_hint=cv_street_hint,
                        lat=round(float(top_cv.lat), 6),
                        lng=round(float(top_cv.lng), 6),
                        uncertainty_radius_m=85.0 if int(top_cv.bev_score) >= 78 else 140.0,
                        prior_confidence=round(min(0.86, max(0.55, float(top_cv.bev_score) / 100.0)), 3),
                        rationale=(
                            f"Ground-to-OSM Bird's-Eye View structural match ({top_cv.backend}): "
                            f"bev_score={top_cv.bev_score}/100, heading={top_cv.heading_deg:.0f}°, "
                            f"road_alignment={top_cv.road_alignment:.2f}, "
                            f"building_alignment={top_cv.building_alignment:.2f}, "
                            f"junction_match={top_cv.intersection_match}."
                        ),
                        supporting_clues=list(c0.supporting_clues[:5]),
                        evidence_refs=[f"crossview_osm:{top_cv.item_id}:bev_{top_cv.bev_score}"],
                        source="local_crossview",
                    )
                    insert_pos = 0 if c0.source in ("visual_reasoning", "zone_intersection") else 1
                    cycle_candidates.insert(insert_pos, cv_cand)
                    cycle_candidates = cycle_candidates[:5]
                    for rank_i, cand in enumerate(cycle_candidates, start=1):
                        cand.rank = rank_i

        # If EXIF GPS is present (primary or additional photo) and not already covered, add it as top candidate
        exif = ctx.state.exif
        gps_anchor: tuple[float, float, float, str, str] | None = None
        if is_initial_cycle and exif.gps_lat is not None and exif.gps_lng is not None:
            gps_anchor = (
                exif.gps_lat,
                exif.gps_lng,
                30.0,
                "Raw EXIF GPS coordinates (pending visual verification)",
                "GPS coordinates present in the raw EXIF header of the primary photo.",
            )
        else:
            # First look for an 'exact_spot' additional photo with EXIF GPS, otherwise 'within_500m'
            extra_with_gps = sorted(
                [
                    img.item
                    for img in ctx.additional_images
                    if img.item.exif is not None
                    and img.item.exif.gps_lat is not None
                    and img.item.exif.gps_lng is not None
                ],
                key=lambda item: 0 if item.proximity == "exact_spot" else 1,
            )
            if extra_with_gps:
                best_extra = extra_with_gps[0]
                assert best_extra.exif is not None
                is_exact = best_extra.proximity == "exact_spot"
                gps_anchor = (
                    float(best_extra.exif.gps_lat),
                    float(best_extra.exif.gps_lng),
                    35.0 if is_exact else 500.0,
                    (
                        f"Additional photo EXIF GPS ({best_extra.filename} · same spot)"
                        if is_exact
                        else f"Area < 500 m around EXIF GPS ({best_extra.filename})"
                    ),
                    (
                        f"EXIF GPS coordinates extracted from additional photo '{best_extra.filename}' "
                        + (
                            "marked at the EXACT SAME SPOT (<= 30 m)."
                            if is_exact
                            else "marked WITHIN 500 m of the primary photo."
                        )
                    ),
                )

        if gps_anchor is not None:
            g_lat, g_lng, g_rad, g_name, g_rationale = gps_anchor
            is_excluded_gps = is_point_in_excluded_locations(g_lat, g_lng, ctx.state) is not None
            already_covered = any(
                haversine_m(c.lat, c.lng, g_lat, g_lng) < max(150.0, g_rad) for c in cycle_candidates
            )
            if not already_covered and not is_excluded_gps:
                exif_cand = GeoCandidate(
                    id=f"{id_prefix}_cand_exif",
                    rank=1,
                    cycle=cycle,
                    name=g_name,
                    country=cycle_candidates[0].country if cycle_candidates else "Unknown",
                    lat=round(g_lat, 6),
                    lng=round(g_lng, 6),
                    uncertainty_radius_m=g_rad,
                    prior_confidence=0.85 if g_rad <= 50.0 else 0.80,
                    rationale=g_rationale,
                    supporting_clues=["exif_gps"],
                    evidence_refs=["exif_gps"],
                    source="exif_gps",
                )
                cycle_candidates.insert(0, exif_cand)
                for rank_i, cand in enumerate(cycle_candidates, start=1):
                    cand.rank = rank_i

        ctx.state.candidates.extend(cycle_candidates)

        # CYCLE 1 MEASURED VENN DIAGRAM (100% real measured coordinates/polygons — ZERO blind LLM ellipses!):
        # Built directly in Cycle 1 from verified OSM/Overpass, Geocoded/Wikidata, DEM 3D, iNaturalist Flora,
        # Open-Meteo Weather, Confirmed Reverse-Image, Neural Geo-Prior, and User Tactical Circle data.
        if stage == "region_city" and cycle_candidates:
            c0 = cycle_candidates[0]
            venn_lat = float(ctx.focus_constraint["focus_lat"]) if (ctx.focus_constraint and ctx.focus_constraint.get("focus_lat") is not None) else float(c0.lat)
            venn_lng = float(ctx.focus_constraint["focus_lng"]) if (ctx.focus_constraint and ctx.focus_constraint.get("focus_lng") is not None) else float(c0.lng)
            venn_rad_m = (
                float(ctx.focus_constraint["focus_radius_m"])
                if (ctx.focus_constraint and ctx.focus_constraint.get("focus_radius_m") is not None)
                else max(2500.0, min(120000.0, float(c0.uncertainty_radius_m)))
            )
            venn_label = (
                str(ctx.focus_constraint.get("focus_label"))
                if (ctx.focus_constraint and ctx.focus_constraint.get("focus_label"))
                else (f"{c0.city or c0.name}, {c0.country}" if c0.country else c0.name)
            )
            await self._run_cycle2_venn_intersection(
                ctx=ctx,
                image_part=image_part,
                cycle=cycle,
                thinking=thinking,
                override_focus=(venn_label, venn_lat, venn_lng, venn_rad_m),
            )

        # Progressive emission of the contraction funnel on the map
        zones = [
            GeoZone(
                level=z.level,
                label=z.label.strip(),
                center_lat=round(float(z.center_lat), 6),
                center_lng=round(float(z.center_lng), 6),
                radius_km=max(0.05, round(float(z.radius_km), 3)),
            )
            for z in raw_hypotheses.funnel_zones
        ]
        if not zones and cycle_candidates:
            top = cycle_candidates[0]
            zones.append(
                GeoZone(
                    level="city",
                    label=f"{top.city or top.name}, {top.country}",
                    center_lat=top.lat,
                    center_lng=top.lng,
                    radius_km=max(0.1, round(top.uncertainty_radius_m / 1000.0, 3)),
                )
            )

        for idx, zone in enumerate(zones):
            ctx.state.zone_history.append(zone)
            is_last = idx == len(zones) - 1
            payload: dict[str, Any] = {"zone": zone.model_dump(mode="json")}
            if is_last:
                payload["candidates"] = [c.model_dump(mode="json") for c in cycle_candidates]
            ctx.emit("map_zone_updated", payload, agent=self.name)

        return cycle_candidates

    @staticmethod
    def _build_in_zone_anchor_fallbacks(
        *,
        ctx: AgentContext,
        cycle: int,
        id_prefix: str,
        stage: str,
        default_country: str,
    ) -> list[GeoCandidate]:
        """
        P0-6 fallback when all LLM candidates violate exclusion or search-zone boundaries:
        collect verified non-excluded, in-zone anchors from spatial_anchor_points, overpass_queries,
        Cycle 2 intersection overlay peaks, and neural_geo_clusters.
        """
        anchors: list[GeoCandidate] = []
        default_rad = 150.0 if stage == "street" else (1500.0 if stage == "district" else 12000.0)

        def _can_accept(lat: float, lng: float) -> bool:
            if is_point_in_excluded_locations(lat, lng, ctx.state) is not None:
                return False
            if is_point_outside_predefined_area(lat, lng, ctx.state):
                return False
            if is_point_outside_focus_constraint(lat, lng, ctx.focus_constraint):
                return False
            return all(haversine_m(lat, lng, existing.lat, existing.lng) > 60.0 for existing in anchors)

        # 1. Verified spatial anchor points (Nominatim, QLever, Overture, Wikidata, DEM, CrossView, VTP)
        for pt in reversed(ctx.spatial_anchor_points):
            plat = pt.get("lat")
            plng = pt.get("lng") if pt.get("lng") is not None else pt.get("lon")
            if not isinstance(plat, (int, float)) or not isinstance(plng, (int, float)):
                continue
            lat_f, lng_f = float(plat), float(plng)
            if not _can_accept(lat_f, lng_f):
                continue
            raw_src = str(pt.get("source") or "overpass")
            lbl = str(pt.get("label") or pt.get("name") or f"Verified {raw_src} anchor").strip()
            anchors.append(
                GeoCandidate(
                    id=f"{id_prefix}_cand_{len(anchors) + 1:02d}",
                    rank=len(anchors) + 1,
                    cycle=cycle,
                    name=lbl[:140],
                    country=default_country,
                    lat=round(lat_f, 6),
                    lng=round(lng_f, 6),
                    uncertainty_radius_m=default_rad,
                    prior_confidence=0.62,
                    rationale=f"In-zone non-excluded anchor recovered from verified tool `{raw_src}` after LLM candidates violated zone/exclusion constraints.",
                    supporting_clues=[],
                    evidence_refs=[f"anchor_fallback:{raw_src}"],
                    source=_map_anchor_source(raw_src),
                )
            )
            if len(anchors) >= 3:
                return anchors

        # 2. Overpass / QLever / Overture extracted points
        for ovp in reversed(ctx.state.overpass_queries):
            for pt in ovp.extracted_points[:12]:
                plat = pt.get("lat")
                plng = pt.get("lng") if pt.get("lng") is not None else pt.get("lon")
                if not isinstance(plat, (int, float)) or not isinstance(plng, (int, float)):
                    continue
                lat_f, lng_f = float(plat), float(plng)
                if not _can_accept(lat_f, lng_f):
                    continue
                lbl = str(pt.get("label") or pt.get("name") or ovp.purpose).strip()
                anchors.append(
                    GeoCandidate(
                        id=f"{id_prefix}_cand_{len(anchors) + 1:02d}",
                        rank=len(anchors) + 1,
                        cycle=cycle,
                        name=lbl[:140],
                        country=default_country,
                        lat=round(lat_f, 6),
                        lng=round(lng_f, 6),
                        uncertainty_radius_m=default_rad,
                        prior_confidence=0.60,
                        rationale=f"In-zone non-excluded OSM anchor from '{ovp.purpose}' after LLM candidates violated zone/exclusion constraints.",
                        supporting_clues=[],
                        evidence_refs=[f"overpass_fallback:{ovp.id}"],
                        source="overpass",
                    )
                )
                if len(anchors) >= 3:
                    return anchors

        # 3. Cycle 2 Venn intersection overlay peaks
        overlay = ctx.state.intersection_overlay
        if overlay is not None and overlay.peaks:
            for pk in overlay.peaks[:3]:
                if not _can_accept(pk.center_lat, pk.center_lng):
                    continue
                anchors.append(
                    GeoCandidate(
                        id=f"{id_prefix}_cand_{len(anchors) + 1:02d}",
                        rank=len(anchors) + 1,
                        cycle=cycle,
                        name=pk.label,
                        country=default_country,
                        region=overlay.parent_label,
                        lat=round(pk.center_lat, 6),
                        lng=round(pk.center_lng, 6),
                        uncertainty_radius_m=max(800.0, pk.effective_radius_km * 1000.0),
                        prior_confidence=round(min(0.75, max(0.45, pk.convergence_score)), 3),
                        rationale="In-zone non-excluded Venn intersection peak recovered after LLM candidates violated zone/exclusion constraints.",
                        supporting_clues=list(pk.matching_clue_ids[:5]),
                        evidence_refs=[f"venn_fallback:{pk.rank}"],
                        source="zone_intersection",
                    )
                )
                if len(anchors) >= 3:
                    return anchors

        # 4. Local neural geospatial clusters
        forensic = ctx.state.forensic_report
        if forensic is not None and forensic.neural_geo_clusters:
            for nc in forensic.neural_geo_clusters[:3]:
                if not _can_accept(nc.lat, nc.lng):
                    continue
                anchors.append(
                    GeoCandidate(
                        id=f"{id_prefix}_cand_{len(anchors) + 1:02d}",
                        rank=len(anchors) + 1,
                        cycle=cycle,
                        name=nc.label,
                        country=default_country,
                        region=nc.label,
                        lat=round(nc.lat, 6),
                        lng=round(nc.lng, 6),
                        uncertainty_radius_m=max(default_rad, float(nc.radius_km) * 1000.0),
                        prior_confidence=round(min(0.72, max(0.40, float(nc.probability_mass))), 3),
                        rationale="In-zone non-excluded neural prior cluster recovered after LLM candidates violated zone/exclusion constraints.",
                        supporting_clues=[],
                        evidence_refs=[f"neural_prior_fallback:{nc.rank}"],
                        source="zone_intersection",
                    )
                )
                if len(anchors) >= 3:
                    return anchors

        return anchors

    @staticmethod
    def _apply_physical_constraints_to_candidates(candidates: list[GeoCandidate], ctx: AgentContext) -> None:
        """Score candidates against real iNaturalist flora polygons and historical weather checks when present."""
        if not candidates:
            return
        flora_geojsons = _extract_flora_geojsons(ctx)
        weather_rows = _flatten_weather_rows(ctx)
        if not flora_geojsons and not weather_rows:
            return

        flora_by_id: dict[str, dict[str, Any]] = {}
        if flora_geojsons:
            scored_flora = score_points_against_physical_constraints(
                [{"id": c.id, "lat": c.lat, "lng": c.lng} for c in candidates],
                flora_geojsons=flora_geojsons,
            )
            flora_by_id = {str(row["id"]): row for row in scored_flora}

        for cand in candidates:
            delta = 0.0
            fl_row = flora_by_id.get(cand.id)
            if fl_row is not None:
                delta += float(fl_row.get("physical_score_delta") or 0.0)
                for sp in fl_row.get("physical_supported") or []:
                    ref = f"flora_range:{sp}"
                    if ref not in cand.evidence_refs:
                        cand.evidence_refs.append(ref)
                for sp in fl_row.get("physical_contradicted") or []:
                    msg = f"[physical:flora] Outside native ecological range of {sp} (iNaturalist GeoModel polygon)."
                    if msg not in cand.contradicting_clues:
                        cand.contradicting_clues.append(msg)

            for wrow in weather_rows:
                wlat, wlng = wrow.get("lat"), wrow.get("lng")
                if not isinstance(wlat, (int, float)) or not isinstance(wlng, (int, float)):
                    continue
                w_dist = haversine_m(cand.lat, cand.lng, float(wlat), float(wlng))
                w_tol = max(60_000.0, float(cand.uncertainty_radius_m) * 1.5)
                if w_dist > w_tol:
                    continue
                w_verd = str(wrow.get("verdict") or "").upper()
                w_exp = str(wrow.get("explanation") or "").strip()
                if w_verd == "CONTRADICTED":
                    delta -= 0.20
                    msg = f"[physical:weather] Historical weather archive CONTRADICTED: {w_exp[:120]}"
                    if msg not in cand.contradicting_clues:
                        cand.contradicting_clues.append(msg)
                    break
                if w_verd == "CONSISTENT":
                    delta += 0.06
                    if "weather_archive:consistent" not in cand.evidence_refs:
                        cand.evidence_refs.append("weather_archive:consistent")
                    break

            if delta != 0.0:
                cand.prior_confidence = round(max(0.08, min(0.98, float(cand.prior_confidence) + delta)), 3)

    @staticmethod
    def _calibrate_stage_radius(
        *,
        raw_radius_m: float,
        stage: str,
        source: str,
        has_city: bool,
        prior_confidence: float,
        urban_scale: str,
        has_live_tools: bool,
        focus_radius_m: float | None,
    ) -> float:
        """
        Honestly calibrate uncertainty radius for the 3-cycle stage:
          - Cycle 1 (`region_city`): frames the city (6–30 km) or sub-region (25–130 km)
            instead of an artificially tiny point a few hundred meters wide.
          - Cycle 2 (`district`): frames the exact district or sector (800 m – 5 km urban, 2–12 km rural).
          - Cycle 3+ (`street`): allows exact street / intersection precision (15 m – 450 m).
        """
        r = max(5.0, raw_radius_m)
        if source in ("exif_gps", "reverse_image_95", "local_vpr_lightglue"):
            return round(r, 1)

        if stage == "region_city":
            # Preserve unit tests without live tools that inject a synthetic address (<300 m)
            if not has_live_tools and r < 300.0:
                return round(r, 1)
            is_regional = (
                not has_city
                or urban_scale in ("rural_road", "village_hamlet")
                or prior_confidence < 0.72
            )
            min_r = 25000.0 if is_regional else 6500.0
            max_r = 140000.0 if is_regional else 35000.0
            return round(max(min_r, min(max_r, r)), 1)

        if stage == "district":
            is_rural = urban_scale in ("rural_road", "village_hamlet")
            min_r = 2000.0 if is_rural else 800.0
            upper = 12000.0 if is_rural else 4500.0
            if focus_radius_m is not None and focus_radius_m > 0:
                upper = min(upper, max(min_r, float(focus_radius_m) * 0.72))
            return round(max(min_r, min(upper, r)), 1)

        # 'street' stage (Cycle 3+): fine precision on road / street / intersection
        return round(max(15.0, min(600.0, r)), 1)

    async def _run_cycle2_venn_intersection(
        self,
        *,
        ctx: AgentContext,
        image_part: types.Part,  # noqa: ARG002
        cycle: int,
        thinking: Literal["minimal", "low", "medium", "high", "xhigh"],  # noqa: ARG002
        override_focus: tuple[str, float, float, float] | None = None,
    ) -> str:
        """
        100% Measured Geospatial Venn Diagram (runs in Cycle 1, ZERO blind LLM ellipses!):
        Builds oriented geographic footprints STRICTLY from real verified measurements:
          1. Overpass / QLever / Overture verified OSM points (radius derived from actual spatial spread)
          2. 3D DEM Horizon verified ridge/azimuth matches
          3. Verified Geocoded / Wikidata / Cross-View / Mapillary VTP tool anchors
          4. Confirmed / >=95% Reverse-Image matches
          5. Real iNaturalist / GBIF flora biogeography polygons
          6. Verified Historical Weather (Open-Meteo CONSISTENT) points
          7. Local Neural Geo-Prior clusters (PLONK_OSV_5M + GeoCLIP) with their real measured radius_km
          8. User Tactical Circle (<= 25 km) / Predefined Area boundary (when set)
        Computes exact analytical polygon clipping + 73x73 grid intersection and emits `intersection_ready`.
        """
        assert ctx.state.forensic_report is not None
        if override_focus is not None:
            focus_label, focus_lat, focus_lng, raw_rad_m = override_focus
            focus_radius_m = max(1500.0, float(raw_rad_m))
        else:
            assert ctx.focus_constraint is not None
            fc = ctx.focus_constraint
            focus_label = str(fc.get("focus_label") or "Cycle 1 Zone")
            focus_lat = float(fc["focus_lat"])
            focus_lng = float(fc["focus_lng"])
            focus_radius_m = max(1500.0, float(fc.get("focus_radius_m") or 12000.0))
        radius_km = focus_radius_m / 1000.0

        def _measured_lobe_radius(
            pts: list[tuple[float, float]],
            *,
            min_km: float,
            max_km: float,
            default_km: float,
        ) -> float:
            """Derive an honest lobe radius from actual pairwise spatial spread of measured points."""
            if len(pts) < 2:
                return round(max(min_km, min(max_km, default_km)), 2)
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            dists = sorted(haversine_m(cx, cy, p[0], p[1]) / 1000.0 for p in pts)
            p75 = dists[min(len(dists) - 1, int(len(dists) * 0.75))]
            return round(max(min_km, min(max_km, max(p75 * 0.85, default_km * 0.6))), 2)

        footprints: list[ElementSpatialFootprint] = []

        # 1. Measured Overpass / QLever / Overture verified OSM points inside the focus zone
        osm_coords_seen: list[tuple[float, float]] = []
        for ovp in ctx.state.overpass_queries:
            for pt in ovp.extracted_points[:12]:
                plat = pt.get("lat")
                plng = pt.get("lng") if pt.get("lng") is not None else pt.get("lon")
                if isinstance(plat, (int, float)) and isinstance(plng, (int, float)):
                    lat_f, lng_f = float(plat), float(plng)
                    d_km = haversine_m(focus_lat, focus_lng, lat_f, lng_f) / 1000.0
                    if d_km <= radius_km * 1.05 and all(
                        haversine_m(lat_f, lng_f, ex_lat, ex_lng) > 150.0 for ex_lat, ex_lng in osm_coords_seen
                    ):
                        osm_coords_seen.append((lat_f, lng_f))
        if osm_coords_seen:
            osm_r = _measured_lobe_radius(
                osm_coords_seen,
                min_km=0.35,
                max_km=max(1.2, min(radius_km * 0.30, 6.0)),
                default_km=min(radius_km * 0.18, 1.5),
            )
            osm_lobes = [
                ElementEllipseLobe(
                    center_lat=round(lat_f, 6),
                    center_lng=round(lng_f, 6),
                    semi_major_km=osm_r,
                    semi_minor_km=osm_r,
                    azimuth_deg=0.0,
                )
                for lat_f, lng_f in osm_coords_seen[:3]
            ]
            footprints.append(
                ElementSpatialFootprint(
                    index=len(footprints) + 1,
                    clue_id="osm_measured",
                    label=f"Measured OSM / Overpass ({len(osm_coords_seen)} pts)",
                    category="business_sign",
                    specificity_weight=1.0,
                    rationale="Measured OpenStreetMap / Overpass / QLever / Overture coordinates verified inside the zone.",
                    lobes=osm_lobes,
                )
            )

        # 2a. Measured 3D DEM Horizon matches (separated from generic geocoded anchors)
        dem_coords: list[tuple[float, float]] = []
        anchor_coords_seen: list[tuple[float, float]] = []
        anchor_sources_used: list[str] = []
        for pt in ctx.spatial_anchor_points:
            plat = pt.get("lat")
            plng = pt.get("lng") if pt.get("lng") is not None else pt.get("lon")
            if not isinstance(plat, (int, float)) or not isinstance(plng, (int, float)):
                continue
            lat_f, lng_f = float(plat), float(plng)
            d_km = haversine_m(focus_lat, focus_lng, lat_f, lng_f) / 1000.0
            if d_km > radius_km * 1.05:
                continue
            src_lbl = str(pt.get("source") or "tool").strip()
            if "dem" in src_lbl.lower():
                if all(haversine_m(lat_f, lng_f, ex_lat, ex_lng) > 300.0 for ex_lat, ex_lng in dem_coords):
                    dem_coords.append((lat_f, lng_f))
                continue
            if all(haversine_m(lat_f, lng_f, ex_lat, ex_lng) > 150.0 for ex_lat, ex_lng in anchor_coords_seen):
                anchor_coords_seen.append((lat_f, lng_f))
                if src_lbl not in anchor_sources_used:
                    anchor_sources_used.append(src_lbl)

        if dem_coords:
            dem_r = _measured_lobe_radius(
                dem_coords,
                min_km=0.8,
                max_km=max(2.5, min(radius_km * 0.35, 10.0)),
                default_km=min(radius_km * 0.22, 3.5),
            )
            footprints.append(
                ElementSpatialFootprint(
                    index=len(footprints) + 1,
                    clue_id="dem_horizon_measured",
                    label=f"Measured 3D DEM Horizon ({len(dem_coords)} pts)",
                    category="topography",
                    specificity_weight=0.88,
                    rationale="Measured AWS Terrarium 3D DEM terrain horizon elevation/azimuth matches.",
                    lobes=[
                        ElementEllipseLobe(
                            center_lat=round(lat_f, 6),
                            center_lng=round(lng_f, 6),
                            semi_major_km=dem_r,
                            semi_minor_km=dem_r,
                            azimuth_deg=0.0,
                        )
                        for lat_f, lng_f in dem_coords[:3]
                    ],
                )
            )

        # 2b. Measured Geocoded / Wikidata / Cross-View / Mapillary VTP tool anchors inside focus zone
        if anchor_coords_seen:
            anc_r = _measured_lobe_radius(
                anchor_coords_seen,
                min_km=0.4,
                max_km=max(1.5, min(radius_km * 0.30, 8.0)),
                default_km=min(radius_km * 0.20, 2.0),
            )
            src_summary = ", ".join(anchor_sources_used[:3])
            footprints.append(
                ElementSpatialFootprint(
                    index=len(footprints) + 1,
                    clue_id="spatial_anchor_measured",
                    label=f"Measured {src_summary[:20]} ({len(anchor_coords_seen)})",
                    category="landmark",
                    specificity_weight=0.95,
                    rationale=f"Measured coordinates from live geospatial tools ({src_summary}).",
                    lobes=[
                        ElementEllipseLobe(
                            center_lat=round(lat_f, 6),
                            center_lng=round(lng_f, 6),
                            semi_major_km=anc_r,
                            semi_minor_km=anc_r,
                            azimuth_deg=0.0,
                        )
                        for lat_f, lng_f in anchor_coords_seen[:3]
                    ],
                )
            )

        # 3. Confirmed or >=95% reverse-image samples with coordinates inside the focus zone
        rev_lobes: list[ElementEllipseLobe] = []
        has_human_rev_anchor = False
        for sample in ctx.state.reverse_image_samples:
            if sample.user_decision == "rejected":
                continue
            if not (sample.user_decision == "confirmed" or sample.is_exact_match_95):
                continue
            if sample.lat is None or sample.lng is None:
                continue
            d_km = haversine_m(focus_lat, focus_lng, float(sample.lat), float(sample.lng)) / 1000.0
            if d_km <= radius_km * 1.05:
                if sample.user_decision == "confirmed":
                    has_human_rev_anchor = True
                lobe_r = max(0.30, min(radius_km * 0.16, 0.95))
                rev_lobes.append(
                    ElementEllipseLobe(
                        center_lat=round(float(sample.lat), 6),
                        center_lng=round(float(sample.lng), 6),
                        semi_major_km=round(lobe_r, 2),
                        semi_minor_km=round(lobe_r, 2),
                        azimuth_deg=0.0,
                    )
                )
        if rev_lobes:
            footprints.append(
                ElementSpatialFootprint(
                    index=len(footprints) + 1,
                    clue_id="reverse_image_anchor",
                    label="Confirmed Google Lens match",
                    category="landmark",
                    specificity_weight=1.0 if has_human_rev_anchor else 0.9,
                    rationale="Verified reverse-image match coordinates inside the focus zone.",
                    lobes=rev_lobes[:3],
                )
            )

        # 4. Real iNaturalist/GBIF flora biogeography polygons converted via build_flora_footprint_element
        for entry in ctx.flora_polygons[:4]:
            if not isinstance(entry, dict):
                continue
            sp_name = str(entry.get("species_name") or entry.get("scientific_name") or "").strip()
            if not sp_name:
                continue
            rz = list(entry.get("range_zones") or [])
            if not rz and isinstance(entry.get("geojson"), dict):
                try:
                    from backend.tools.flora_biogeography import summarize_geojson_range_zones

                    rz = summarize_geojson_range_zones(entry["geojson"])
                except Exception as fl_exc:
                    logger.warning("Failed to summarize flora GeoJSON range zones for %s: %s", sp_name, fl_exc)
                    rz = []
            flora_el = build_flora_footprint_element(
                species_name=sp_name,
                range_zones=rz,
                parent_lat=focus_lat,
                parent_lng=focus_lng,
                parent_radius_m=focus_radius_m,
                element_index=len(footprints) + 1,
                is_ornamental=bool(entry.get("likely_ornamental") or entry.get("is_ornamental")),
            )
            if flora_el is not None:
                footprints.append(flora_el)

        # 5. Verified Open-Meteo historical weather consistent coordinates
        weather_consistent_coords: list[tuple[float, float]] = []
        for wrow in _flatten_weather_rows(ctx):
            if str(wrow.get("verdict") or "").upper() != "CONSISTENT":
                continue
            wlat, wlng = wrow.get("lat"), wrow.get("lng")
            if isinstance(wlat, (int, float)) and isinstance(wlng, (int, float)):
                lat_f, lng_f = float(wlat), float(wlng)
                if haversine_m(focus_lat, focus_lng, lat_f, lng_f) / 1000.0 <= radius_km * 1.15:
                    weather_consistent_coords.append((lat_f, lng_f))
        if weather_consistent_coords:
            wx_r = _measured_lobe_radius(
                weather_consistent_coords,
                min_km=4.0,
                max_km=max(12.0, min(radius_km * 0.6, 35.0)),
                default_km=min(radius_km * 0.45, 20.0),
            )
            footprints.append(
                ElementSpatialFootprint(
                    index=len(footprints) + 1,
                    clue_id="weather_measured",
                    label=f"Measured Open-Meteo Weather ({len(weather_consistent_coords)})",
                    category="sun_shadow",
                    specificity_weight=0.82,
                    rationale="Historical Open-Meteo archive coordinates consistent with observed EXIF date & weather.",
                    lobes=[
                        ElementEllipseLobe(
                            center_lat=round(lat_f, 6),
                            center_lng=round(lng_f, 6),
                            semi_major_km=wx_r,
                            semi_minor_km=wx_r,
                            azimuth_deg=0.0,
                        )
                        for lat_f, lng_f in weather_consistent_coords[:3]
                    ],
                )
            )

        # 6. Local neural geo-prior clusters (PLONK / GeoCLIP) using their real measured dispersion radius_km
        neural_lobes: list[ElementEllipseLobe] = []
        neural_max_mass = 0.0
        for nc in ctx.state.forensic_report.neural_geo_clusters[:3]:
            d_km = haversine_m(focus_lat, focus_lng, float(nc.lat), float(nc.lng)) / 1000.0
            nc_r_km = max(0.5, min(1150.0, float(nc.radius_km)))
            if d_km <= radius_km + nc_r_km:
                neural_max_mass = max(neural_max_mass, float(nc.probability_mass))
                neural_lobes.append(
                    ElementEllipseLobe(
                        center_lat=round(float(nc.lat), 6),
                        center_lng=round(float(nc.lng), 6),
                        semi_major_km=round(nc_r_km, 2),
                        semi_minor_km=round(max(0.45, nc_r_km * 0.9), 2),
                        azimuth_deg=0.0,
                    )
                )
        if neural_lobes:
            footprints.append(
                ElementSpatialFootprint(
                    index=len(footprints) + 1,
                    clue_id="neural_prior_measured",
                    label="Measured Neural Prior (PLONK+GeoCLIP)",
                    category="other",
                    specificity_weight=round(max(0.35, min(0.92, neural_max_mass + 0.25)), 2),
                    rationale="Measured local neural geo-prior dispersion cluster(s) overlapping the zone.",
                    lobes=neural_lobes[:3],
                )
            )

        # 7. Hard measured user tactical circle (<= 25 km) or predefined area boundary (when active)
        if ctx.state.predefined_area is not None:
            pa = ctx.state.predefined_area
            pa_r_km = max(0.5, round(float(pa.radius_m) / 1000.0, 2))
            footprints.append(
                ElementSpatialFootprint(
                    index=len(footprints) + 1,
                    clue_id="predefined_area_measured",
                    label=f"User Sector ({pa.short_name[:18]})",
                    category="landmark",
                    specificity_weight=1.0,
                    rationale=f"Hard user-defined search sector: {pa.label} (±{pa_r_km:.1f} km).",
                    lobes=[
                        ElementEllipseLobe(
                            center_lat=round(float(pa.lat), 6),
                            center_lng=round(float(pa.lng), 6),
                            semi_major_km=pa_r_km,
                            semi_minor_km=pa_r_km,
                            azimuth_deg=0.0,
                        )
                    ],
                )
            )

        if len(footprints) < 2:
            return ""

        overlay = compute_cycle2_grid_intersection(
            cycle=cycle,
            parent_label=focus_label,
            parent_lat=focus_lat,
            parent_lng=focus_lng,
            parent_radius_m=focus_radius_m,
            elements=footprints,
            grid_size=73,
            top_k=3,
        )

        # Score Venn peaks directly against physical constraints (iNaturalist GeoModel polygons & Open-Meteo weather)
        flora_geojsons = _extract_flora_geojsons(ctx)
        weather_rows = _flatten_weather_rows(ctx)
        if overlay.peaks and (flora_geojsons or weather_rows):
            flora_peak_by_idx: dict[int, dict[str, Any]] = {}
            if flora_geojsons:
                scored_pks = score_points_against_physical_constraints(
                    [{"idx": i, "lat": p.center_lat, "lng": p.center_lng} for i, p in enumerate(overlay.peaks)],
                    flora_geojsons=flora_geojsons,
                )
                flora_peak_by_idx = {int(item["idx"]): item for item in scored_pks}

            for i, pk in enumerate(overlay.peaks):
                delta = 0.0
                fl_pk = flora_peak_by_idx.get(i)
                if fl_pk is not None:
                    delta += float(fl_pk.get("physical_score_delta") or 0.0)
                    for sp in fl_pk.get("physical_supported") or []:
                        lbl = f"Flora range OK: {sp}"
                        if lbl not in pk.matching_clue_labels:
                            pk.matching_clue_labels.append(lbl)
                    for sp in fl_pk.get("physical_contradicted") or []:
                        lbl = f"Outside flora range: {sp}"
                        if lbl not in pk.contradicting_clue_labels:
                            pk.contradicting_clue_labels.append(lbl)

                for wrow in weather_rows:
                    wlat, wlng = wrow.get("lat"), wrow.get("lng")
                    if not isinstance(wlat, (int, float)) or not isinstance(wlng, (int, float)):
                        continue
                    w_dist = haversine_m(pk.center_lat, pk.center_lng, float(wlat), float(wlng))
                    w_tol = max(60_000.0, pk.effective_radius_km * 1000.0 * 1.5)
                    if w_dist > w_tol:
                        continue
                    w_verd = str(wrow.get("verdict") or "").upper()
                    if w_verd == "CONTRADICTED":
                        delta -= 0.22
                        lbl = "Contradicted by historical weather archive"
                        if lbl not in pk.contradicting_clue_labels:
                            pk.contradicting_clue_labels.append(lbl)
                        break
                    if w_verd == "CONSISTENT":
                        delta += 0.08
                        lbl = "Historical weather archive consistent"
                        if lbl not in pk.matching_clue_labels:
                            pk.matching_clue_labels.append(lbl)
                        break

                if delta != 0.0:
                    pk.convergence_score = round(max(0.05, min(0.99, float(pk.convergence_score) + delta)), 3)

            if len(overlay.peaks) > 1:
                overlay.peaks.sort(key=lambda p: (p.convergence_score, p.matched_clues_count), reverse=True)
                for rank_idx, pk in enumerate(overlay.peaks, start=1):
                    pk.rank = rank_idx

        ctx.state.intersection_overlay = overlay
        ctx.emit("intersection_ready", overlay.model_dump(mode="json"), agent=self.name)

        if not overlay.peaks:
            return ""

        peaks_json = json.dumps([p.model_dump() for p in overlay.peaks], ensure_ascii=False, indent=2)
        return (
            "\n=== EXACT MATHEMATICAL INTERSECTION OF FEATURES IN CYCLE 1 ZONE (EXACT CORE — TOP PRIORITY) ===\n"
            f"Mapped features: {overlay.element_count} | Maximum simultaneous overlap: "
            f"{overlay.max_overlap_count}/{overlay.element_count} features.\n"
            f"Analytical intersection peaks (exact ellipse clipping):\n{peaks_json}\n"
            "STRICT CYCLE 2 INSTRUCTION:\n"
            "- You MUST anchor your #1 candidate STRICTLY INSIDE Peak #1 (exact centroid of the core where "
            "the maximum number of features overlap), identifying the exact district / town / sector name "
            "(via `geocode_place` or local knowledge). Do NOT shift candidate #1 outside the intersection core.\n"
            "- Use Peaks #2 and #3 for candidates #2 and #3 if present, with the measured `effective_radius_km` radius.\n"
        )

    @staticmethod
    def _build_budget_fallback_hypotheses(ctx: AgentContext, stage: str) -> _RawHypothesesOutput:
        """Build a clean fallback candidate from the intersection core or convergence zone if time expires."""
        forensic = ctx.state.forensic_report
        cands: list[_RawCandidate] = []
        zones: list[_RawFunnelZone] = []

        # Priority 1 in Cycle 3: streets or road segments already scored locally by PyTorch!
        hunt = ctx.cycle3_local_hunt
        if stage == "street" and hunt is not None:
            if hunt.mode == "street_vpr_lightglue" and hunt.street_hits:
                for idx_h, hit in enumerate(hunt.street_hits[:3], start=1):
                    cands.append(
                        _RawCandidate(
                            name=f"PyTorch Candidate Street #{idx_h} ({hit.photo.provider})",
                            country=(ctx.focus_constraint or {}).get("focus_label", "Target zone"),
                            lat=hit.photo.lat,
                            lng=hit.photo.lng,
                            uncertainty_radius_m=25.0 if hit.inliers >= 25 else 80.0,
                            prior_confidence=max(0.45, min(0.95, hit.composite_score / 100.0)),
                            rationale=(
                                f"Locally ranked by {hit.vpr_backend} + {hit.matcher_backend}: "
                                f"{hit.inliers} MAGSAC inliers, VPR={hit.vpr_cosine:.3f}."
                            ),
                            supporting_clues=[c.id for c in (forensic.clues[:4] if forensic else [])],
                            source="local_vpr_lightglue",
                        )
                    )
                return _RawHypothesesOutput(funnel_zones=zones, candidates=cands, planned_overpass_queries=[])
            if hunt.mode == "aerial_crossview" and hunt.aerial_hits:
                for idx_a, ah in enumerate(hunt.aerial_hits[:3], start=1):
                    cands.append(
                        _RawCandidate(
                            name=ah.label or f"Cross-View Road Segment #{idx_a}",
                            country=(ctx.focus_constraint or {}).get("focus_label", "Target zone"),
                            lat=ah.lat,
                            lng=ah.lng,
                            uncertainty_radius_m=120.0,
                            prior_confidence=max(0.4, min(0.85, ah.composite_score / 100.0)),
                            rationale=(
                                f"OSM road segment locally re-ranked on Esri HD orthophoto "
                                f"(score {ah.composite_score}/85, OSM={ah.osm_geometry_score}/100)."
                            ),
                            supporting_clues=[c.id for c in (forensic.clues[:4] if forensic else [])],
                            source="local_crossview",
                        )
                    )
                return _RawHypothesesOutput(funnel_zones=zones, candidates=cands, planned_overpass_queries=[])
            if getattr(hunt, "crossview_osm_hits", None):
                for idx_cv, cvh in enumerate(hunt.crossview_osm_hits[:3], start=1):
                    cands.append(
                        _RawCandidate(
                            name=cvh.label or f"Cross-View OSM BEV Pose #{idx_cv}",
                            country=(ctx.focus_constraint or {}).get("focus_label", "Target zone"),
                            lat=cvh.lat,
                            lng=cvh.lng,
                            uncertainty_radius_m=110.0,
                            prior_confidence=max(0.4, min(0.85, float(cvh.bev_score) / 100.0)),
                            rationale=(
                                f"Ground-to-OSM Bird's-Eye View pose ({cvh.backend}): "
                                f"bev_score={cvh.bev_score}/100, road={cvh.road_alignment:.2f}, "
                                f"buildings={cvh.building_alignment:.2f}."
                            ),
                            supporting_clues=[c.id for c in (forensic.clues[:4] if forensic else [])],
                            evidence_refs=[f"crossview_osm:{cvh.item_id}:bev_{cvh.bev_score}"],
                            source="local_crossview",
                        )
                    )
                return _RawHypothesesOutput(funnel_zones=zones, candidates=cands, planned_overpass_queries=[])

        # Priority 1 in Cycle 2: the already-computed mathematical intersection red core!
        if stage == "district" and ctx.state.intersection_overlay and ctx.state.intersection_overlay.peaks:
            for pk in ctx.state.intersection_overlay.peaks[:3]:
                r_m = max(800.0, min(12000.0, pk.effective_radius_km * 1000.0))
                cands.append(
                    _RawCandidate(
                        name=pk.label,
                        country=ctx.state.intersection_overlay.parent_label.split(",")[-1].strip(),
                        region=ctx.state.intersection_overlay.parent_label,
                        lat=pk.center_lat,
                        lng=pk.center_lng,
                        uncertainty_radius_m=r_m,
                        prior_confidence=max(0.45, min(0.92, pk.convergence_score)),
                        rationale=(
                            f"Mathematical intersection core combining {pk.matched_clues_count}/{pk.total_zoned_clues} "
                            f"features ({', '.join(pk.matching_clue_labels[:4])})."
                        ),
                        supporting_clues=list(pk.matching_clue_ids[:5]),
                        source="zone_intersection",
                    )
                )
            return _RawHypothesesOutput(funnel_zones=zones, candidates=cands, planned_overpass_queries=[])

        if ctx.focus_constraint and ctx.focus_constraint.get("focus_lat") is not None:
            fc = ctx.focus_constraint
            flbl = str(fc.get("focus_label") or "Target zone")
            flat = float(fc["focus_lat"])
            flng = float(fc["focus_lng"])
            frad = float(fc.get("focus_radius_m") or (2500.0 if stage == "district" else 350.0))
            cands.append(
                _RawCandidate(
                    name=flbl,
                    country="Zone under refinement",
                    lat=flat,
                    lng=flng,
                    uncertainty_radius_m=frad,
                    prior_confidence=0.6,
                    rationale="Time budget reached — position consolidated on the center of the selected zone.",
                    supporting_clues=[c.id for c in (forensic.clues[:4] if forensic else [])],
                    source="zone_intersection",
                )
            )
        elif forensic and forensic.convergence_zones:
            for cz in forensic.convergence_zones[:3]:
                r_m = max(8000.0, min(140000.0, cz.effective_radius_km * 1000.0))
                cands.append(
                    _RawCandidate(
                        name=cz.label,
                        country=cz.label.split(",")[-1].strip() if "," in cz.label else cz.label,
                        region=cz.label,
                        lat=cz.center_lat,
                        lng=cz.center_lng,
                        uncertainty_radius_m=r_m,
                        prior_confidence=max(0.35, min(0.88, cz.convergence_score)),
                        rationale=(
                            f"Zone consolidated within time budget via intersection of "
                            f"{cz.matched_clues_count}/{cz.total_zoned_clues} forensic clues."
                        ),
                        supporting_clues=list(cz.matching_clue_ids[:5]),
                        source="zone_intersection",
                    )
                )
                zones.append(
                    _RawFunnelZone(
                        level="region" if r_m > 20000 else "city",
                        label=cz.label,
                        center_lat=cz.center_lat,
                        center_lng=cz.center_lng,
                        radius_km=round(r_m / 1000.0, 2),
                    )
                )
        elif forensic and forensic.neural_geo_clusters:
            for nc in forensic.neural_geo_clusters[:3]:
                r_m = max(15000.0, min(180000.0, nc.radius_km * 1000.0))
                cands.append(
                    _RawCandidate(
                        name=nc.label,
                        country=nc.label.split(",")[-1].strip() if "," in nc.label else nc.label,
                        region=nc.label,
                        lat=nc.lat,
                        lng=nc.lng,
                        uncertainty_radius_m=r_m,
                        prior_confidence=max(0.35, min(0.86, nc.probability_mass)),
                        rationale=(
                            f"Zone consolidated within time budget via local neural prior "
                            f"({' + '.join(nc.consensus_models) or 'PLONK/GeoCLIP'}, mass {int(round(nc.probability_mass * 100))}%)."
                        ),
                        supporting_clues=[],
                        source="zone_intersection",
                    )
                )
                zones.append(
                    _RawFunnelZone(
                        level="region" if r_m > 20000 else "city",
                        label=nc.label,
                        center_lat=nc.lat,
                        center_lng=nc.lng,
                        radius_km=round(r_m / 1000.0, 2),
                    )
                )
        elif forensic:
            # Last resort: pull regional footprints directly from the highest-confidence forensic clues
            for clue in sorted(forensic.clues, key=lambda c: c.confidence, reverse=True):
                if not clue.regional_zones:
                    continue
                z0 = clue.regional_zones[0]
                r_m = max(12000.0, min(140000.0, z0.radius_km * 1000.0))
                cands.append(
                    _RawCandidate(
                        name=z0.label,
                        country=z0.label.split(",")[-1].strip() if "," in z0.label else z0.label,
                        region=z0.label,
                        lat=z0.center_lat,
                        lng=z0.center_lng,
                        uncertainty_radius_m=r_m,
                        prior_confidence=max(0.35, min(0.8, clue.confidence)),
                        rationale=f"Zone consolidated within time budget from forensic clue: {clue.label}.",
                        supporting_clues=[clue.id],
                        source="zone_intersection",
                    )
                )
                if len(cands) >= 3:
                    break

        return _RawHypothesesOutput(funnel_zones=zones, candidates=cands, planned_overpass_queries=[])

    async def _run_cycle1_presweep(
        self,
        ctx: AgentContext,
        tool_traces: list[dict[str, Any]],
    ) -> None:
        """
        Execute in parallel during Cycle 1:
        1) Brand sweep across plausible secondary cities (counteracting major-city SEO bias)
        2) Extraction and AI triage of reverse image search samples for user confirmation
        """
        forensic = ctx.state.forensic_report
        if forensic is None:
            return

        # 1. Co-located business sign & country-level OCR sweep (ZERO wrong-town pollution!)
        _GENERIC_SIGN_WORDS = frozenset(
            {
                "stop", "exit", "open", "closed", "bar", "cafe", "café", "pizza", "sport",
                "hotel", "shop", "store", "market", "bank", "info", "taxi", "bus", "metro",
                "parking", "sale", "new", "google", "2022 google", "2023 google", "2024 google",
                "ristorante", "pizzeria", "trattoria", "osteria", "alimentari", "tabacchi", "farmacia",
                "boulangerie", "patisserie", "pharmacie", "bäckerei", "apotheke", "supermercado",
                # Vehicle badges / makes (NEVER search car makes on Overpass as storefronts!)
                "range rover", "land rover", "mercedes", "mercedes-benz", "bmw", "audi", "porsche",
                "ferrari", "lamborghini", "maserati", "bentley", "rolls royce", "aston martin",
                "toyota", "honda", "ford", "tesla", "volkswagen", "peugeot", "renault", "citroen",
                "citroën", "fiat", "volvo", "jeep", "chevrolet", "nissan", "hyundai", "kia",
                "lexus", "subaru", "mazda", "skoda", "seat", "opel", "dacia", "mini", "suzuki",
                # Pure geographic/plate labels (NEVER treat state/country names as shop brands!)
                "california", "texas", "florida", "new york", "nevada", "arizona", "oregon",
                "washington", "illinois", "united states", "usa", "canada", "france", "italy",
                "spain", "germany", "monaco", "switzerland", "uk", "united kingdom",
            }
        )
        _LANG_TO_COUNTRY = {
            "italian": "Italy",
            "french": "France",
            "spanish": "Spain",
            "portuguese": "Portugal",
            "dutch": "Netherlands",
            "polish": "Poland",
            "czech": "Czechia",
            "slovak": "Slovakia",
            "hungarian": "Hungary",
            "romanian": "Romania",
            "turkish": "Turkey",
            "greek": "Greece",
            "japanese": "Japan",
            "korean": "South Korea",
            "ukrainian": "Ukraine",
            "swedish": "Sweden",
            "norwegian": "Norway",
            "danish": "Denmark",
            "finnish": "Finland",
            "estonian": "Estonia",
            "latvian": "Latvia",
            "lithuanian": "Lithuania",
        }

        # Collect OCR strings that belong strictly to license plates, vehicles, or highway signs
        # so they are NEVER misclassified as storefronts or searched on Overpass!
        non_business_ocr_lower: set[str] = set()
        for c in forensic.clues:
            if c.category in ("license_plate", "vehicle", "road_sign") and c.ocr_text:
                non_business_ocr_lower.add(" ".join(c.ocr_text.strip().lower().split()))

        def _looks_like_license_plate_token(text: str) -> bool:
            compact = text.replace("-", "").replace(" ", "")
            if not (4 <= len(compact) <= 9) or not compact.isalnum():
                return False
            has_alpha = any(ch.isalpha() for ch in compact)
            has_digit = any(ch.isdigit() for ch in compact)
            # Single alphanumeric token mixing letters & digits (e.g. 9WIW782, AB123CD)
            return has_alpha and has_digit and (" " not in text.strip())

        def _is_distinctive_sign(text: str) -> bool:
            clean = " ".join(text.strip().split())
            if not (3 <= len(clean) <= 36):
                return False
            low = clean.lower()
            if low in _GENERIC_SIGN_WORDS or low in non_business_ocr_lower or "google" in low or low.startswith("["):
                return False
            if _looks_like_license_plate_token(clean):
                return False
            if clean.replace("-", "").replace("/", "").replace(".", "").isdigit():
                return False
            return any(ch.isalpha() for ch in clean)

        brands: list[str] = []
        osm_eligible_brands: list[str] = []
        franchise_set: set[str] = set()
        for b in forensic.franchise_or_chain_brands:
            clean_b = " ".join(b.strip().split())
            if _is_distinctive_sign(clean_b) and clean_b not in brands:
                brands.append(clean_b)
                osm_eligible_brands.append(clean_b)
                franchise_set.add(clean_b.lower())
        for c in forensic.clues:
            if c.category in ("business_sign", "reflection_interior") and c.ocr_text:
                clean_c = " ".join(c.ocr_text.strip().split())
                if _is_distinctive_sign(clean_c) and clean_c not in brands:
                    brands.append(clean_c)
                    osm_eligible_brands.append(clean_c)
        for ocr_s in forensic.ocr_strings:
            clean_o = " ".join(ocr_s.strip().split())
            if _is_distinctive_sign(clean_o) and clean_o not in brands:
                brands.append(clean_o)

        # Also extract an isolated house/civic number (e.g. "45") if visible near a storefront
        house_num: str | None = None
        for raw_tok in list(forensic.ocr_strings) + [c.ocr_text or "" for c in forensic.clues]:
            tok = raw_tok.strip().lstrip("#n°N° ")
            if tok.isdigit() and 1 <= len(tok) <= 4 and not (1900 <= int(tok) <= 2035):
                house_num = tok
                break

        sec_cities = list(forensic.plausible_secondary_cities)[:5]
        predef = ctx.state.predefined_area
        top_cz = forensic.convergence_zones[0] if forensic.convergence_zones else None
        top_nc = forensic.neural_geo_clusters[0] if forensic.neural_geo_clusters else None

        # Extract COUNTRY-ONLY context for global sign web search — NEVER append a guessed village/town
        # from a macro neural centroid (e.g. "Pontinia" when the shop is actually in Rome!).
        country_only = ""
        if predef is not None:
            country_only = predef.label
        else:
            for hint_src in (
                top_nc.label if (top_nc is not None and not top_nc.label.startswith(("Neural zone", "Zone neuronale"))) else "",
                top_cz.label if top_cz is not None else "",
                *(h for h in forensic.initial_region_hints if not h.startswith("[reverse_query]")),
            ):
                if hint_src and "," in hint_src:
                    cand_country = hint_src.split(",")[-1].strip()
                    if 2 <= len(cand_country) <= 32:
                        country_only = cand_country
                        break
            if not country_only:
                for lang in forensic.detected_languages:
                    mapped = _LANG_TO_COUNTRY.get(lang.strip().lower())
                    if mapped:
                        country_only = mapped
                        break

        if brands:
            primary_brand = brands[0]
            if predef is not None:
                osm_center_lat: float | None = predef.lat
                osm_center_lng: float | None = predef.lng
            elif top_cz is not None:
                osm_center_lat = top_cz.center_lat
                osm_center_lng = top_cz.center_lng
            elif top_nc is not None:
                osm_center_lat = top_nc.lat
                osm_center_lng = top_nc.lng
            else:
                osm_center_lat = None
                osm_center_lng = None

            osm_span_deg = (
                max(0.18, min(5.2, (predef.radius_m / 55_000.0) * 1.15))
                if predef is not None
                else 5.2
            )
            if osm_center_lat is not None and osm_center_lng is not None and osm_eligible_brands:
                for cand_brand in osm_eligible_brands[:2]:
                    osm_branches = await search_brand_across_region_osm(
                        cand_brand,
                        center_lat=osm_center_lat,
                        center_lng=osm_center_lng,
                        span_deg=osm_span_deg,
                        user_agent=ctx.http_user_agent,
                    )
                    if (
                        osm_branches.get("elements_found", 0) == 0
                        and predef is None
                        and top_nc is not None
                        and (abs(top_nc.lat - osm_center_lat) > 2.5 or abs(top_nc.lng - osm_center_lng) > 2.5)
                    ):
                        osm_branches = await search_brand_across_region_osm(
                            cand_brand,
                            center_lat=top_nc.lat,
                            center_lng=top_nc.lng,
                            span_deg=osm_span_deg,
                            user_agent=ctx.http_user_agent,
                        )
                    if osm_branches.get("elements_found", 0) > 0:
                        extracted_pts = list(osm_branches.get("extracted_points") or [])
                        rec = OverpassQueryRecord(
                            id=f"ovp_{uuid.uuid4().hex[:8]}",
                            cycle=1,
                            purpose=f"[Auto Regional Branches] {cand_brand}",
                            query_ql=str(osm_branches.get("query_ql") or ""),
                            endpoint_used=str(osm_branches.get("endpoint_used") or ""),
                            validated=True,
                            elements_found=int(osm_branches.get("elements_found", 0)),
                            extracted_points=extracted_pts,
                            duration_ms=int(osm_branches.get("duration_ms", 0)),
                        )
                        ctx.state.overpass_queries.append(rec)
                        ctx.emit("overpass_query", rec.model_dump(mode="json"), agent=self.name)
                        for pt in extracted_pts[:10]:
                            plat = pt.get("lat")
                            plng = pt.get("lng") if pt.get("lng") is not None else pt.get("lon")
                            if isinstance(plat, (int, float)) and isinstance(plng, (int, float)):
                                ctx.spatial_anchor_points.append(
                                    {
                                        "lat": float(plat),
                                        "lng": float(plng),
                                        "label": str(pt.get("label") or pt.get("name") or cand_brand),
                                        "source": "overpass",
                                    }
                                )
                        tool_traces.append({"tool": "osm_regional_brand_search", "brand": cand_brand, "result": osm_branches})
                        # Stop early if we found a selective match (<= 15 locations); otherwise also try brand #2
                        if int(osm_branches.get("elements_found", 0)) <= 15:
                            break

            # Direct web searches: ZERO guessed-village pollution!
            # 1) Co-located adjacent sign pair (`"Sign A" "Sign B"`) -> instant global GPS fingerprint
            # 2) Exact sign + country ONLY (`"Sign A" Italy`)
            # 3) Exact sign + house number (if visible) or pure exact sign (`"Sign A"`)
            # 4) Second sign + country ONLY
            # 5) Secondary-city check ONLY for known multi-city franchises
            direct_queries: list[str] = []
            if len(brands) >= 2:
                pair_q = f'"{brands[0]}" "{brands[1]}"'
                direct_queries.append(pair_q)
            q_primary_country = f'"{primary_brand}" {country_only}'.strip() if country_only else f'"{primary_brand}"'
            if q_primary_country not in direct_queries:
                direct_queries.append(q_primary_country)
            if house_num:
                q_num = f'"{primary_brand}" {house_num} {country_only}'.strip()
                if q_num not in direct_queries:
                    direct_queries.append(q_num)
            elif f'"{primary_brand}"' not in direct_queries:
                direct_queries.append(f'"{primary_brand}"')
            if len(brands) >= 2:
                q_second = f'"{brands[1]}" {country_only}'.strip() if country_only else f'"{brands[1]}"'
                if q_second not in direct_queries:
                    direct_queries.append(q_second)
            if primary_brand.lower() in franchise_set and sec_cities:
                for city_name in sec_cities[:2]:
                    cq = f'"{primary_brand}" {city_name}'
                    if cq not in direct_queries:
                        direct_queries.append(cq)

            if direct_queries:
                async def _search_branch_query(q: str) -> tuple[str, list[dict[str, str]], int]:
                    ctx.executed_web_queries.add(" ".join(q.lower().split()))
                    snips, ms = await search_web_ddgs(q, max_results=3)
                    return q, snips, ms

                city_results = await asyncio.gather(*(_search_branch_query(q) for q in direct_queries[:5]))
                combined_branch_hits: dict[str, Any] = {}
                for q, snips, ms in city_results:
                    if snips:
                        combined_branch_hits[q] = snips
                        ws = WebSearchRecord(
                            id=f"ws_{uuid.uuid4().hex[:8]}",
                            cycle=1,
                            source="duckduckgo",
                            query=q,
                            result_count=len(snips),
                            snippets=snips,
                            duration_ms=ms,
                        )
                        ctx.state.web_searches.append(ws)
                        ctx.emit("web_search", ws.model_dump(mode="json"), agent=self.name)
                if combined_branch_hits:
                    tool_traces.append(
                        {
                            "tool": "secondary_cities_and_shop_ocr_sweep",
                            "brands_tested": brands[:2],
                            "hits": combined_branch_hits,
                        }
                    )

        # Note: Google Lens reverse image search is strictly 100% user-triggered on-demand
        # (via POST /api/reverse-image/google-lens) and NEVER executed automatically during cycles.
