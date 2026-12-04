"""Shared context and base class for Open-Raven multi-state agents."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from google.genai import types

from backend.core.gemini_client import GeminiGateway
from backend.core.model_registry import elevate_thinking_level
from backend.core.session_store import SessionStore
from backend.core.sse import InvestigationEventBus
from backend.providers.aggregator import StreetImageryAggregator
from backend.schemas.events import SSEEventType
from backend.schemas.investigation import AdditionalPhotoItem, InvestigationState
from backend.schemas.models import ThinkingLevel
from backend.tools.image_utils import GEMINI_TOOL_LOOP_MAX_SIDE_PX, resize_jpeg_bytes_max_side

AsyncToolFn = Callable[[dict[str, Any], "AgentContext"], Awaitable[dict[str, Any]]]


@dataclass
class ExtraQueryImage:
    """Additional photo loaded in memory for Gemini agents and the local PyTorch engine."""

    item: AdditionalPhotoItem
    gemini_bytes: bytes


@dataclass
class ToolBundle:
    """Registry of OSINT/OSM tools dynamically pluggable into GeoHypothesizerAgent (Phase 2)."""

    declarations: list[types.FunctionDeclaration] = field(default_factory=list)
    handlers: dict[str, AsyncToolFn] = field(default_factory=dict)

    @property
    def has_tools(self) -> bool:
        return bool(self.declarations and self.handlers)


@dataclass
class AgentContext:
    """Shared dependencies and state used by all agents during an investigation."""

    state: InvestigationState
    event_bus: InvestigationEventBus
    gateway: GeminiGateway
    gemini_image_bytes: bytes
    full_res_image_bytes: bytes | None = None
    additional_images: list[ExtraQueryImage] = field(default_factory=list)
    imagery_aggregator: StreetImageryAggregator = field(default_factory=StreetImageryAggregator)
    session_store: SessionStore | None = None
    tool_bundle: ToolBundle = field(default_factory=ToolBundle)
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    http_user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)"
    api_keys: list[str] = field(default_factory=list)
    paid_api_key: str | None = None
    openrouter_api_keys: list[str] = field(default_factory=list)
    deadline_monotonic: float | None = None
    focus_constraint: dict[str, Any] | None = None
    cycle3_local_hunt: Any | None = None
    executed_web_queries: set[str] = field(default_factory=set)
    cycle_web_search_counts: dict[int, int] = field(default_factory=dict)
    flora_polygons: list[dict[str, Any]] = field(default_factory=list)
    weather_checks: list[dict[str, Any]] = field(default_factory=list)
    spatial_anchor_points: list[dict[str, Any]] = field(default_factory=list)

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise asyncio.CancelledError("Investigation cancelled by user.")

    def remaining_seconds(self) -> float | None:
        if self.deadline_monotonic is None:
            return None
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def is_time_budget_low(self, reserve_s: float = 15.0) -> bool:
        rem = self.remaining_seconds()
        return rem is not None and rem <= reserve_s

    def call_timeout_seconds(
        self,
        *,
        floor_s: float = 10.0,
        ceiling_s: float = 65.0,
        reserve_s: float = 0.0,
        share: float = 1.0,
    ) -> float:
        """Strictly bounds every HTTP/Gemini call within the user's remaining time budget."""
        rem = self.remaining_seconds()
        if rem is None:
            return ceiling_s
        usable = max(6.0, (rem - reserve_s) * share)
        return min(ceiling_s, max(min(floor_s, usable), usable))

    def sub_deadline(
        self,
        max_s: float,
        *,
        reserve_s: float = 0.0,
        libre_max_s: float | None = None,
    ) -> float | None:
        """
        Return a deadline for an OPTIONAL sub-step (e.g., HD Pass 2 or tool loop).
        In Unlimited mode (`deadline_monotonic is None`), ALWAYS returns `None` so it never
        triggers a false `GeminiBudgetExceededError` or activates tight caps (32s/18s)
        on thinking models (`gemini-4-hydrogen`, `3.8-flash`, `3.6-flash`).
        """
        _ = libre_max_s
        if self.deadline_monotonic is None:
            return None
        now = time.monotonic()
        rem = self.deadline_monotonic - now
        if rem <= reserve_s + 12.0:
            return self.deadline_monotonic
        return min(now + max_s, self.deadline_monotonic - reserve_s)

    def resolve_cycle_stage(self) -> str:
        """Determine the exact stage of the 3-cycle funnel: 'region_city' -> 'district' -> 'street'."""
        fc_stage = (self.focus_constraint or {}).get("target_stage")
        if fc_stage == "city":
            return "region_city"
        if fc_stage == "district":
            return "district"
        if fc_stage == "street":
            return "street"
        if self.state.current_cycle <= 1:
            return "region_city"
        if self.state.current_cycle == 2:
            return "district"
        return "street"

    def effective_thinking(
        self,
        desired: ThinkingLevel,
        *,
        minimum: ThinkingLevel | None = None,
    ) -> ThinkingLevel:
        """Dynamically adjust thinking depth based on the chosen time budget and remaining time."""
        target = elevate_thinking_level(desired, minimum) if minimum is not None else desired
        budget = self.state.config.time_budget_seconds
        rem = self.remaining_seconds()

        if (rem is not None and rem <= 42.0) or (budget is not None and budget <= 60):
            return "low"
        if (rem is not None and rem <= 95.0) or (budget is not None and budget <= 120):
            return "low" if target == "low" else "medium"
        return target

    def build_handoff_context(self) -> str:
        """Factual summary injected automatically if an API key or model takes over mid-investigation."""
        parts: list[str] = [f"Active cycle: {self.state.current_cycle}/{self.state.config.max_cycles}"]
        if self.state.forensic_report:
            fr = self.state.forensic_report
            parts.append(f"Established forensic summary: {fr.summary[:280]}")
            if fr.ocr_strings:
                parts.append(f"Already extracted OCR strings: {', '.join(fr.ocr_strings[:10])}")
            if fr.causal_scene is not None:
                cs = fr.causal_scene
                cs_bits: list[str] = []
                if cs.camera_platform and cs.camera_platform != "unknown":
                    cs_bits.append(f"platform={cs.camera_platform}")
                if cs.scene_activity_narrative:
                    cs_bits.append(cs.scene_activity_narrative.strip()[:220])
                if cs.causal_geo_constraints:
                    cs_bits.append("constraints: " + "; ".join(c.strip() for c in cs.causal_geo_constraints[:3] if c.strip()))
                if cs.absent_expected_features:
                    cs_bits.append("absent: " + "; ".join(a.strip() for a in cs.absent_expected_features[:3] if a.strip()))
                if cs_bits:
                    parts.append(f"Causal scene summary: {' | '.join(cs_bits)}")
        if self.state.predefined_area is not None:
            pa = self.state.predefined_area
            parts.append(
                f"PREDEFINED AREA (TARGETED SEARCH): {pa.label} "
                f"({'City' if pa.area_type == 'city' else 'Region'}, center {pa.lat:.5f}, {pa.lng:.5f}, radius ±{pa.radius_m / 1000.0:.1f} km)."
            )
        if self.focus_constraint:
            fc = self.focus_constraint
            parts.append(
                f"USER-LOCKED ZONE ({fc.get('target_stage')}): {fc.get('focus_label')} "
                f"around ({fc.get('focus_lat')}, {fc.get('focus_lng')}), radius ±{fc.get('focus_radius_m')} m."
            )
        if self.state.web_searches:
            recent_q = [ws.query for ws in self.state.web_searches[-8:]]
            parts.append(f"Web searches already executed (do not repeat): {', '.join(recent_q)}")
        if self.spatial_anchor_points:
            anchor_lines: list[str] = []
            for pt in self.spatial_anchor_points[-8:]:
                try:
                    alat = float(pt["lat"])
                    alng_raw = pt.get("lng") if pt.get("lng") is not None else pt.get("lon")
                    if alng_raw is None:
                        continue
                    alng = float(alng_raw)
                except Exception:
                    continue
                asrc = str(pt.get("source") or "tool")
                albl = str(pt.get("label") or pt.get("name") or "anchor")[:48]
                anchor_lines.append(f"{albl} [{asrc}] ({alat:.5f}, {alng:.5f})")
            if anchor_lines:
                parts.append(f"Recent verified spatial anchor points: {'; '.join(anchor_lines)}")
        if self.state.candidates:
            c_txt = [
                f"{c.name} ({c.lat:.5f}, {c.lng:.5f}, ±{c.uncertainty_radius_m:.0f}m)"
                for c in self.state.candidates[-5:]
            ]
            parts.append(f"Already explored candidates: {'; '.join(c_txt)}")
        if self.state.verifications:
            v_txt = [f"{v.candidate_id}={v.visual_match_score}/100" for v in self.state.verifications[-5:]]
            parts.append(f"Visual verification scores obtained: {', '.join(v_txt)}")
        rem = self.remaining_seconds()
        if rem is not None:
            parts.append(f"Remaining time budget: {int(rem)}s.")
        if self.additional_images:
            extra_desc = [
                f"Photo #{idx + 2} ({img.item.filename}: {'EXACT SAME SPOT <= 30 m' if img.item.proximity == 'exact_spot' else 'AREA < 500 m'})"
                for idx, img in enumerate(self.additional_images)
            ]
            parts.append(f"Attached additional photos: {', '.join(extra_desc)}")
        return "\n".join(parts)

    def build_predefined_area_prompt_block(self, *, for_forensic: bool = False) -> str:
        """Build a strict directive when the user launches a Targeted Search on a region or city."""
        pa = self.state.predefined_area
        if pa is None:
            return ""
        kind_fr = "PREDEFINED CITY / MUNICIPALITY" if pa.area_type == "city" else "PREDEFINED REGION / AREA"
        bbox_txt = (
            f" | BBox extent [lng_min, lat_min, lng_max, lat_max] = "
            f"[{pa.bbox[0]:.4f}, {pa.bbox[1]:.4f}, {pa.bbox[2]:.4f}, {pa.bbox[3]:.4f}]"
            if pa.bbox and len(pa.bbox) == 4
            else ""
        )
        lines = [
            "",
            f"=== TARGETED SEARCH · {kind_fr} (ABSOLUTE ANALYST CONSTRAINT) ===",
            f"- Imposed area: {pa.label}",
            f"- Center: ({pa.lat:.5f}, {pa.lng:.5f}) | Coverage radius: ±{pa.radius_m / 1000.0:.1f} km{bbox_txt}",
        ]
        if for_forensic:
            lines.append(
                "- FORENSIC DIRECTIVE: the photo (or photo stack) was taken STRICTLY inside this area. "
                "Prioritize extracting locally discriminating clues (local business signs, street/district names, "
                "typical street furniture/transit, building styles or materials specific to this sector, local topography). "
                "Anchor `initial_region_hints` and your geographic footprints exclusively within this area."
            )
        else:
            if pa.area_type == "city":
                lines.append(
                    "- CITY TRIANGULATION DIRECTIVE: DO NOT waste time identifying the country or city — the target "
                    f"IS STRICTLY inside **{pa.label}**. Focus 100% of searches (DDG, Nominatim, Overpass) on "
                    "identifying the exact DISTRICT, intersection, or STREET within this city. "
                    "ANY candidate outside this city is STRICTLY FORBIDDEN."
                )
            else:
                lines.append(
                    f"- REGION TRIANGULATION DIRECTIVE: the target is STRICTLY inside **{pa.label}**. "
                    "Focus 100% of searches (DDG, Nominatim, Overpass) on cities, towns, roads, and "
                    "sectors belonging to this region. ANY candidate outside this region is STRICTLY FORBIDDEN."
                )
        return "\n".join(lines) + "\n"

    def gemini_all_image_parts(self) -> list[types.Part]:
        """Return [PHOTO #1 (primary), PHOTO #2, ...] ready for multimodal Gemini (2048 px)."""
        parts = [types.Part.from_bytes(data=self.gemini_image_bytes, mime_type="image/jpeg")]
        for extra in self.additional_images:
            parts.append(types.Part.from_bytes(data=extra.gemini_bytes, mime_type="image/jpeg"))
        return parts

    def gemini_tool_loop_image_parts(self, max_side: int = GEMINI_TOOL_LOOP_MAX_SIDE_PX) -> list[types.Part]:
        """
        Return images resized to <= 1536 px for the multi-turn tool loop
        (nearly halves visual tokens re-sent on each round without loss after HD Forensics).
        """
        parts = [
            types.Part.from_bytes(
                data=resize_jpeg_bytes_max_side(self.gemini_image_bytes, max_side=max_side),
                mime_type="image/jpeg",
            )
        ]
        for extra in self.additional_images:
            parts.append(
                types.Part.from_bytes(
                    data=resize_jpeg_bytes_max_side(extra.gemini_bytes, max_side=max_side),
                    mime_type="image/jpeg",
                )
            )
        return parts

    def build_additional_images_prompt_block(self, *, for_forensic: bool = False) -> str:
        """Build strict geographic directives for leveraging additional photos."""
        if not self.additional_images:
            return ""
        lines = [
            "\n=== ADDITIONAL PHOTOS PROVIDED BY THE ANALYST (MULTI-VIEW TRIANGULATION) ===",
            "IMAGE #1 = Primary target photo to geolocate.",
        ]
        for idx, extra in enumerate(self.additional_images, start=2):
            if extra.item.proximity == "exact_spot":
                rel_desc = (
                    "TAKEN AT THE EXACT SAME SPOT (<= 30 m — different angle, zoom, or adjacent facade of the EXACT same GPS point)"
                )
            else:
                rel_desc = (
                    "TAKEN WITHIN A 500 M RADIUS (< 500 m around the primary photo — same neighborhood / adjacent streets)"
                )
            gps_note = ""
            if extra.item.exif and extra.item.exif.gps_lat is not None and extra.item.exif.gps_lng is not None:
                gps_note = (
                    f" | EXIF GPS present: ({extra.item.exif.gps_lat:.6f}, {extra.item.exif.gps_lng:.6f})"
                )
            lines.append(f"IMAGE #{idx} [{extra.item.filename}]: {rel_desc}.{gps_note}")

        if for_forensic:
            lines.append(
                "MULTI-PHOTO FORENSIC DIRECTIVE:\n"
                "- Extract ALL visible clues from IMAGE #1 AND from the ADDITIONAL IMAGES (#2+).\n"
                "- `bbox_2d` [ymin, xmin, ymax, xmax] must remain strictly referenced to IMAGE #1; "
                "for a clue coming from an additional image, prefix its label with `[Photo #2]` (or `#3`...) "
                "and leave `bbox_2d: null`.\n"
                "- Merge their OCR texts, business signs, road signs, flora, terrain, and regional footprints to "
                "tighten the intersection immediately!"
            )
        else:
            lines.append(
                "MULTI-PHOTO GEOLOCATION DIRECTIVE:\n"
                "- For any photo marked `EXACT SAME SPOT (<= 30 m)`: all buildings/signs/roads across both "
                "images coexist at the EXACT same GPS point (Overpass `around:40` queries).\n"
                "- For any photo marked `WITHIN A 500 M RADIUS`: use its signs, landmarks, roads, or buildings to "
                "triangulate by proximity (`around:500` in Overpass QL) and eliminate any street that lacks the elements "
                "of the other photo within 500 m! The final coordinates remain centered on IMAGE #1."
            )
        return "\n".join(lines) + "\n"

    def emit(
        self,
        event_type: SSEEventType,
        payload: dict[str, Any],
        *,
        agent: str,
        cycle: int | None = None,
    ) -> None:
        self.event_bus.emit(
            event_type,
            payload,
            agent=agent,
            cycle=cycle if cycle is not None else self.state.current_cycle,
        )

    def make_model_switch_callback(self, agent_name: str) -> Callable[[str, str, str, int | None, float | None], None]:
        """Create an anti-spam callback: only emit model_switched on an actual active-model transition."""

        def _on_switch(
            from_model: str,
            to_model: str,
            reason: str,
            http_status: int | None,
            retry_after_s: float | None,
        ) -> None:
            previous = self.state.active_reasoning_model
            if to_model == previous:
                return
            self.state.active_reasoning_model = to_model
            self.emit(
                "model_switched",
                {
                    "from_model": previous or from_model,
                    "to_model": to_model,
                    "reason": reason,
                    "http_status": http_status,
                    "retry_after_s": retry_after_s,
                },
                agent=agent_name,
            )

        return _on_switch


class BaseAgent:
    """Common base class for all GEOINT agents."""

    name: str = "BaseAgent"
