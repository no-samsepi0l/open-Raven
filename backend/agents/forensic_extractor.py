"""Agent 1: ForensicExtractorAgent — EXIF extraction, 2-pass exhaustive forensic inventory & [0, 1000] bounding boxes."""

from __future__ import annotations

from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, BaseAgent
from backend.prompts.forensic_prompt import (
    build_forensic_system_instruction,
    build_forensic_user_prompt,
    build_micro_sweep_prompt,
)
from backend.schemas.investigation import (
    BoundingBox,
    ClueCategory,
    ClueFootprintZone,
    EnvironmentType,
    ExifMetadata,
    ForensicReport,
    GeoZone,
    UrbanScale,
    VisualClue,
)
from backend.tools.image_utils import build_exhaustiveness_inspection_sheet, build_high_res_bbox_crops_strip
from backend.tools.local_ocr import extract_ocr_from_image_async, extract_ocr_on_crops_async, is_local_ocr_available
from backend.tools.spatial_intersection import compute_clue_zone_intersections

_TEXT_CLUE_CATEGORIES: frozenset[str] = frozenset(
    {"business_sign", "road_sign", "license_plate", "language_script", "reflection_interior", "transit", "other"}
)


class _RawClueFootprintZone(BaseModel):
    label: str
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    radius_km: float = Field(default=150.0, ge=1.0, le=6000.0)
    specificity_weight: float = Field(default=0.75, ge=0.1, le=1.0)


class _RawVisualClue(BaseModel):
    category: ClueCategory = "other"
    label: str
    description: str
    ocr_text: str | None = None
    geo_implication: str
    confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    bbox_2d: list[int] | None = Field(
        default=None,
        description="Gemini normalized bounding box [ymin, xmin, ymax, xmax] on the [0, 1000] scale of the full image.",
    )
    regional_zones: list[_RawClueFootprintZone] = Field(
        default_factory=list,
        description="1 to 2 geographic zones where this specific feature is typical (for intersection calculation).",
    )


class _RawClueOcrUpdate(BaseModel):
    clue_id: str
    ocr_text: str


class _RawMicroSweepOutput(BaseModel):
    additional_clues: list[_RawVisualClue] = Field(default_factory=list)
    clue_ocr_updates: list[_RawClueOcrUpdate] = Field(default_factory=list)
    refined_ocr_strings: list[str] = Field(default_factory=list)
    micro_details: list[str] = Field(default_factory=list)


_RawZoomOcrOutput = _RawMicroSweepOutput


class _RawForensicOutput(BaseModel):
    summary: str
    environment_type: EnvironmentType = "unknown"
    urban_scale: UrbanScale = "unknown"
    plausible_secondary_cities: list[str] = Field(default_factory=list)
    franchise_or_chain_brands: list[str] = Field(default_factory=list)
    reverse_search_queries: list[str] = Field(default_factory=list)
    anti_urban_bias_note: str | None = None
    estimated_hemisphere: Literal["north", "south", "unknown"] = "unknown"
    estimated_sun_azimuth_deg: float | None = None
    estimated_camera_heading_deg: float | None = None
    road_azimuth_deg: float | None = None
    road_curve_ahead: Literal["straight", "left", "right", "unknown"] = "unknown"
    horizon_max_angle_deg: float | None = Field(default=None, ge=0.0, le=60.0)
    horizon_profile_shape: Literal[
        "flat",
        "rising_left_to_right",
        "rising_right_to_left",
        "central_peak",
        "valley_u",
        "ridge_wall",
        "unknown",
    ] = "unknown"
    driving_side: Literal["left", "right", "unknown"] = "unknown"
    detected_languages: list[str] = Field(default_factory=list)
    ocr_strings: list[str] = Field(default_factory=list)
    initial_region_hints: list[str] = Field(default_factory=list)
    clues: list[_RawVisualClue] = Field(default_factory=list)


def _bbox_iou(a: BoundingBox | None, b: BoundingBox | None) -> float:
    if a is None or b is None:
        return 0.0
    iy0 = max(a.ymin, b.ymin)
    ix0 = max(a.xmin, b.xmin)
    iy1 = min(a.ymax, b.ymax)
    ix1 = min(a.xmax, b.xmax)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0.0
    inter = float((iy1 - iy0) * (ix1 - ix0))
    area_a = float(max(1, (a.ymax - a.ymin) * (a.xmax - a.xmin)))
    area_b = float(max(1, (b.ymax - b.ymin) * (b.xmax - b.xmin)))
    return inter / max(1.0, area_a + area_b - inter)


def _normalize_label(text: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in text).split())


def _convert_raw_clue(raw_clue: _RawVisualClue, clue_id: str) -> VisualClue:
    bbox = BoundingBox.from_raw_box(raw_clue.bbox_2d)
    zones = [
        ClueFootprintZone(
            label=z.label.strip(),
            center_lat=round(float(z.center_lat), 5),
            center_lng=round(float(z.center_lng), 5),
            radius_km=max(1.0, round(float(z.radius_km), 1)),
            specificity_weight=round(float(z.specificity_weight), 2),
        )
        for z in raw_clue.regional_zones[:3]
        if z.label.strip()
    ]
    return VisualClue(
        id=clue_id,
        category=raw_clue.category,
        label=raw_clue.label.strip(),
        description=raw_clue.description.strip(),
        ocr_text=raw_clue.ocr_text.strip() if raw_clue.ocr_text and raw_clue.ocr_text.strip() else None,
        geo_implication=raw_clue.geo_implication.strip(),
        confidence=round(float(raw_clue.confidence), 3),
        bbox=bbox,
        regional_zones=zones,
    )


class ForensicExtractorAgent(BaseAgent):
    """Analyze the EXIF-transposed image + raw EXIF in 2 passes (global + 6-zone HD mosaic) to extract maximum clues."""

    name = "ForensicExtractorAgent"

    async def run(self, ctx: AgentContext, exif: ExifMetadata) -> ForensicReport:
        ctx.check_cancelled()
        ctx.state.exif = exif
        ctx.emit("exif_extracted", exif.model_dump(mode="json"), agent=self.name)

        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": "Fast forensic inventory & bounding boxes [0, 1000]",
                "model": ctx.state.config.fast_model,
                "thinking_level": "low",
                "message": (
                    "Multi-layer mechanical extraction on fast model (signs, OCR, road markings, architecture, "
                    "vehicles, vegetation) — 100% of strong model quota reserved for geographic triangulation."
                ),
            },
            agent=self.name,
        )

        image_part = types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg")
        all_image_parts = ctx.gemini_all_image_parts()
        user_prompt = (
            build_forensic_user_prompt(exif)
            + ctx.build_predefined_area_prompt_block(for_forensic=True)
            + ctx.build_additional_images_prompt_block(for_forensic=True)
        )

        # Track 3 (Smart role splitting):
        # Forensic inventory & bounding boxes run on `role="fast"` (e.g. 3.5-flash-lite, near-zero 503s
        # and separate quota), so we NEVER consume or trigger 503s on Hydrogen / 3.8-Flash before
        # the critical geographic reasoning stage (`GeoHypothesizerAgent` + Venn).
        budget_s = ctx.state.config.time_budget_seconds
        pass1_slot_cap = 22.0 if (budget_s is not None and budget_s <= 120) else 32.0

        raw_output, model_used = await ctx.gateway.generate_structured(
            contents=[*all_image_parts, user_prompt],
            response_schema=_RawForensicOutput,
            config=ctx.state.config,
            role="fast",
            system_instruction=build_forensic_system_instruction(),
            thinking_level="low",
            max_output_tokens=16384,
            api_keys=ctx.api_keys,
            paid_api_key=ctx.paid_api_key,
            openrouter_api_keys=ctx.openrouter_api_keys,
            timeout_override_s=pass1_slot_cap,
            deadline_monotonic=ctx.deadline_monotonic,
            handoff_context=ctx.build_handoff_context(),
            on_model_switch=None,
        )
        ctx.check_cancelled()

        clues: list[VisualClue] = []
        for raw_clue in raw_output.clues:
            if not raw_clue.label.strip():
                continue
            cand_clue = _convert_raw_clue(raw_clue, f"clue_{len(clues) + 1:02d}")
            # Avoid only exact duplicates from Pass 1
            duplicate = next(
                (
                    ex
                    for ex in clues
                    if ex.category == cand_clue.category
                    and _bbox_iou(ex.bbox, cand_clue.bbox) >= 0.72
                    and _normalize_label(ex.label) == _normalize_label(cand_clue.label)
                ),
                None,
            )
            if duplicate is None:
                clues.append(cand_clue)
                ctx.emit("clue_detected", cand_clue.model_dump(mode="json"), agent=self.name)

        ocr_seen: list[str] = []
        for text in list(raw_output.ocr_strings) + [c.ocr_text for c in clues if c.ocr_text]:
            clean = text.strip()
            if clean and clean not in ocr_seen:
                ocr_seen.append(clean)

        summary_text = raw_output.summary.strip()

        # Systematic Pass 2 on any real photo (>= 640px) only if enough time budget remains (>= 42s)
        # so GeoHypothesizerAgent is never starved of investigation time under tight budgets (30s-60s)!
        can_run_micro_sweep = (
            bool(ctx.full_res_image_bytes)
            and max(exif.width, exif.height) >= 640
            and not ctx.is_time_budget_low(reserve_s=42.0)
        )
        if can_run_micro_sweep and ctx.full_res_image_bytes:
            priority_boxes = [
                (c.label, c.bbox.ymin, c.bbox.xmin, c.bbox.ymax, c.bbox.xmax)
                for c in sorted(clues, key=lambda item: item.confidence)
                if c.bbox is not None and c.category in _TEXT_CLUE_CATEGORIES
            ]
            # Dedicated HD multi-crop strip for the top 9 text/sign/plate boxes (with automatic mirror flip on reflections!)
            hd_crop_boxes = [
                (
                    c.label,
                    c.bbox.ymin,
                    c.bbox.xmin,
                    c.bbox.ymax,
                    c.bbox.xmax,
                    c.category == "reflection_interior",
                )
                for c in sorted(
                    [cl for cl in clues if cl.bbox is not None and cl.category in _TEXT_CLUE_CATEGORIES],
                    key=lambda item: (0 if item.category == "reflection_interior" else 1, item.confidence),
                )[:9]
                if c.bbox is not None
            ]
            sheet_bytes = build_exhaustiveness_inspection_sheet(
                ctx.full_res_image_bytes,
                priority_boxes=priority_boxes,
            )
            crops_strip_bytes = (
                build_high_res_bbox_crops_strip(ctx.full_res_image_bytes, hd_crop_boxes)
                if hd_crop_boxes
                else None
            )

            # Local optical OCR via RapidOCR (PP-OCRv6 ONNX, $0 CPU) on HD crops / storefront reflections
            local_ocr_hits: list[dict[str, object]] = []
            if is_local_ocr_available():
                try:
                    if hd_crop_boxes:
                        local_ocr_hits = await extract_ocr_on_crops_async(
                            ctx.full_res_image_bytes,
                            hd_crop_boxes,
                            min_score=0.55,
                            max_crops=6,
                        )
                    else:
                        local_ocr_hits = await extract_ocr_from_image_async(
                            ctx.full_res_image_bytes,
                            try_mirror=False,
                            min_score=0.62,
                        )
                    for hit in local_ocr_hits:
                        txt_val = str(hit.get("text") or "").strip()
                        sc_val = float(hit.get("score") or 0.0)
                        if txt_val and sc_val >= 0.72 and txt_val not in ocr_seen:
                            ocr_seen.append(txt_val)
                except Exception:
                    local_ocr_hits = []

            if sheet_bytes or crops_strip_bytes:
                existing_compact = [
                    {
                        "id": c.id,
                        "category": c.category,
                        "label": c.label,
                        "ocr": c.ocr_text,
                        "bbox": c.bbox.as_list() if c.bbox else None,
                    }
                    for c in clues
                ]
                micro_contents: list[object] = [image_part]
                if sheet_bytes:
                    micro_contents.append(types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg"))
                if crops_strip_bytes:
                    micro_contents.append(types.Part.from_bytes(data=crops_strip_bytes, mime_type="image/jpeg"))
                local_ocr_hint = ""
                if local_ocr_hits:
                    formatted_hits = ", ".join(
                        f"'{h['text']}' ({int(round(float(h['score']) * 100))}%"
                        f"{' · mirrored' if h.get('mirrored') else ''})"
                        for h in local_ocr_hits[:10]
                    )
                    local_ocr_hint = (
                        f"\nLOCAL OPTICAL OCR READING (RapidOCR PP-OCRv6 on HD crops): {formatted_hits}. "
                        "Visually verify and confirm these exact texts in `clue_ocr_updates` / `refined_ocr_strings`."
                    )
                micro_contents.append(
                    build_micro_sweep_prompt(existing_compact)
                    + (
                        "\nNOTE: An additional zoomed HD crops strip (with horizontal mirror 'MIR:' "
                        "already applied to storefront reflections) is attached — use it to read exact texts."
                        if crops_strip_bytes
                        else ""
                    )
                    + local_ocr_hint
                )
                try:
                    micro_deadline = ctx.sub_deadline(20.0, reserve_s=32.0, libre_max_s=38.0)
                    micro_out, _ = await ctx.gateway.generate_structured(
                        contents=micro_contents,
                        response_schema=_RawMicroSweepOutput,
                        config=ctx.state.config,
                        role="fast",
                        system_instruction=(
                            "You are an OSINT/GEOINT micro-detail forensic inspector. "
                            "Extract all missed visual features and decipher distant, vertical, "
                            "right-to-left, or storefront-reflected texts without inventing anything. "
                            "Write all labels, descriptions, geographic implications, and micro-details in clear, concise English "
                            "(preserving original native OCR/sign text verbatim)."
                        ),
                        thinking_level="low",
                        max_output_tokens=16384,
                        api_keys=ctx.api_keys,
                        paid_api_key=ctx.paid_api_key,
                        openrouter_api_keys=ctx.openrouter_api_keys,
                        timeout_override_s=18.0,
                        deadline_monotonic=micro_deadline,
                        on_model_switch=None,
                    )
                    ctx.check_cancelled()

                    # 1. Apply HD OCR updates to existing clues
                    clues_by_id = {c.id: c for c in clues}
                    for upd in micro_out.clue_ocr_updates:
                        target = clues_by_id.get(upd.clue_id.strip())
                        clean_ocr = upd.ocr_text.strip()
                        if target is not None and clean_ocr:
                            target.ocr_text = clean_ocr
                            if clean_ocr not in ocr_seen:
                                ocr_seen.append(clean_ocr)

                    # 2. Merge new non-redundant micro-clues
                    for raw_extra in micro_out.additional_clues:
                        if not raw_extra.label.strip():
                            continue
                        extra_clue = _convert_raw_clue(raw_extra, f"clue_{len(clues) + 1:02d}")
                        norm_extra = _normalize_label(extra_clue.label)

                        overlapping = next(
                            (
                                ex
                                for ex in clues
                                if (
                                    _bbox_iou(ex.bbox, extra_clue.bbox) >= 0.58
                                    and (ex.category == extra_clue.category or bool(ex.ocr_text and ex.ocr_text == extra_clue.ocr_text))
                                )
                                or (norm_extra and norm_extra == _normalize_label(ex.label) and _bbox_iou(ex.bbox, extra_clue.bbox) >= 0.25)
                            ),
                            None,
                        )
                        if overlapping is not None:
                            if extra_clue.ocr_text and not overlapping.ocr_text:
                                overlapping.ocr_text = extra_clue.ocr_text
                            if extra_clue.regional_zones and not overlapping.regional_zones:
                                overlapping.regional_zones = extra_clue.regional_zones
                            if extra_clue.confidence > overlapping.confidence:
                                overlapping.confidence = extra_clue.confidence
                            continue

                        clues.append(extra_clue)
                        if extra_clue.ocr_text and extra_clue.ocr_text not in ocr_seen:
                            ocr_seen.append(extra_clue.ocr_text)
                        ctx.emit("clue_detected", extra_clue.model_dump(mode="json"), agent=self.name)

                    for txt in micro_out.refined_ocr_strings:
                        clean = txt.strip()
                        if clean and clean not in ocr_seen:
                            ocr_seen.append(clean)
                    if micro_out.micro_details:
                        summary_text += " | HD micro-details: " + "; ".join(micro_out.micro_details[:4])
                except Exception:
                    pass

        # Deterministic multi-clue spatial intersection across ALL extracted clues (Pass 1 + Pass 2)
        convergence_zones = compute_clue_zone_intersections(clues, top_k=3)
        if convergence_zones:
            top_cz = convergence_zones[0]
            cz_geo = GeoZone(
                level="region" if top_cz.effective_radius_km > 35.0 else "district",
                label=f"Intersection {top_cz.matched_clues_count}/{top_cz.total_zoned_clues} clues · {top_cz.label}",
                center_lat=top_cz.center_lat,
                center_lng=top_cz.center_lng,
                radius_km=max(1.0, top_cz.effective_radius_km),
            )
            ctx.state.zone_history.append(cz_geo)
            ctx.emit(
                "map_zone_updated",
                {"zone": cz_geo.model_dump(mode="json"), "convergence": top_cz.model_dump(mode="json")},
                agent=self.name,
            )

        # Fall back to EXIF compass heading if Gemini did not estimate the camera heading
        cam_heading = raw_output.estimated_camera_heading_deg
        if cam_heading is None and exif.gps_img_direction_deg is not None:
            cam_heading = exif.gps_img_direction_deg

        secondary_cities = [c.strip() for c in raw_output.plausible_secondary_cities if c.strip()][:8]
        chain_brands = [b.strip() for b in raw_output.franchise_or_chain_brands if b.strip()][:6]
        for c in clues:
            if c.category == "business_sign" and c.ocr_text:
                clean_b = c.ocr_text.strip()
                if 2 <= len(clean_b) <= 32 and clean_b not in chain_brands and len(chain_brands) < 8:
                    chain_brands.append(clean_b)

        merged_hints = [hint.strip() for hint in raw_output.initial_region_hints if hint.strip()]
        for rq in raw_output.reverse_search_queries[:2]:
            if rq.strip():
                merged_hints.append(f"[reverse_query] {rq.strip()}")

        report = ForensicReport(
            summary=summary_text,
            environment_type=raw_output.environment_type,
            urban_scale=raw_output.urban_scale,
            plausible_secondary_cities=secondary_cities,
            franchise_or_chain_brands=chain_brands,
            anti_urban_bias_note=raw_output.anti_urban_bias_note.strip() if raw_output.anti_urban_bias_note else None,
            estimated_hemisphere=raw_output.estimated_hemisphere,
            estimated_sun_azimuth_deg=raw_output.estimated_sun_azimuth_deg,
            estimated_camera_heading_deg=cam_heading,
            road_azimuth_deg=raw_output.road_azimuth_deg,
            road_curve_ahead=raw_output.road_curve_ahead,
            horizon_max_angle_deg=raw_output.horizon_max_angle_deg,
            horizon_profile_shape=raw_output.horizon_profile_shape if raw_output.horizon_profile_shape != "unknown" else None,
            driving_side=raw_output.driving_side,
            detected_languages=[lang.strip() for lang in raw_output.detected_languages if lang.strip()],
            ocr_strings=ocr_seen,
            clues=clues,
            convergence_zones=convergence_zones,
            initial_region_hints=merged_hints,
            model_used=model_used,
        )
        ctx.state.forensic_report = report

        # Synchronize all clues (with and without bbox, including Pass 2 updated OCR)
        ctx.emit(
            "bbox_ready",
            {
                "scale": 1000,
                "count": sum(1 for c in clues if c.bbox is not None),
                "total_clues": len(clues),
                "clues": [c.model_dump(mode="json") for c in clues],
            },
            agent=self.name,
        )
        return report
