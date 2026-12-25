"""Agent 1: ForensicExtractorAgent — EXIF extraction, 2-pass exhaustive forensic inventory & [0, 1000] bounding boxes."""

from __future__ import annotations

import asyncio
import logging
import re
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
    CausalSceneReconstruction,
    ClueCategory,
    ClueFootprintZone,
    EnvironmentType,
    ExifMetadata,
    ForensicReport,
    GeoZone,
    UrbanScale,
    VisualClue,
)
from backend.tools.image_utils import (
    build_exhaustiveness_inspection_sheet,
    build_hd_quadrant_crops,
    build_high_res_bbox_crops_strip,
)
from backend.tools.local_ocr import extract_ocr_from_image_async, extract_ocr_on_crops_async, is_local_ocr_available
from backend.tools.spatial_intersection import compute_clue_zone_intersections

logger = logging.getLogger(__name__)

_TEXT_CLUE_CATEGORIES: frozenset[str] = frozenset(
    {"business_sign", "road_sign", "license_plate", "language_script", "reflection_interior", "transit", "other"}
)

_PASS2_CATEGORY_PRIORITY: dict[str, int] = {
    "reflection_interior": 0,
    "road_sign": 1,
    "license_plate": 2,
    "business_sign": 3,
    "street_furniture": 4,
    "bollard": 5,
    "utility_pole": 6,
    "road_marking": 7,
    "drainage_curb": 8,
    "building_fixture": 9,
    "architecture": 10,
    "language_script": 11,
    "transit": 12,
}

_PASS2_CROP_CATEGORIES: frozenset[str] = frozenset(_PASS2_CATEGORY_PRIORITY.keys()) | _TEXT_CLUE_CATEGORIES

# Deterministic high-precision filters to drop zero-GEOINT filler / UI artifacts and neutralize misleading global decoys
_UI_ARTIFACT_RE = re.compile(
    r"\b("
    r"google street view|street\s?view\s+(?:arrow|oval|chevron|navigation|watermark|copyright|car|blur|stitch)|"
    r"©\s*google|20\d\d\s+google|copyright\s+watermark|3\s*[x×]\s*3\s*(?:crop\s+)?grid|"
    r"crop\s+grid|grid\s+overlay|screenshot\s+(?:ui|overlay|bar|frame)|"
    r"camera\s+(?:stitch|blur|glare|timestamp)|dashboard\s+reflection|car\s+hood\s+blur"
    r")\b",
    re.IGNORECASE,
)
_PURE_SKY_FILLER_RE = re.compile(
    r"\b(blue\s+sky|clear\s+sky|cloudy\s+sky|overcast\s+sky|partly\s+cloudy|white\s+clouds|"
    r"fluffy\s+clouds|daylight|sunny\s+(?:sky|day|weather)|bright\s+sky|sky\s+with\s+clouds)\b",
    re.IGNORECASE,
)
_SHADOW_OR_HORIZON_SIGNAL_RE = re.compile(
    r"\b(shadow|azimuth|elevation|hemisphere|north|south|east|west|sun\s+angle|mountain|ridge|peak|valley|coast|sea|ocean|horizon)\b",
    re.IGNORECASE,
)
_GENERIC_SURFACE_FILLER_RE = re.compile(
    r"^(?:green\s+)?(?:grass|lawn|mowed\s+lawn|plain\s+asphalt|asphalt\s+road|paved\s+road|paved\s+street|"
    r"empty\s+road|grey\s+asphalt|sidewalk|pedestrian|walking\s+person|person\s+walking|people\s+walking|trees?|green\s+trees?)$",
    re.IGNORECASE,
)
_DIAGNOSTIC_VEHICLE_SIGNAL_RE = re.compile(
    r"\b(plate|eu\s+band|blue\s+strip|euro|us\s+plate|california|tall\s+plate|wide\s+plate|yellow\s+plate|"
    r"green\s+plate|steering|rhd|lhd|right-hand|left-hand|driving\s+side|taxi|cab|police|gendarmerie|polizia|"
    r"carabinieri|ambulance|postal|post\s+office|la\s+poste|dhl|ups|bus|tram|trolley|tuk|rikshaw|rickshaw|"
    r"kei\s+car|lada|dacia|renault|peugeot|citroen|citroën|fiat|seat|skoda|škoda|maruti|suzuki|holden|"
    r"pickup|f-150|silverado|ram\s+1500|scooter|moped|vespa|tractor|license|registration|sticker|bumper\s+sticker|"
    r"commercial\s+van|livery|logo|phone|url|\.fr|\.de|\.it|\.es|\.uk|\.pl|\.nl|\.cz|\.jp|\.au|\.ca)\b",
    re.IGNORECASE,
)
_GLOBAL_BRAND_DECOY_RE = re.compile(
    r"\b(coca[\s-]?cola|pepsi|mcdonald'?s|burger\s+king|kfc|starbucks|subway|shell|bp|esso|nike|adidas|"
    r"apple\s+store|samsung|range\s+rover|land\s+rover|bmw|mercedes|audi|volkswagen|tesla|toyota|honda|ford|nissan)\b",
    re.IGNORECASE,
)
_ORNAMENTAL_PLANT_RE = re.compile(
    r"\b(potted|flower\s?pot|planter\s+box|in\s+a\s+pot|container\s+plant|balcony\s+plant|ornamental\s+potted)\b",
    re.IGNORECASE,
)
_FIXED_HIGH_SIGNAL_CATEGORIES: frozenset[str] = frozenset(
    {
        "business_sign",
        "road_sign",
        "license_plate",
        "bollard",
        "utility_pole",
        "street_furniture",
        "drainage_curb",
        "architecture",
        "building_fixture",
        "road_marking",
        "landmark",
        "transit",
        "language_script",
        "reflection_interior",
    }
)


def _is_useless_or_noise_clue(clue: VisualClue) -> bool:
    """
    Deterministically discard capture/UI artifacts and zero-GEOINT filler clues so they
    never clutter the inventory or dilute spatial intersection, while preserving ALL real cues.
    """
    label = clue.label.strip()
    desc = clue.description.strip()
    geo = clue.geo_implication.strip()
    combined = f"{label} {desc} {geo}"

    # 1. Always reject UI/screenshot overlays & Street View watermarks/arrows
    if _UI_ARTIFACT_RE.search(combined):
        return True
    if clue.ocr_text and _UI_ARTIFACT_RE.search(clue.ocr_text):
        return True

    # Never drop clues that carry legitimate OCR text or belong to core fixed infrastructure
    if clue.ocr_text and clue.ocr_text.strip() and clue.ocr_text.strip().lower() not in ("[illegible]", "illegible", "none", "n/a"):
        return False

    # 2. Pure sky/cloud/weather filler with no shadow azimuth or horizon/topography measurement
    if clue.category in ("atmosphere_camera", "sun_shadow", "other"):
        if _PURE_SKY_FILLER_RE.search(combined) and not _SHADOW_OR_HORIZON_SIGNAL_RE.search(combined):
            return True

    # 3. Pure generic vehicle filler (no plate, steering side, livery, or regional model cue)
    if clue.category == "vehicle" and not _DIAGNOSTIC_VEHICLE_SIGNAL_RE.search(combined):
        return True

    # 4. Generic surface/pedestrian/grass filler outside fixed high-signal categories
    if clue.category not in _FIXED_HIGH_SIGNAL_CATEGORIES:
        if _GENERIC_SURFACE_FILLER_RE.match(label) and clue.confidence < 0.8:
            return True

    return False


def _sanitize_misleading_clue_zones(clue: VisualClue) -> None:
    """
    Prevent globally ubiquitous brands or potted/ornamental plants from stamping bogus narrow
    regional_zones onto the spatial convergence intersection.
    """
    if not clue.regional_zones:
        return
    blob = f"{clue.label} {clue.ocr_text or ''} {clue.description}"
    if clue.category == "vegetation" and _ORNAMENTAL_PLANT_RE.search(blob):
        clue.regional_zones = []
        return
    if clue.category in ("vehicle", "business_sign") and _GLOBAL_BRAND_DECOY_RE.search(blob):
        # Keep zones ONLY if a non-global local clue (local script, phone code, plate format) is also present
        if not re.search(r"\b(plate|phone|street|via|rue|strasse|straße|avenue|local|french|italian|german|japanese|cyrillic)\b", blob, re.IGNORECASE):
            clue.regional_zones = []


def _pass2_box_sort_key(clue: VisualClue) -> tuple[int, int, float, float]:
    """Prioritize high-value forensic categories and readable mid-sized boxes over blurry low-confidence junk."""
    cat_rank = _PASS2_CATEGORY_PRIORITY.get(clue.category, 20)
    if clue.bbox is None:
        return (cat_rank, 2, 0.0, -clue.confidence)
    bw = max(1, clue.bbox.xmax - clue.bbox.xmin)
    bh = max(1, clue.bbox.ymax - clue.bbox.ymin)
    area = float(bw * bh)
    # Prefer readable boxes (600..250000 in [0..1000]^2) rather than tiny unreadable specks or full-frame boxes
    is_readable_band = 0 if 600.0 <= area <= 250_000.0 else 1
    return (cat_rank, is_readable_band, -min(area, 180_000.0), -float(clue.confidence))


def _is_high_conf_clean_ascii_ocr(text: str) -> bool:
    """Guard against RapidOCR CJK/symbol hallucinations when Pass 2 VLM validation did not run."""
    clean = text.strip()
    if len(clean) < 2:
        return False
    if not all(32 <= ord(ch) <= 126 for ch in clean):
        return False
    alnum_cnt = sum(1 for ch in clean if ch.isalnum())
    return alnum_cnt >= 2 and (alnum_cnt / float(len(clean))) >= 0.5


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
    contradiction_alerts: list[str] = Field(
        default_factory=list,
        description="Explicit infrastructure-vs-mobile-object contradictions (e.g., foreign/US plate on a car in Europe).",
    )
    corrected_region_hints: list[str] = Field(
        default_factory=list,
        description="Corrected country/region hints if Pass 2 fixed-infrastructure evidence contradicts Pass 1.",
    )


_RawZoomOcrOutput = _RawMicroSweepOutput


class _RawForensicOutput(BaseModel):
    # CRITICAL FOR FLASH-LITE (non-thinking autoregressive JSON):
    # Place `clues` FIRST so the model dedicates peak visual attention to exhaustive atomic extraction
    # BEFORE writing summary/causal metadata (grounded directly in the clues it just observed).
    clues: list[_RawVisualClue] = Field(default_factory=list)
    ocr_strings: list[str] = Field(default_factory=list)
    detected_languages: list[str] = Field(default_factory=list)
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
    initial_region_hints: list[str] = Field(default_factory=list)
    causal_scene: CausalSceneReconstruction | None = None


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
                "step": "HD forensic inventory & 4-quadrant micro-sweep [0, 1000]",
                "model": ctx.state.config.fast_model,
                "thinking_level": "minimal",
                "message": (
                    "Exhaustive multi-layer visual extraction on fast model (minimal thinking) + "
                    "4 separate HD quadrant crops for maximum clue recall."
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
            thinking_level="minimal",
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
            if _is_useless_or_noise_clue(cand_clue):
                continue
            _sanitize_misleading_clue_zones(cand_clue)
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
            if clean and not _UI_ARTIFACT_RE.search(clean) and clean not in ocr_seen:
                ocr_seen.append(clean)

        summary_text = raw_output.summary.strip()

        # Systematic Pass 2 (4 separate full-resolution HD quadrant images + priority crops strip)
        # on any real photo (>= 480px). Use a lean reserve (14s when Pass 1 yielded < 14 clues, 22s otherwise)
        # so 60s runs reliably receive the 4-quadrant HD sweep without starving GeoHypothesizerAgent!
        pass2_reserve_s = 14.0 if len(clues) < 14 else 22.0
        can_run_micro_sweep = (
            bool(ctx.full_res_image_bytes)
            and max(exif.width, exif.height) >= 480
            and not ctx.is_time_budget_low(reserve_s=pass2_reserve_s)
        )
        pass2_contradictions: list[str] = []
        pass2_corrected_hints: list[str] = []
        if can_run_micro_sweep and ctx.full_res_image_bytes:
            sorted_pass2_clues = sorted(
                [cl for cl in clues if cl.bbox is not None and cl.category in _PASS2_CROP_CATEGORIES],
                key=_pass2_box_sort_key,
            )
            # Dedicated HD multi-crop strip for the top 9 priority boxes (with automatic mirror flip on reflections!)
            hd_crop_boxes = [
                (
                    c.label,
                    c.bbox.ymin,
                    c.bbox.xmin,
                    c.bbox.ymax,
                    c.bbox.xmax,
                    c.category == "reflection_interior",
                )
                for c in sorted_pass2_clues[:9]
                if c.bbox is not None
            ]
            quadrant_crops = build_hd_quadrant_crops(ctx.full_res_image_bytes)
            sheet_bytes = (
                None
                if quadrant_crops
                else build_exhaustiveness_inspection_sheet(
                    ctx.full_res_image_bytes,
                    priority_boxes=[
                        (c.label, c.bbox.ymin, c.bbox.xmin, c.bbox.ymax, c.bbox.xmax)
                        for c in sorted_pass2_clues
                        if c.bbox is not None
                    ],
                )
            )
            crops_strip_bytes = (
                build_high_res_bbox_crops_strip(ctx.full_res_image_bytes, hd_crop_boxes)
                if hd_crop_boxes
                else None
            )

            # Local optical OCR via RapidOCR (PP-OCRv6 ONNX, $0 CPU) on HD crops + up to 2 extra photos.
            # CRITICAL ANTI-HALLUCINATION: NEVER append raw RapidOCR outputs to ocr_seen before Pass 2 VLM verification!
            unverified_rapidocr_hints: list[dict[str, object]] = []
            if is_local_ocr_available():
                try:
                    if hd_crop_boxes:
                        unverified_rapidocr_hints = await extract_ocr_on_crops_async(
                            ctx.full_res_image_bytes,
                            hd_crop_boxes,
                            min_score=0.55,
                            max_crops=9,
                        )
                    else:
                        unverified_rapidocr_hints = await extract_ocr_from_image_async(
                            ctx.full_res_image_bytes,
                            try_mirror=False,
                            min_score=0.62,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as ocr_exc:
                    logger.debug("Local RapidOCR on primary image failed: %s", ocr_exc)
                    unverified_rapidocr_hints = []

                # Also run RapidOCR on up to 2 additional photos if attached
                for ex_idx, extra_img in enumerate(ctx.additional_images[:2], start=2):
                    try:
                        ex_hits = await extract_ocr_from_image_async(
                            extra_img.gemini_bytes,
                            try_mirror=False,
                            min_score=0.62,
                            max_side=1280,
                        )
                        for eh in ex_hits[:6]:
                            enriched = dict(eh)
                            enriched["source_label"] = f"Photo #{ex_idx} ({extra_img.item.filename})"
                            unverified_rapidocr_hints.append(enriched)
                    except asyncio.CancelledError:
                        raise
                    except Exception as ex_ocr_exc:
                        logger.debug(
                            "Local RapidOCR on extra photo #%d (%s) failed: %s",
                            ex_idx,
                            extra_img.item.filename,
                            ex_ocr_exc,
                        )

            pass2_vlm_succeeded = False
            if quadrant_crops or sheet_bytes or crops_strip_bytes:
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
                if quadrant_crops:
                    for _q_label, q_bytes in quadrant_crops:
                        micro_contents.append(types.Part.from_bytes(data=q_bytes, mime_type="image/jpeg"))
                elif sheet_bytes:
                    micro_contents.append(types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg"))
                if crops_strip_bytes:
                    micro_contents.append(types.Part.from_bytes(data=crops_strip_bytes, mime_type="image/jpeg"))
                local_ocr_hint = ""
                if unverified_rapidocr_hints:
                    hint_parts: list[str] = []
                    for h in unverified_rapidocr_hints[:12]:
                        mir_tag = " · mirrored" if h.get("mirrored") else ""
                        src_lbl = h.get("source_label")
                        src_tag = f" · {src_lbl}" if src_lbl else ""
                        hint_parts.append(
                            f"'{h['text']}' ({int(round(float(h['score']) * 100))}%{mir_tag}{src_tag})"
                        )
                    formatted_hits = ", ".join(hint_parts)
                    local_ocr_hint = (
                        f"\nUNVERIFIED RAPIDOCR HINTS (local PP-OCRv6 on HD crops / extra photos): {formatted_hits}.\n"
                        "CRITICAL ANTI-HALLUCINATION CHECK: Visually verify every hint against the actual crop pixels — "
                        "discard any CJK/garbled misread or texture hallucination, and ONLY confirm genuinely legible "
                        "strings in `clue_ocr_updates` / `refined_ocr_strings`."
                    )
                micro_contents.append(
                    build_micro_sweep_prompt(existing_compact)
                    + (
                        "\nNOTE: An additional zoomed HD crops strip (up to 9 priority crops, with horizontal mirror 'MIR:' "
                        "already applied to storefront reflections) is attached — use it to read exact texts."
                        if crops_strip_bytes
                        else ""
                    )
                    + local_ocr_hint
                )
                try:
                    micro_deadline = ctx.sub_deadline(
                        16.0 if len(clues) < 12 else 20.0,
                        reserve_s=pass2_reserve_s,
                        libre_max_s=36.0,
                    )
                    micro_out, _ = await ctx.gateway.generate_structured(
                        contents=micro_contents,
                        response_schema=_RawMicroSweepOutput,
                        config=ctx.state.config,
                        role="fast",
                        system_instruction=(
                            "You are an OSINT/GEOINT micro-detail forensic inspector. "
                            "Extract all missed visual features and decipher distant, vertical, "
                            "right-to-left, or storefront-reflected texts without inventing anything. "
                            "Discard any unverified RapidOCR misreads that do not match the image pixels. "
                            "Write all labels, descriptions, geographic implications, and micro-details in clear, concise English "
                            "(preserving original native OCR/sign text verbatim)."
                        ),
                        thinking_level="minimal",
                        max_output_tokens=16384,
                        api_keys=ctx.api_keys,
                        paid_api_key=ctx.paid_api_key,
                        openrouter_api_keys=ctx.openrouter_api_keys,
                        timeout_override_s=24.0,
                        deadline_monotonic=micro_deadline,
                        on_model_switch=None,
                    )
                    ctx.check_cancelled()
                    pass2_vlm_succeeded = True

                    # 1. Apply HD OCR updates to existing clues
                    clues_by_id = {c.id: c for c in clues}
                    for upd in micro_out.clue_ocr_updates:
                        target = clues_by_id.get(upd.clue_id.strip())
                        clean_ocr = upd.ocr_text.strip()
                        if target is not None and clean_ocr:
                            target.ocr_text = clean_ocr
                            if clean_ocr not in ocr_seen:
                                ocr_seen.append(clean_ocr)

                    # 2. Merge new non-redundant high-signal micro-clues
                    for raw_extra in micro_out.additional_clues:
                        if not raw_extra.label.strip():
                            continue
                        extra_clue = _convert_raw_clue(raw_extra, f"clue_{len(clues) + 1:02d}")
                        if _is_useless_or_noise_clue(extra_clue):
                            continue
                        _sanitize_misleading_clue_zones(extra_clue)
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
                    for alert in micro_out.contradiction_alerts:
                        clean_a = alert.strip()
                        if clean_a and clean_a not in pass2_contradictions:
                            pass2_contradictions.append(clean_a)
                    for chint in micro_out.corrected_region_hints:
                        clean_h = chint.strip()
                        if clean_h and clean_h not in pass2_corrected_hints:
                            pass2_corrected_hints.append(clean_h)
                except asyncio.CancelledError:
                    raise
                except Exception as micro_exc:
                    logger.warning("Pass 2 HD micro-sweep skipped after non-blocking error: %s", micro_exc)

            # Only if Pass 2 VLM did NOT run/succeed, merge strictly high-confidence (>= 0.85) clean ASCII/digit hints
            if not pass2_vlm_succeeded and unverified_rapidocr_hints:
                for hit in unverified_rapidocr_hints:
                    txt_val = str(hit.get("text") or "").strip()
                    sc_val = float(hit.get("score") or 0.0)
                    if sc_val >= 0.85 and _is_high_conf_clean_ascii_ocr(txt_val) and txt_val not in ocr_seen:
                        ocr_seen.append(txt_val)

        # Deterministic MUTCD-vs-Vienna anti-decoy check:
        # A red-bordered white triangular warning sign or blue square European pedestrian crossing sign (C20a)
        # is IMPOSSIBLE in the USA/Canada — if a single US/North-American license plate is also present, flag it
        # as a mobile foreign/tourist decoy and strip contaminated North-American zones from fixed infrastructure!
        _vienna_sign_detected = False
        _us_plate_detected = False
        for cl in clues:
            blob = f"{cl.label} {cl.description} {cl.geo_implication}".lower()
            if cl.category == "road_sign":
                has_tri = ("triangular" in blob or "triangle" in blob) and (
                    "red" in blob or "warning" in blob or "speed bump" in blob or "hump" in blob or "a2b" in blob or "vienna" in blob
                )
                has_c20a = ("c20a" in blob) or (
                    "blue" in blob and ("pedestrian" in blob or "crosswalk" in blob) and ("square" in blob or "triangle" in blob)
                )
                if has_tri or has_c20a:
                    _vienna_sign_detected = True
            if cl.category == "license_plate":
                if any(
                    tok in blob
                    for tok in ("california", "united states", "u.s.", "usa", "texas", "florida", "new york", "north america")
                ):
                    _us_plate_detected = True

        causal_scene = raw_output.causal_scene
        if pass2_contradictions or (_vienna_sign_detected and _us_plate_detected):
            if causal_scene is None:
                causal_scene = CausalSceneReconstruction()
            for alert in pass2_contradictions:
                if alert not in causal_scene.clue_contradictions_to_resolve:
                    causal_scene.clue_contradictions_to_resolve.append(alert)
            if _vienna_sign_detected and _us_plate_detected:
                auto_alert = (
                    "CRITICAL INFRASTRUCTURE CONTRADICTION: Immutable Vienna Convention road sign "
                    "(red-bordered white warning triangle / European blue square pedestrian sign) is IMPOSSIBLE in the USA/California "
                    "(which uses MUTCD yellow diamonds). The single US/California license plate MUST be treated as a mobile "
                    "foreign/tourist/shipped vehicle (e.g. Côte d'Azur / European luxury destination), NOT local evidence!"
                )
                if auto_alert not in causal_scene.clue_contradictions_to_resolve:
                    causal_scene.clue_contradictions_to_resolve.insert(0, auto_alert)
                auto_constraint = (
                    "EXCLUDE USA / Canada / Australia (MUTCD yellow-diamond jurisdictions) — road signage follows "
                    "European Vienna Convention standards."
                )
                if auto_constraint not in causal_scene.causal_geo_constraints:
                    causal_scene.causal_geo_constraints.insert(0, auto_constraint)
                # Strip contaminated US/California zones from non-vehicle clues so spatial intersection isn't poisoned
                _NA_TOKENS = ("california", "united states", "usa", "u.s.", "los angeles", "san francisco", "north america")
                for cl in clues:
                    if cl.category not in ("license_plate", "vehicle"):
                        cl.regional_zones = [
                            z for z in cl.regional_zones if not any(t in z.label.lower() for t in _NA_TOKENS)
                        ]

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

        merged_hints = [hint.strip() for hint in pass2_corrected_hints if hint.strip()]
        for hint in raw_output.initial_region_hints:
            ch = hint.strip()
            if ch and ch not in merged_hints:
                merged_hints.append(ch)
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
            causal_scene=causal_scene,
            clues=clues,
            convergence_zones=convergence_zones,
            initial_region_hints=merged_hints,
            model_used=model_used,
        )
        ctx.state.forensic_report = report

        # Synchronize all clues (with and without bbox, including Pass 2 updated OCR) + causal scene
        ctx.emit(
            "bbox_ready",
            {
                "scale": 1000,
                "count": sum(1 for c in clues if c.bbox is not None),
                "total_clues": len(clues),
                "clues": [c.model_dump(mode="json") for c in clues],
                "causal_scene": report.causal_scene.model_dump(mode="json") if report.causal_scene else None,
            },
            agent=self.name,
        )
        return report
