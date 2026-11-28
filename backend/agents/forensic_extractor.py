"""Agent 1 : ForensicExtractorAgent — Extraction EXIF, indices visuels et bounding boxes [0, 1000]."""

from __future__ import annotations

from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field

from backend.agents.base import AgentContext, BaseAgent
from backend.prompts.forensic_prompt import (
    build_forensic_system_instruction,
    build_forensic_user_prompt,
)
from backend.schemas.investigation import (
    BoundingBox,
    ClueCategory,
    ExifMetadata,
    ForensicReport,
    VisualClue,
)
from backend.tools.image_utils import build_high_res_bbox_crops_strip

_TEXT_CLUE_CATEGORIES: frozenset[str] = frozenset(
    {"business_sign", "road_sign", "license_plate", "language_script", "transit", "other"}
)


class _RawZoomOcrOutput(BaseModel):
    refined_ocr_strings: list[str] = Field(default_factory=list)
    micro_details: list[str] = Field(default_factory=list)


class _RawVisualClue(BaseModel):
    category: ClueCategory = "other"
    label: str
    description: str
    ocr_text: str | None = None
    geo_implication: str
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    bbox_2d: list[int] | None = Field(
        default=None,
        description="Bounding box normalisée Gemini [ymin, xmin, ymax, xmax] sur l'échelle [0, 1000].",
    )


class _RawForensicOutput(BaseModel):
    summary: str
    estimated_hemisphere: Literal["north", "south", "unknown"] = "unknown"
    estimated_sun_azimuth_deg: float | None = None
    estimated_camera_heading_deg: float | None = None
    driving_side: Literal["left", "right", "unknown"] = "unknown"
    detected_languages: list[str] = Field(default_factory=list)
    ocr_strings: list[str] = Field(default_factory=list)
    initial_region_hints: list[str] = Field(default_factory=list)
    clues: list[_RawVisualClue] = Field(default_factory=list)


class ForensicExtractorAgent(BaseAgent):
    """Analyse l'image transposée + EXIF brut pour produire indices et bounding boxes [0, 1000]."""

    name = "ForensicExtractorAgent"

    async def run(self, ctx: AgentContext, exif: ExifMetadata) -> ForensicReport:
        ctx.check_cancelled()
        ctx.state.exif = exif
        ctx.emit("exif_extracted", exif.model_dump(mode="json"), agent=self.name)

        thinking = ctx.effective_thinking(ctx.state.config.thinking_level)
        ctx.emit(
            "agent_started",
            {
                "agent": self.name,
                "step": "Extraction forensique visuelle & bounding boxes [0, 1000]",
                "model": ctx.state.active_reasoning_model,
                "thinking_level": thinking,
                "message": "Inspection visuelle avec le playbook GEOINT (plaques, panneaux, bollards, architecture, ombres, OCR).",
            },
            agent=self.name,
        )

        image_part = types.Part.from_bytes(data=ctx.gemini_image_bytes, mime_type="image/jpeg")
        user_prompt = build_forensic_user_prompt(exif)

        raw_output, model_used = await ctx.gateway.generate_structured(
            contents=[image_part, user_prompt],
            response_schema=_RawForensicOutput,
            config=ctx.state.config,
            role="reasoning",
            system_instruction=build_forensic_system_instruction(),
            thinking_level=thinking,
            api_keys=ctx.api_keys,
            timeout_override_s=ctx.call_timeout_seconds(floor_s=55.0, ceiling_s=95.0),
            handoff_context=ctx.build_handoff_context(),
            on_model_switch=ctx.make_model_switch_callback(self.name),
        )
        ctx.check_cancelled()

        clues: list[VisualClue] = []
        for idx, raw_clue in enumerate(raw_output.clues, start=1):
            bbox = BoundingBox.from_raw_box(raw_clue.bbox_2d)
            clue = VisualClue(
                id=f"clue_{idx:02d}",
                category=raw_clue.category,
                label=raw_clue.label.strip(),
                description=raw_clue.description.strip(),
                ocr_text=raw_clue.ocr_text.strip() if raw_clue.ocr_text else None,
                geo_implication=raw_clue.geo_implication.strip(),
                confidence=round(float(raw_clue.confidence), 3),
                bbox=bbox,
            )
            clues.append(clue)
            ctx.emit("clue_detected", clue.model_dump(mode="json"), agent=self.name)

        # Fusionne les textes OCR extraits dans les indices si certains manquent dans ocr_strings
        ocr_seen: list[str] = []
        for text in list(raw_output.ocr_strings) + [c.ocr_text for c in clues if c.ocr_text]:
            clean = text.strip()
            if clean and clean not in ocr_seen:
                ocr_seen.append(clean)

        # Sous-passe Zoom OCR Multi-Crops HD : uniquement si l'image originale dépasse la copie 2048px
        # ET qu'au moins un indice textuel présente une confiance perfectible (< 0.82) pour préserver le quota RPM
        zoom_boxes = [
            (c.label, c.bbox.ymin, c.bbox.xmin, c.bbox.ymax, c.bbox.xmax)
            for c in clues
            if c.bbox is not None and c.category in _TEXT_CLUE_CATEGORIES
        ]
        needs_hd_zoom = (
            max(exif.width, exif.height) > 2100
            and any(
                (c.confidence < 0.82 or not c.ocr_text)
                for c in clues
                if c.bbox is not None and c.category in _TEXT_CLUE_CATEGORIES
            )
        )
        summary_text = raw_output.summary.strip()
        if ctx.full_res_image_bytes and zoom_boxes and needs_hd_zoom and not ctx.is_time_budget_low(reserve_s=30.0):
            strip_bytes = build_high_res_bbox_crops_strip(ctx.full_res_image_bytes, zoom_boxes[:6])
            if strip_bytes:
                try:
                    zoom_out, _ = await ctx.gateway.generate_structured(
                        contents=[
                            types.Part.from_bytes(data=strip_bytes, mime_type="image/jpeg"),
                            (
                                "Voici des découpes zoomées pleine résolution des enseignes, plaques et panneaux "
                                "détectés sur l'image (#1 à #N). Déchiffre avec une extrême précision TOUS les mots, "
                                "noms de commerces secondaires, numéros de voirie, préfixes téléphoniques ou URLs "
                                "lisibles, sans rien inventer."
                            ),
                        ],
                        response_schema=_RawZoomOcrOutput,
                        config=ctx.state.config,
                        role="fast",
                        thinking_level="low",
                        api_keys=ctx.api_keys,
                        timeout_override_s=ctx.call_timeout_seconds(floor_s=25.0, ceiling_s=45.0),
                        on_model_switch=None,
                    )
                    for txt in zoom_out.refined_ocr_strings:
                        clean = txt.strip()
                        if clean and clean not in ocr_seen:
                            ocr_seen.append(clean)
                    if zoom_out.micro_details:
                        summary_text += " | Zoom HD : " + "; ".join(zoom_out.micro_details[:3])
                except Exception:
                    pass

        # Utilise l'azimut EXIF si Gemini n'a pas estimé la direction caméra
        cam_heading = raw_output.estimated_camera_heading_deg
        if cam_heading is None and exif.gps_img_direction_deg is not None:
            cam_heading = exif.gps_img_direction_deg

        report = ForensicReport(
            summary=summary_text,
            estimated_hemisphere=raw_output.estimated_hemisphere,
            estimated_sun_azimuth_deg=raw_output.estimated_sun_azimuth_deg,
            estimated_camera_heading_deg=cam_heading,
            driving_side=raw_output.driving_side,
            detected_languages=[lang.strip() for lang in raw_output.detected_languages if lang.strip()],
            ocr_strings=ocr_seen,
            clues=clues,
            initial_region_hints=[hint.strip() for hint in raw_output.initial_region_hints if hint.strip()],
            model_used=model_used,
        )
        ctx.state.forensic_report = report

        ctx.emit(
            "bbox_ready",
            {
                "scale": 1000,
                "count": sum(1 for c in clues if c.bbox is not None),
                "clues": [c.model_dump(mode="json") for c in clues if c.bbox is not None],
            },
            agent=self.name,
        )
        return report
