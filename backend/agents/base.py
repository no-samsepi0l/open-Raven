"""Contexte partagé et classe de base des agents multi-états Open-Raven."""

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
    """Photo supplémentaire chargée en mémoire pour les agents Gemini et le moteur PyTorch local."""

    item: AdditionalPhotoItem
    gemini_bytes: bytes


@dataclass
class ToolBundle:
    """Registre d'outils OSINT/OSM branchables dynamiquement dans GeoHypothesizerAgent (Phase 2)."""

    declarations: list[types.FunctionDeclaration] = field(default_factory=list)
    handlers: dict[str, AsyncToolFn] = field(default_factory=dict)

    @property
    def has_tools(self) -> bool:
        return bool(self.declarations and self.handlers)


@dataclass
class AgentContext:
    """Dépendances et état partagés par tous les agents durant une enquête."""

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

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise asyncio.CancelledError("Enquête annulée par l'utilisateur.")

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
        """Borne strictement chaque appel HTTP/Gemini à l'intérieur du budget temps restant de l'utilisateur."""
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
        Retourne une échéance pour une sous-étape OPTIONNELLE (ex. Passe 2 HD ou boucle d'outils).
        En mode Libre (`deadline_monotonic is None`), retourne TOUJOURS `None` afin de ne jamais
        déclencher de faux `GeminiBudgetExceededError` ni activer les plafonds serrés (32s/18s)
        sur les modèles à réflexion (`gemini-4-hydrogen`, `3.8-flash`, `3.6-flash`).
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
        """Détermine l'étape exacte de l'entonnoir 3 cycles : 'region_city' -> 'district' -> 'street'."""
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
        """Ajuste dynamiquement la profondeur de réflexion selon le budget temps choisi et le temps restant."""
        target = elevate_thinking_level(desired, minimum) if minimum is not None else desired
        budget = self.state.config.time_budget_seconds
        rem = self.remaining_seconds()

        if (rem is not None and rem <= 42.0) or (budget is not None and budget <= 60):
            return "low"
        if (rem is not None and rem <= 95.0) or (budget is not None and budget <= 120):
            return "low" if target == "low" else "medium"
        return target

    def build_handoff_context(self) -> str:
        """Résumé factuel injecté automatiquement si une clé API ou un modèle prend le relais en cours d'enquête."""
        parts: list[str] = [f"Cycle actif : {self.state.current_cycle}/{self.state.config.max_cycles}"]
        if self.state.forensic_report:
            fr = self.state.forensic_report
            parts.append(f"Résumé forensique déjà établi : {fr.summary[:280]}")
            if fr.ocr_strings:
                parts.append(f"Textes OCR déjà extraits : {', '.join(fr.ocr_strings[:10])}")
        if self.state.predefined_area is not None:
            pa = self.state.predefined_area
            parts.append(
                f"ZONE PRÉDÉFINIE (RECHERCHE SPÉCIFIQUE) : {pa.label} "
                f"({'Ville' if pa.area_type == 'city' else 'Région'}, centre {pa.lat:.5f}, {pa.lng:.5f}, rayon ±{pa.radius_m / 1000.0:.1f} km)."
            )
        if self.focus_constraint:
            fc = self.focus_constraint
            parts.append(
                f"ZONE VERROUILLÉE PAR L'UTILISATEUR ({fc.get('target_stage')}) : {fc.get('focus_label')} "
                f"autour de ({fc.get('focus_lat')}, {fc.get('focus_lng')}), rayon ±{fc.get('focus_radius_m')} m."
            )
        if self.state.web_searches:
            recent_q = [ws.query for ws in self.state.web_searches[-8:]]
            parts.append(f"Recherches web déjà exécutées (ne pas répéter) : {', '.join(recent_q)}")
        if self.state.candidates:
            c_txt = [
                f"{c.name} ({c.lat:.5f}, {c.lng:.5f}, ±{c.uncertainty_radius_m:.0f}m)"
                for c in self.state.candidates[-5:]
            ]
            parts.append(f"Candidats déjà explorés : {'; '.join(c_txt)}")
        if self.state.verifications:
            v_txt = [f"{v.candidate_id}={v.visual_match_score}/100" for v in self.state.verifications[-5:]]
            parts.append(f"Scores de vérification visuelle obtenus : {', '.join(v_txt)}")
        rem = self.remaining_seconds()
        if rem is not None:
            parts.append(f"Temps imparti restant : {int(rem)}s.")
        if self.additional_images:
            extra_desc = [
                f"Photo #{idx + 2} ({img.item.filename} : {'MÊME ENDROIT PILE <= 30 m' if img.item.proximity == 'exact_spot' else 'ZONE < 500 m'})"
                for idx, img in enumerate(self.additional_images)
            ]
            parts.append(f"Photos supplémentaires jointes : {', '.join(extra_desc)}")
        return "\n".join(parts)

    def build_predefined_area_prompt_block(self, *, for_forensic: bool = False) -> str:
        """Construit une directive stricte lorsque l'utilisateur lance une Recherche Spécifique sur une région ou ville."""
        pa = self.state.predefined_area
        if pa is None:
            return ""
        kind_fr = "VILLE / COMMUNE PRÉDÉFINIE" if pa.area_type == "city" else "RÉGION / ZONE PRÉDÉFINIE"
        bbox_txt = (
            f" | Emprise BBox [lng_min, lat_min, lng_max, lat_max] = "
            f"[{pa.bbox[0]:.4f}, {pa.bbox[1]:.4f}, {pa.bbox[2]:.4f}, {pa.bbox[3]:.4f}]"
            if pa.bbox and len(pa.bbox) == 4
            else ""
        )
        lines = [
            "",
            f"=== RECHERCHE SPÉCIFIQUE · {kind_fr} (CONTRAINTE ABSOLUE DE L'ANALYSTE) ===",
            f"- Zone imposée : {pa.label}",
            f"- Centre : ({pa.lat:.5f}, {pa.lng:.5f}) | Rayon couvrant : ±{pa.radius_m / 1000.0:.1f} km{bbox_txt}",
        ]
        if for_forensic:
            lines.append(
                "- DIRECTIVE FORENSIQUE : la photo (ou pile de photos) a été prise STRICTEMENT dans cette zone. "
                "Privilégie l'extraction d'indices discriminants À L'ÉCHELLE LOCALE (enseignes locales, noms de rues/quartiers, "
                "mobilier urbain/transports typiques, styles d'immeubles ou matériaux propres à ce secteur, topographie locale). "
                "Ancre `initial_region_hints` et tes empreintes géographiques exclusivement sur cette zone."
            )
        else:
            if pa.area_type == "city":
                lines.append(
                    "- DIRECTIVE TRIANGULATION VILLE : NE PERDS PAS de temps à identifier le pays ou la ville — la cible "
                    f"EST STRICTEMENT dans **{pa.label}**. Concentre 100 % des recherches (DDG, Nominatim, Overpass) sur "
                    "l'identification du QUARTIER, du carrefour ou de la RUE exacte à l'intérieur de cette ville. "
                    "TOUT candidat hors de cette ville est STRICTEMENT INTERDIT."
                )
            else:
                lines.append(
                    f"- DIRECTIVE TRIANGULATION RÉGION : la cible se trouve STRICTEMENT à l'intérieur de **{pa.label}**. "
                    "Concentre 100 % des recherches (DDG, Nominatim, Overpass) sur les villes, communes, routes et "
                    "secteurs appartenant à cette région. TOUT candidat situé en dehors de cette région est STRICTEMENT INTERDIT."
                )
        return "\n".join(lines) + "\n"

    def gemini_all_image_parts(self) -> list[types.Part]:
        """Retourne [PHOTO #1 (principale), PHOTO #2, ...] prêts pour Gemini multimodal (2048 px)."""
        parts = [types.Part.from_bytes(data=self.gemini_image_bytes, mime_type="image/jpeg")]
        for extra in self.additional_images:
            parts.append(types.Part.from_bytes(data=extra.gemini_bytes, mime_type="image/jpeg"))
        return parts

    def gemini_tool_loop_image_parts(self, max_side: int = GEMINI_TOOL_LOOP_MAX_SIDE_PX) -> list[types.Part]:
        """
        Retourne les images redimensionnées à <= 1536 px pour la boucle multi-tours d'outils
        (divise presque par 2 les tokens visuels ré-envoyés à chaque round sans perte après Forensics HD).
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
        """Construit les directives géographiques strictes pour l'exploitation des photos supplémentaires."""
        if not self.additional_images:
            return ""
        lines = [
            "\n=== PHOTOS SUPPLÉMENTAIRES FOURNIES PAR L'ANALYSTE (TRIANGULATION MULTI-VUES) ===",
            "IMAGE #1 = Photo principale cible à géolocaliser.",
        ]
        for idx, extra in enumerate(self.additional_images, start=2):
            if extra.item.proximity == "exact_spot":
                rel_desc = (
                    "PRISE EXACTEMENT AU MÊME ENDROIT PILE (<= 30 m — autre angle, zoom ou façade voisine du MÊME point GPS exact)"
                )
            else:
                rel_desc = (
                    "PRISE DANS UNE ZONE DE MOINS DE 500 M (< 500 m autour de la photo principale — même quartier / rues voisines)"
                )
            gps_note = ""
            if extra.item.exif and extra.item.exif.gps_lat is not None and extra.item.exif.gps_lng is not None:
                gps_note = (
                    f" | GPS EXIF présent : ({extra.item.exif.gps_lat:.6f}, {extra.item.exif.gps_lng:.6f})"
                )
            lines.append(f"IMAGE #{idx} [{extra.item.filename}] : {rel_desc}.{gps_note}")

        if for_forensic:
            lines.append(
                "CONSIGNE FORENSIQUE MULTI-PHOTOS :\n"
                "- Extrais TOUS les indices visibles sur IMAGE #1 ET sur les IMAGES SUPPLÉMENTAIRES (#2+).\n"
                "- Les `bbox_2d` [ymin, xmin, ymax, xmax] doivent rester strictement référencées sur IMAGE #1 ; "
                "pour un indice provenant d'une image supplémentaire, préfixe son label par `[Photo #2]` (ou `#3`...) "
                "et laisse `bbox_2d: null`.\n"
                "- Fusionne leurs textes OCR, enseignes, panneaux, flore, relief et empreintes régionales pour "
                "resserrer immédiatement l'intersection !"
            )
        else:
            lines.append(
                "CONSIGNE GÉOLOCALISATION MULTI-PHOTOS :\n"
                "- Pour toute photo marquée `MÊME ENDROIT PILE (<= 30 m)` : tous les bâtiments/enseignes/routes des deux "
                "images coexistent au MÊME point GPS exact (requêtes Overpass `around:40`).\n"
                "- Pour toute photo marquée `MOINS DE 500 M` : utilise ses enseignes, repères, routes ou bâtiments pour "
                "trianguler par proximité (`around:500` en Overpass QL) et éliminer toute rue qui n'a pas les éléments "
                "de l'autre photo dans un rayon de 500 m ! La coordonnée finale reste centrée sur IMAGE #1."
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
        """Crée un callback anti-spam : n'émet model_switched que lors d'une vraie transition de modèle actif."""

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
    """Classe de base commune à tous les agents GEOINT."""

    name: str = "BaseAgent"
