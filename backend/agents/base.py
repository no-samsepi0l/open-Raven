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
from backend.schemas.investigation import InvestigationState
from backend.schemas.models import ThinkingLevel

AsyncToolFn = Callable[[dict[str, Any], "AgentContext"], Awaitable[dict[str, Any]]]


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
    imagery_aggregator: StreetImageryAggregator = field(default_factory=StreetImageryAggregator)
    session_store: SessionStore | None = None
    tool_bundle: ToolBundle = field(default_factory=ToolBundle)
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    http_user_agent: str = "OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)"
    api_keys: list[str] = field(default_factory=list)
    deadline_monotonic: float | None = None
    focus_constraint: dict[str, Any] | None = None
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

    def sub_deadline(self, max_s: float, *, reserve_s: float = 0.0) -> float | None:
        """
        Retourne une échéance pour une sous-étape OPTIONNELLE (ex. Passe 2 HD ou boucle d'outils).
        En mode Libre (`deadline_monotonic is None`), retourne toujours `None` (aucune coupure artificielle).
        """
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
        return "\n".join(parts)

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
