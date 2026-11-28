"""Bus d'événements SSE par enquête avec replay buffer (anti-race-condition)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from backend.schemas.events import SSEEvent, SSEEventType

TERMINAL_EVENTS: frozenset[SSEEventType] = frozenset({"final_report", "cancelled", "error"})


class InvestigationEventBus:
    """Stocke l'historique ordonné des événements et diffuse en temps réel aux abonnés SSE."""

    def __init__(self, heartbeat_seconds: float = 15.0) -> None:
        self._history: list[SSEEvent] = []
        self._subscribers: set[asyncio.Queue[SSEEvent | None]] = set()
        self._next_id = 1
        self._closed = False
        self._heartbeat_seconds = heartbeat_seconds

    @property
    def history(self) -> list[SSEEvent]:
        return list(self._history)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def emit(
        self,
        event_type: SSEEventType,
        payload: dict[str, Any],
        *,
        agent: str = "OrchestratorAgent",
        cycle: int = 1,
    ) -> SSEEvent:
        """Enregistre l'événement dans le replay buffer et le diffuse immédiatement."""
        event = SSEEvent(
            event_id=self._next_id,
            type=event_type,
            cycle=cycle,
            agent=agent,
            payload=payload,
        )
        self._next_id += 1
        self._history.append(event)

        for queue in list(self._subscribers):
            queue.put_nowait(event)

        if event_type in TERMINAL_EVENTS:
            self.close()

        return event

    def close(self) -> None:
        """Clôture le flux et réveille tous les abonnés en attente."""
        if self._closed:
            return
        self._closed = True
        for queue in list(self._subscribers):
            queue.put_nowait(None)

    def reopen(self) -> None:
        """Rouvre le bus pour une phase d'approfondissement (/drilldown) en préservant tout l'historique."""
        self._closed = False

    async def subscribe(self, last_event_id: int = 0) -> AsyncIterator[SSEEvent]:
        """Rejoue les événements manqués puis diffuse en direct avec heartbeat régulier."""
        queue: asyncio.Queue[SSEEvent | None] = asyncio.Queue()
        self._subscribers.add(queue)
        last_sent = last_event_id
        try:
            # 1. Replay buffer : aucun événement perdu même si EventSource arrive après le début
            for past in list(self._history):
                if past.event_id > last_sent:
                    last_sent = past.event_id
                    yield past
                    if past.type in TERMINAL_EVENTS:
                        return

            if self._closed:
                return

            # 2. Diffusion live
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=self._heartbeat_seconds)
                except asyncio.TimeoutError:
                    if self._closed:
                        return
                    yield SSEEvent(
                        event_id=0,
                        type="heartbeat",
                        agent="SSEManager",
                        cycle=0,
                        payload={"status": "alive"},
                    )
                    continue

                if event is None:
                    return
                if event.event_id <= last_sent:
                    continue
                last_sent = event.event_id
                yield event
                if event.type in TERMINAL_EVENTS:
                    return
        finally:
            self._subscribers.discard(queue)
