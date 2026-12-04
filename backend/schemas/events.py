"""Typed Pydantic schemas for Server-Sent Events (SSE)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

SSEEventType = Literal[
    "agent_started",
    "model_switched",
    "exif_extracted",
    "clue_detected",
    "bbox_ready",
    "web_search",
    "reverse_samples_ready",
    "overpass_query",
    "intersection_ready",
    "map_zone_updated",
    "candidate_verified",
    "adversarial_audit",
    "cycle_refined",
    "final_report",
    "cancelled",
    "error",
    "heartbeat",
]


class SSEEvent(BaseModel):
    """Standard envelope for an Open-Raven SSE event."""

    event_id: int
    type: SSEEventType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    cycle: int = 1
    agent: str = "OrchestratorAgent"
    payload: dict[str, Any] = Field(default_factory=dict)

    def to_sse_wire(self) -> str:
        """Format the event according to the text/event-stream protocol."""
        data_json = self.model_dump_json()
        return f"id: {self.event_id}\nevent: {self.type}\ndata: {data_json}\n\n"
