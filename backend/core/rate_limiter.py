"""Rate-limiter RPM par fenêtre glissante et Circuit-Breaker par modèle."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass


class SlidingWindowRateLimiter:
    """Limite le nombre d'appels API par minute (RPM) de manière asynchrone et annulable."""

    def __init__(
        self,
        rpm: int = 10,
        window_seconds: float = 60.0,
        min_interval_seconds: float = 0.0,
    ) -> None:
        self._rpm = max(1, rpm)
        self._window = window_seconds
        self._min_interval = max(0.0, min_interval_seconds)
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> float:
        """Attend si nécessaire avant d'autoriser une requête ; évite les rafales (bursts) sous la seconde."""
        total_waited = 0.0
        while True:
            async with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= self._window:
                    self._timestamps.popleft()

                spacing_wait = 0.0
                if self._min_interval > 0.0 and self._timestamps:
                    since_last = now - self._timestamps[-1]
                    if since_last < self._min_interval:
                        spacing_wait = self._min_interval - since_last

                window_wait = 0.0
                if len(self._timestamps) >= self._rpm:
                    oldest = self._timestamps[0]
                    window_wait = max(0.05, self._window - (now - oldest) + 0.05)

                wait_for = max(spacing_wait, window_wait)
                if wait_for <= 0.0:
                    self._timestamps.append(now)
                    return total_waited

            await asyncio.sleep(wait_for)
            total_waited += wait_for


@dataclass
class _CircuitState:
    opened_until: float
    reason: str


class ModelCircuitBreaker:
    """Écarte temporairement un modèle dont le quota journalier ou RPM persistant est épuisé."""

    def __init__(self) -> None:
        self._states: dict[str, _CircuitState] = {}

    def is_open(self, model_id: str) -> bool:
        state = self._states.get(model_id)
        if state is None:
            return False
        if time.monotonic() >= state.opened_until:
            del self._states[model_id]
            return False
        return True

    def open_reason(self, model_id: str) -> str | None:
        if not self.is_open(model_id):
            return None
        return self._states[model_id].reason

    def trip(self, model_id: str, cooldown_seconds: float, reason: str) -> None:
        self._states[model_id] = _CircuitState(
            opened_until=time.monotonic() + max(1.0, cooldown_seconds),
            reason=reason,
        )

    def reset(self, model_id: str | None = None) -> None:
        if model_id is None:
            self._states.clear()
        else:
            self._states.pop(model_id, None)
