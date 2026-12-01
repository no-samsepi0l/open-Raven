"""Stockage en mémoire des sessions d'enquête, proxy sécurisé d'images et nettoyage TTL."""

from __future__ import annotations

import asyncio
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from backend.core.sse import InvestigationEventBus
from backend.schemas.investigation import (
    AdditionalPhotoItem,
    ExifMetadata,
    InvestigationState,
    PhotoProximityRelation,
)
from backend.schemas.models import ResolvedModelConfig

_VALID_PHOTO_ID = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_SESSIONS_BASE_DIR = Path(tempfile.gettempdir()) / "open_raven_sessions"


@dataclass
class InvestigationSession:
    """Conteneur interne d'une enquête active ou terminée."""

    state: InvestigationState
    event_bus: InvestigationEventBus
    temp_dir: Path
    original_image_path: Path
    gemini_image_path: Path
    original_media_type: str = "image/jpeg"
    photo_registry: dict[str, tuple[Path, str]] = field(default_factory=dict)
    extra_gemini_images: dict[str, Path] = field(default_factory=dict)
    task: asyncio.Task[None] | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    api_keys: list[str] = field(default_factory=list)
    paid_api_key: str | None = None
    openrouter_api_keys: list[str] = field(default_factory=list)
    executed_web_queries: set[str] = field(default_factory=set)
    created_monotonic: float = field(default_factory=time.monotonic)
    last_accessed: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.last_accessed = time.monotonic()


class SessionStore:
    """Gestionnaire de sessions avec proxy sécurisé par ID interne et purge automatique par TTL."""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self._ttl_seconds = ttl_seconds
        self._sessions: dict[str, InvestigationSession] = {}
        self._cleanup_task: asyncio.Task[None] | None = None
        _SESSIONS_BASE_DIR.mkdir(parents=True, exist_ok=True)

    def start_background_cleanup(self) -> None:
        """Démarre la tâche périodique de purge TTL des fichiers temporaires."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop(), name="session-ttl-cleanup")

    async def stop_background_cleanup(self) -> None:
        """Arrête proprement la boucle de purge et annule les enquêtes en cours."""
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None

        for inv_id in list(self._sessions.keys()):
            await self.cancel(inv_id, reason="Arrêt du serveur")

    async def _cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(min(300.0, max(30.0, self._ttl_seconds / 4)))
            self.cleanup_expired()

    def create_session(
        self,
        *,
        filename: str,
        config: ResolvedModelConfig,
        original_bytes: bytes,
        original_ext: str,
        original_media_type: str,
        gemini_jpeg_bytes: bytes,
    ) -> InvestigationSession:
        """Crée une nouvelle session, persiste l'originale transposée et la copie Gemini (<=2048px)."""
        self.cleanup_expired()
        investigation_id = uuid.uuid4().hex[:16]
        temp_dir = _SESSIONS_BASE_DIR / investigation_id
        photos_dir = temp_dir / "photos"
        photos_dir.mkdir(parents=True, exist_ok=True)

        safe_ext = original_ext.lstrip(".").lower() or "jpg"
        original_path = temp_dir / f"original_transposed.{safe_ext}"
        gemini_path = temp_dir / "gemini_input.jpg"
        original_path.write_bytes(original_bytes)
        gemini_path.write_bytes(gemini_jpeg_bytes)

        state = InvestigationState(
            investigation_id=investigation_id,
            status="queued",
            created_at=datetime.now(timezone.utc),
            filename=filename,
            image_url=f"/api/investigations/{investigation_id}/image",
            config=config,
            active_reasoning_model=config.reasoning_model,
        )
        session = InvestigationSession(
            state=state,
            event_bus=InvestigationEventBus(),
            temp_dir=temp_dir,
            original_image_path=original_path,
            gemini_image_path=gemini_path,
            original_media_type=original_media_type,
        )
        self._sessions[investigation_id] = session
        return session

    def get(self, investigation_id: str) -> InvestigationSession | None:
        session = self._sessions.get(investigation_id)
        if session is not None:
            session.touch()
        return session

    def register_photo(
        self,
        investigation_id: str,
        photo_id: str,
        image_bytes: bytes,
        media_type: str = "image/jpeg",
    ) -> str:
        """Enregistre une photo street-level en cache local et retourne son URL proxy sécurisée."""
        session = self._sessions.get(investigation_id)
        if session is None:
            raise KeyError(f"Enquête introuvable : {investigation_id}")
        if not _VALID_PHOTO_ID.match(photo_id):
            raise ValueError(f"Identifiant photo interne invalide : {photo_id}")

        ext = "png" if "png" in media_type else ("webp" if "webp" in media_type else "jpg")
        dest = session.temp_dir / "photos" / f"{photo_id}.{ext}"
        dest.write_bytes(image_bytes)
        session.photo_registry[photo_id] = (dest, media_type)
        session.touch()
        return f"/api/investigations/{investigation_id}/photos/{photo_id}"

    def resolve_photo(self, investigation_id: str, photo_id: str) -> tuple[Path, str] | None:
        """Résout un identifiant photo interne sans jamais accepter d'URL ou de chemin arbitraire."""
        if not _VALID_PHOTO_ID.match(photo_id):
            return None
        session = self.get(investigation_id)
        if session is None:
            return None
        entry = session.photo_registry.get(photo_id)
        if entry is None:
            return None
        path, media_type = entry
        if not path.is_file():
            return None
        return path, media_type

    def add_additional_photo(
        self,
        investigation_id: str,
        *,
        filename: str,
        proximity: PhotoProximityRelation,
        original_bytes: bytes,
        original_media_type: str,
        gemini_jpeg_bytes: bytes,
        exif: ExifMetadata | None = None,
    ) -> AdditionalPhotoItem:
        """Enregistre une photo supplémentaire normalisée (proxy sécurisé + copie Gemini <=2048px)."""
        session = self._sessions.get(investigation_id)
        if session is None:
            raise KeyError(f"Enquête introuvable : {investigation_id}")

        photo_id = f"extra_{uuid.uuid4().hex[:8]}"
        proxy_url = self.register_photo(
            investigation_id,
            photo_id,
            original_bytes,
            media_type=original_media_type,
        )
        gemini_path = session.temp_dir / "photos" / f"{photo_id}_gemini.jpg"
        gemini_path.write_bytes(gemini_jpeg_bytes)
        session.extra_gemini_images[photo_id] = gemini_path

        item = AdditionalPhotoItem(
            id=photo_id,
            filename=filename or f"{photo_id}.jpg",
            image_url=proxy_url,
            proximity=proximity,
            exif=exif,
        )
        session.state.additional_photos.append(item)
        session.touch()
        return item

    def update_additional_photo_proximity(
        self,
        investigation_id: str,
        photo_id: str,
        proximity: PhotoProximityRelation,
    ) -> AdditionalPhotoItem | None:
        session = self.get(investigation_id)
        if session is None:
            return None
        for item in session.state.additional_photos:
            if item.id == photo_id:
                item.proximity = proximity
                session.touch()
                return item
        return None

    def remove_additional_photo(self, investigation_id: str, photo_id: str) -> bool:
        session = self.get(investigation_id)
        if session is None:
            return False
        before = len(session.state.additional_photos)
        session.state.additional_photos = [
            p for p in session.state.additional_photos if p.id != photo_id
        ]
        if len(session.state.additional_photos) == before:
            return False
        session.extra_gemini_images.pop(photo_id, None)
        session.photo_registry.pop(photo_id, None)
        session.touch()
        return True

    def load_additional_gemini_images(self, investigation_id: str) -> list[tuple[AdditionalPhotoItem, bytes]]:
        session = self.get(investigation_id)
        if session is None:
            return []
        loaded: list[tuple[AdditionalPhotoItem, bytes]] = []
        for item in session.state.additional_photos:
            gpath = session.extra_gemini_images.get(item.id)
            if gpath is not None and gpath.is_file():
                loaded.append((item, gpath.read_bytes()))
        return loaded

    async def cancel(self, investigation_id: str, reason: str = "Annulée par l'utilisateur") -> bool:
        """Annule immédiatement la tâche asyncio d'une enquête en cours pour préserver le quota."""
        session = self._sessions.get(investigation_id)
        if session is None:
            return False

        session.cancel_event.set()
        if session.task is not None and not session.task.done():
            session.task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(session.task), timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass

        if session.state.status in ("queued", "running"):
            session.state.status = "cancelled"
            session.state.completed_at = datetime.now(timezone.utc)
            session.state.error_message = reason
            session.event_bus.emit(
                "cancelled",
                {"investigation_id": investigation_id, "reason": reason},
                agent="OrchestratorAgent",
                cycle=session.state.current_cycle,
            )
        return True

    def cleanup_expired(self) -> int:
        """Supprime les sessions expirées et purge leurs répertoires temporaires."""
        now = time.monotonic()
        expired_ids = [
            inv_id
            for inv_id, session in self._sessions.items()
            if (now - session.last_accessed) > self._ttl_seconds
            and (session.task is None or session.task.done())
        ]
        for inv_id in expired_ids:
            session = self._sessions.pop(inv_id, None)
            if session is not None:
                session.event_bus.close()
                shutil.rmtree(session.temp_dir, ignore_errors=True)
        return len(expired_ids)
