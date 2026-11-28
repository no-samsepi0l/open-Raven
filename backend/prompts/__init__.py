"""Prompts et playbook GEOINT pour les 4 agents Open-Raven."""

from functools import lru_cache
from pathlib import Path

PLAYBOOK_PATH = Path(__file__).resolve().parent / "geoint_playbook.md"


@lru_cache(maxsize=1)
def load_geoint_playbook() -> str:
    """Charge le playbook OSINT/GEOINT complet."""
    return PLAYBOOK_PATH.read_text(encoding="utf-8")
