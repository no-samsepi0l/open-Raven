"""Prompts and GEOINT playbook for the 4 Open-Raven agents."""

from functools import lru_cache
from pathlib import Path

PLAYBOOK_PATH = Path(__file__).resolve().parent / "geoint_playbook.md"


@lru_cache(maxsize=1)
def load_geoint_playbook() -> str:
    """Loads the complete OSINT/GEOINT playbook."""
    return PLAYBOOK_PATH.read_text(encoding="utf-8")
