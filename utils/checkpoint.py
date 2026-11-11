"""
Saved progress for a research run, so a failed run can be resumed.

A run is identified by its inputs (topic, audience, depth, academic
switch). Its plan and every finished research section are written to a
small JSON file as they complete. Running the same inputs again within
RESUME_HOURS reuses them instead of paying for the searches and LLM calls
again. The file is deleted when a run finishes, so a completed topic
always starts fresh next time.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from config.settings import RESUME_HOURS
from schemas.research import ResearchPlan, ResearchSection
from utils.logger import logger

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "research"


def key_for(state: dict) -> str:
    """Stable id for a run's inputs."""
    parts = [
        " ".join(str(state.get("query", "")).lower().split()),
        str(state.get("audience") or ""),
        str(state.get("depth") or ""),
        "academic" if state.get("use_academic") else "web",
    ]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:20]


def _path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _read(key: str) -> dict | None:
    path = _path(key)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - data.get("saved_at", 0) > RESUME_HOURS * 3600:
            path.unlink(missing_ok=True)
            return None
        return data
    except FileNotFoundError:
        return None
    except Exception:
        logger.warning("Checkpoint: unreadable progress file ignored.")
        return None


def _write(key: str, data: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        data["saved_at"] = time.time()
        _path(key).write_text(json.dumps(data), encoding="utf-8")
    except Exception:
        # Saving progress is a convenience; never fail a run over it.
        logger.warning("Checkpoint: could not save progress.")


def load_plan(key: str) -> ResearchPlan | None:
    data = _read(key)
    try:
        return ResearchPlan.model_validate(data["plan"]) if data and data.get("plan") else None
    except Exception:
        return None


def save_plan(key: str, plan: ResearchPlan) -> None:
    _write(key, {"plan": plan.model_dump(mode="json"), "sections": {}})


def load_sections(key: str) -> dict[str, ResearchSection]:
    """Finished sections of an earlier attempt, by section title."""
    data = _read(key)
    out: dict[str, ResearchSection] = {}
    for title, raw in ((data or {}).get("sections") or {}).items():
        try:
            out[title] = ResearchSection.model_validate(raw)
        except Exception:
            continue
    return out


def save_section(key: str, section: ResearchSection) -> None:
    data = _read(key)
    if data is None:
        return
    data.setdefault("sections", {})[section.title] = section.model_dump(mode="json")
    _write(key, data)


def clear(key: str) -> None:
    try:
        _path(key).unlink(missing_ok=True)
    except Exception:
        pass
