"""
Research library: saved reports in a local SQLite file.

Every row belongs to an ``owner`` (the library name typed in the sidebar),
and every read, load and delete is filtered by it, so people sharing one
deployment do not see each other's reports. The name is a separator, not
a password.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from schemas.report import FinalReport
from schemas.research import ResearchDocument, ResearchPlan
from utils.logger import logger

DB_PATH = Path(__file__).resolve().parent.parent / "research_library.db"


def normalise_owner(name: str) -> str:
    return " ".join((name or "").lower().split())[:60]


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS research_sessions (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            owner          TEXT    NOT NULL,
            query          TEXT    NOT NULL,
            title          TEXT    DEFAULT '',
            audience       TEXT    DEFAULT '',
            depth          TEXT    DEFAULT '',
            sources_count  INTEGER DEFAULT 0,
            sections_count INTEGER DEFAULT 0,
            confidence     TEXT    DEFAULT '',
            created_at     TEXT    NOT NULL,
            plan_json      TEXT    NOT NULL,
            document_json  TEXT    NOT NULL,
            report_json    TEXT    NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_owner ON research_sessions(owner, created_at)")
    return conn


def save_session(owner: str, query: str, plan, document, report) -> int | None:
    """Save a finished run under *owner*. Returns the new row id, or None on failure."""
    owner = normalise_owner(owner)
    if not owner:
        return None
    try:
        urls = {str(s.url) for sec in document.sections for s in sec.sources}
        with _connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO research_sessions
                    (owner, query, title, audience, depth, sources_count, sections_count,
                     confidence, created_at, plan_json, document_json, report_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    owner,
                    query,
                    report.title,
                    plan.audience or "",
                    plan.depth or "",
                    len(urls),
                    len(document.sections),
                    report.fact_check.overall_confidence if report.fact_check else "",
                    datetime.now().isoformat(timespec="seconds"),
                    plan.model_dump_json(),
                    document.model_dump_json(),
                    report.model_dump_json(),
                ),
            )
            return cur.lastrowid
    except Exception:
        logger.exception("Library: could not save the report.")
        return None


def list_sessions(owner: str, search: str = "", limit: int = 30) -> list[dict]:
    """Newest-first metadata rows for *owner*, optionally filtered by text."""
    owner = normalise_owner(owner)
    if not owner:
        return []
    try:
        pattern = f"%{search.strip()}%"
        with _connect() as conn:
            rows = conn.execute(
                """
                SELECT id, query, title, audience, depth, sources_count,
                       sections_count, confidence, created_at
                FROM research_sessions
                WHERE owner = ? AND (query LIKE ? OR title LIKE ?)
                ORDER BY created_at DESC, id DESC LIMIT ?
                """,
                (owner, pattern, pattern, limit),
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        logger.exception("Library: could not list reports.")
        return []


def load_session(owner: str, session_id: int) -> dict | None:
    """Return {query, created_at, plan, document, report} for one saved run, or None."""
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT * FROM research_sessions WHERE id = ? AND owner = ?",
                (session_id, normalise_owner(owner)),
            ).fetchone()
        if row is None:
            return None
        return {
            "library_id": row["id"],
            "query": row["query"],
            "created_at": row["created_at"],
            "plan": ResearchPlan.model_validate_json(row["plan_json"]),
            "document": ResearchDocument.model_validate_json(row["document_json"]),
            "report": FinalReport.model_validate_json(row["report_json"]),
        }
    except Exception:
        logger.exception(f"Library: could not load report {session_id}.")
        return None


def update_report(owner: str, session_id: int | None, report) -> bool:
    """Replace the stored report of a saved run (used when a study kit is added later)."""
    if not session_id or not normalise_owner(owner):
        return False
    try:
        with _connect() as conn:
            cur = conn.execute(
                "UPDATE research_sessions SET report_json = ? WHERE id = ? AND owner = ?",
                (report.model_dump_json(), session_id, normalise_owner(owner)),
            )
            return cur.rowcount > 0
    except Exception:
        logger.exception(f"Library: could not update report {session_id}.")
        return False


def delete_session(owner: str, session_id: int) -> bool:
    try:
        with _connect() as conn:
            cur = conn.execute(
                "DELETE FROM research_sessions WHERE id = ? AND owner = ?",
                (session_id, normalise_owner(owner)),
            )
            return cur.rowcount > 0
    except Exception:
        logger.exception(f"Library: could not delete report {session_id}.")
        return False
