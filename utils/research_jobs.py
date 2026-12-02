"""
Research runs that do not depend on the browser page.

Streamlit stops a page's script whenever the user clicks something or the
browser disconnects, and forgets the page about two minutes later. A run
started inside the script would die with it. Here each run gets its own
thread, and the page only looks at its progress. The browser keeps the run's
id in a cookie, so a reload or a lost connection does not lose the run.

Runs live in the memory of the app's process. If the app itself is closed,
the run ends, but its finished sections are still on disk (utils/checkpoint.py)
and the same topic continues from them.
"""
from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

from utils import cancel, checkpoint, library
from utils.logger import logger

RUNNING, DONE, FAILED, TERMINATED = "running", "done", "failed", "terminated"

# Ended runs are kept this long so a page that comes back later can show them.
KEEP_HOURS = 12
KEEP_AT_MOST = 20


class AlreadyRunning(Exception):
    """The same topic with the same settings is being researched already."""

    def __init__(self, job: "ResearchJob") -> None:
        super().__init__("already running")
        self.job = job


class ResearchJob:
    """One run: its inputs, its latest state and how it ended."""

    def __init__(self, inputs: dict[str, Any], library_name: str) -> None:
        self.id = secrets.token_urlsafe(16)  # cannot be guessed, so runs stay private
        self.inputs = dict(inputs)
        self.key = checkpoint.key_for(inputs)
        self.library_name = library_name
        self.library_id: int | None = None
        self.state: dict[str, Any] = dict(inputs)
        self.status = RUNNING
        self.error = ""
        self.started_at = time.time()
        self.ended_at: float | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self.status == RUNNING

    @property
    def minutes(self) -> int:
        return int(((self.ended_at or time.time()) - self.started_at) // 60)

    def terminate(self) -> None:
        """Stop the run. It sends no new requests from this moment."""
        with self._lock:
            if self.status == RUNNING:
                self._stop.set()
                self.status, self.ended_at = TERMINATED, time.time()
                logger.info("Research job: terminated by the user.")

    def save(self, library_name: str) -> int | None:
        """Save a finished report to a library, at most once. Returns its row id."""
        with self._lock:
            return self._save(library_name)

    def _save(self, library_name: str) -> int | None:
        if self.library_id is None and self.state.get("report") and library.normalise_owner(library_name):
            self.library_id = library.save_session(
                library_name, self.inputs["query"],
                self.state["plan"], self.state["document"], self.state["report"],
            )
        return self.library_id

    def _finish(self, status: str, error: str = "") -> None:
        # Decided under the lock, so a run can end only one way.
        with self._lock:
            if self.status != RUNNING:
                return
            if status == DONE:
                # Saved here so the report is kept even if no page is open.
                self._save(self.library_name)
            self.status, self.error, self.ended_at = status, error, time.time()

    def _run(self, stream: Callable[..., Any]) -> None:
        cancel.use_signal(self._stop)
        try:
            for state in stream(self.inputs, stream_mode="values"):
                cancel.check()
                self.state = dict(state)
            if self.state.get("error"):
                self._finish(FAILED, str(self.state["error"]))
            elif not self.state.get("report"):
                self._finish(FAILED, "The pipeline finished without producing a report.")
            else:
                self._finish(DONE)
        except cancel.RunCancelled:
            logger.info("Research job: stopped.")
        except BaseException as exc:  # a thread has no one else to report to
            logger.exception("Research job: pipeline failed.")
            self._finish(FAILED, str(exc) or type(exc).__name__)


_jobs: dict[str, ResearchJob] = {}
_jobs_lock = threading.Lock()


def _forget_old_jobs() -> None:
    ended = sorted((j for j in _jobs.values() if not j.running), key=lambda j: j.ended_at or 0, reverse=True)
    limit = time.time() - KEEP_HOURS * 3600
    for position, job in enumerate(ended):
        if position >= KEEP_AT_MOST or (job.ended_at or 0) < limit:
            del _jobs[job.id]


def start(inputs: dict[str, Any], library_name: str = "", stream: Callable[..., Any] | None = None) -> ResearchJob:
    """
    Start a run in the background and return its job.

    Raises AlreadyRunning if an identical run is active, because both would
    use the same saved progress and spend quota twice.
    """
    if stream is None:
        from graphs.pipeline import pipeline
        stream = pipeline.stream

    job = ResearchJob(inputs, library_name)
    with _jobs_lock:
        _forget_old_jobs()
        for other in _jobs.values():
            if other.running and other.key == job.key:
                raise AlreadyRunning(other)
        _jobs[job.id] = job
    threading.Thread(target=job._run, args=(stream,), name=f"research-{job.id[:6]}", daemon=True).start()
    return job


def clear_progress(job: ResearchJob) -> bool:
    """Delete a run's saved progress, unless the same topic is running again."""
    with _jobs_lock:
        if any(other.running and other.key == job.key for other in _jobs.values()):
            return False
        checkpoint.clear(job.key)
        return True


def get(job_id: str | None) -> ResearchJob | None:
    return _jobs.get(job_id) if job_id else None
