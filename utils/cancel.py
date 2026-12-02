"""
Stopping a research run that is already under way.

A run executes in its own thread (see utils/research_jobs.py) and carries a
stop signal. Code that is about to spend quota, or to wait, calls check() or
sleep() here. Outside a run there is no signal, so both behave normally.

A request that has already been sent cannot be recalled: the run stops as
soon as its answer arrives, and the answer is thrown away.
"""
from __future__ import annotations

import threading
import time
from contextvars import ContextVar

_signal: ContextVar[threading.Event | None] = ContextVar("research_stop_signal", default=None)


class RunCancelled(BaseException):
    """
    Raised inside a run that was terminated.

    It is not an Exception on purpose: the agents and the graph turn ordinary
    exceptions into retries, fallbacks or skipped steps, and a terminated run
    must not carry on through any of those.
    """


def use_signal(signal: threading.Event | None) -> None:
    """Attach a stop signal to the current thread's run."""
    _signal.set(signal)


def check() -> None:
    """Stop here if the run was terminated."""
    signal = _signal.get()
    if signal is not None and signal.is_set():
        raise RunCancelled()


def sleep(seconds: float) -> None:
    """time.sleep that ends at once when the run is terminated."""
    signal = _signal.get()
    if signal is None:
        time.sleep(seconds)
    else:
        signal.wait(seconds)
        check()
