"""Runs must survive the page, never start twice, and stop when terminated."""

import threading
import time
from types import SimpleNamespace

import pytest

from agents.base_agent import BaseAgent
from utils import cancel, research_jobs

INPUTS = {"query": "Topic", "audience": "Student", "depth": "Basic", "use_academic": True}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(research_jobs, "_jobs", {})
    monkeypatch.setattr(BaseAgent, "_recent_calls", type(BaseAgent._recent_calls)())
    yield
    for job in list(research_jobs._jobs.values()):
        job.terminate()


def _wait(condition, seconds: float = 5) -> None:
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def _report_state() -> dict:
    return {**INPUTS, "plan": "plan", "document": "document", "report": "report"}


def test_run_finishes_without_any_page():
    release = threading.Event()

    def stream(inputs, stream_mode):
        yield dict(inputs)
        release.wait(5)
        yield _report_state()

    job = research_jobs.start(INPUTS, stream=stream)
    assert job.running and research_jobs.get(job.id) is job
    release.set()
    _wait(lambda: not job.running)
    assert job.status == research_jobs.DONE and job.state["report"] == "report"


def test_same_topic_cannot_run_twice_but_can_run_again_later():
    release = threading.Event()

    def stream(inputs, stream_mode):
        release.wait(5)
        yield _report_state()

    first = research_jobs.start(INPUTS, stream=stream)
    with pytest.raises(research_jobs.AlreadyRunning) as already:
        # Spacing and capitals do not make it a different topic.
        research_jobs.start({**INPUTS, "query": "  TOPIC "}, stream=stream)
    assert already.value.job is first  # so a second tab can show the run
    release.set()
    _wait(lambda: not first.running)
    assert research_jobs.start(INPUTS, stream=stream).id != first.id


def test_terminate_stops_a_wait_and_sends_no_more_requests():
    sent, waiting = [], threading.Event()

    class Chain:
        def invoke(self, inputs):
            sent.append(inputs)
            waiting.set()
            raise RuntimeError("503 UNAVAILABLE")  # leads to a 15 second wait

    def stream(inputs, stream_mode):
        # An agent's fallback catches errors; it must not catch a termination.
        try:
            BaseAgent("Test")._invoke_with_retry(Chain(), "x")
        except Exception:
            sent.append("fallback")
        yield _report_state()

    job = research_jobs.start(INPUTS, stream=stream)
    assert waiting.wait(5)
    start = time.time()
    job.terminate()
    assert not job.running and job.status == research_jobs.TERMINATED
    _wait(lambda: not any(t.name == f"research-{job.id[:6]}" for t in threading.enumerate()))
    assert time.time() - start < 3
    assert sent == ["x"]
    assert "report" not in job.state


def test_answer_that_arrives_after_terminate_is_thrown_away():
    asked, answer = threading.Event(), threading.Event()
    used = []

    class Chain:
        def invoke(self, inputs):
            asked.set()
            answer.wait(5)
            return "late answer"

    def stream(inputs, stream_mode):
        used.append(BaseAgent("Test")._invoke_with_retry(Chain(), "x"))
        yield _report_state()

    job = research_jobs.start(INPUTS, stream=stream)
    assert asked.wait(5)
    job.terminate()
    answer.set()
    _wait(lambda: not any(t.name == f"research-{job.id[:6]}" for t in threading.enumerate()))
    assert used == [] and job.status == research_jobs.TERMINATED


def test_topic_can_be_started_again_right_after_terminate():
    def stream(inputs, stream_mode):
        while True:
            cancel.sleep(0.05)
            yield dict(inputs)

    first = research_jobs.start(INPUTS, stream=stream)
    first.terminate()
    second = research_jobs.start(INPUTS, stream=stream)
    assert second.running and not first.running


def test_terminating_one_run_leaves_the_others_alone():
    def stream(inputs, stream_mode):
        while True:
            cancel.sleep(0.02)
            yield dict(inputs)

    first = research_jobs.start(INPUTS, stream=stream)
    second = research_jobs.start({**INPUTS, "query": "Another"}, stream=stream)
    first.terminate()
    time.sleep(0.2)
    assert second.running


def test_real_graph_stops_between_steps_and_keeps_saved_progress(monkeypatch):
    """The graph's own error handling must not swallow a termination."""
    from graphs import pipeline as graph

    in_plan, go_on, cleared = threading.Event(), threading.Event(), []
    monkeypatch.setattr(graph.checkpoint, "load_plan", lambda key: None)
    monkeypatch.setattr(graph.checkpoint, "save_plan", lambda key, plan: None)
    monkeypatch.setattr(graph.checkpoint, "clear", cleared.append)

    class Planner:
        def run(self, **kwargs):
            in_plan.set()
            go_on.wait(5)
            return SimpleNamespace(data=SimpleNamespace(sections=["A"]))

    class Researcher:
        def __init__(self, **kwargs):
            raise AssertionError("research started after the run was terminated")

    monkeypatch.setattr(graph, "PlannerAgent", Planner)
    monkeypatch.setattr(graph, "ResearcherAgent", Researcher)

    job = research_jobs.start(INPUTS, stream=graph.build_pipeline().stream)
    assert in_plan.wait(5)
    job.terminate()
    go_on.set()
    _wait(lambda: not any(t.name == f"research-{job.id[:6]}" for t in threading.enumerate()))
    assert job.status == research_jobs.TERMINATED and cleared == []


def test_errors_are_reported():
    def broken(inputs, stream_mode):
        yield dict(inputs)
        raise ValueError("boom")

    job = research_jobs.start(INPUTS, stream=broken)
    _wait(lambda: not job.running)
    assert (job.status, job.error) == (research_jobs.FAILED, "boom")

    job = research_jobs.start(INPUTS, stream=lambda i, stream_mode: iter([{**i, "error": "503"}]))
    _wait(lambda: not job.running)
    assert (job.status, job.error) == (research_jobs.FAILED, "503")


def test_report_is_saved_once_even_with_no_page_open(monkeypatch):
    saved = []
    monkeypatch.setattr(research_jobs.library, "save_session", lambda *a: saved.append(a) or 7)
    job = research_jobs.start(INPUTS, "Demo", stream=lambda i, stream_mode: iter([_report_state()]))
    _wait(lambda: not job.running)
    assert job.library_id == 7 and job.save("Demo") == 7
    assert len(saved) == 1 and saved[0][0] == "Demo"


def test_old_runs_are_forgotten_but_active_ones_are_not(monkeypatch):
    monkeypatch.setattr(research_jobs, "KEEP_AT_MOST", 2)

    def forever(inputs, stream_mode):
        while True:
            cancel.sleep(0.05)
            yield dict(inputs)

    active = research_jobs.start({**INPUTS, "query": "active"}, stream=forever)
    for n in range(5):
        job = research_jobs.start({**INPUTS, "query": str(n)}, stream=lambda i, stream_mode: iter([_report_state()]))
        _wait(lambda: not job.running)
    research_jobs._forget_old_jobs()
    assert research_jobs.get(active.id) is active
    assert len(research_jobs._jobs) == 3


def test_outside_a_run_nothing_is_cancelled():
    cancel.check()
    cancel.sleep(0)


def test_progress_is_not_cleared_while_the_topic_runs_again(monkeypatch):
    cleared = []
    monkeypatch.setattr(research_jobs.checkpoint, "clear", cleared.append)

    def forever(inputs, stream_mode):
        while True:
            cancel.sleep(0.05)
            yield dict(inputs)

    first = research_jobs.start(INPUTS, stream=forever)
    first.terminate()
    second = research_jobs.start(INPUTS, stream=forever)
    assert research_jobs.clear_progress(first) is False and cleared == []
    second.terminate()
    assert research_jobs.clear_progress(first) is True and cleared == [first.key]


def test_daily_limit_is_not_retried():
    sent = []

    class Chain:
        def invoke(self, inputs):
            sent.append(inputs)
            raise RuntimeError("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    start = time.time()
    with pytest.raises(RuntimeError):
        BaseAgent("Test")._invoke_with_retry(Chain(), "x")
    assert sent == ["x"] and time.time() - start < 2
