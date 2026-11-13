"""Tests for the student features: cite badge, reading path, study kit."""
import io
import os
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "test-key")

import pytest

from agents import study as study_module
from agents.study import StudyAgent, _KitDraft, _MisconceptionBatch, _MisconceptionDraft, _QuizDraft
from schemas.report import FinalReport, PaperExtract, PaperExtractionTable
from schemas.research import ResearchDocument, ResearchSection
from schemas.source import Source, SourceType
from schemas.study import Flashcard
from tools.reading_path import build_reading_path
from tools.source_credibility import GREEN, RED, YELLOW, assess_source, classify_source


def _src(url, title="Title", snippet="Some text.", **kw):
    return Source(title=title, url=url, snippet=snippet, **kw)


def _document(sources=None):
    sources = sources or [
        _src("https://www.nih.gov/intro", "An introduction to microplastics"),
        _src("https://www.nature.com/articles/a", "A systematic review of exposure", source_type=SourceType.ACADEMIC, venue="Nature"),
        _src("https://www.nature.com/articles/b", "Particle counts in tissue", source_type=SourceType.ACADEMIC, venue="Nature", cited_by=900),
    ]
    return ResearchDocument(
        topic="Microplastics", audience="Student", depth="Advanced",
        sections=[ResearchSection(title="Overview", summary="Summary text.", sources=sources)],
    )


def _report(markdown=None):
    return FinalReport(
        title="Microplastics",
        executive_summary="Overview.",
        markdown=markdown or "## Overview\n\nMicroplastics are small plastic particles found everywhere.\n\n---\n\n## Health\n\nEffects on health are still being studied.",
    )


# ---------------------------------------------------------------------------
# Can I cite this?
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,kwargs,badge,kind",
    [
        ("https://www.nature.com/articles/x", {"venue": "Nature"}, GREEN, "Research paper"),
        ("https://arxiv.org/abs/2101.00001", {}, YELLOW, "Preprint"),
        ("https://doi.org/10.1101/2020.01.01.123", {"source_type": SourceType.ACADEMIC, "doi": "10.1101/2020.01.01.123"}, YELLOW, "Preprint"),
        ("https://www.cdc.gov/page", {}, GREEN, "Government or university page"),
        ("https://www.reuters.com/article", {}, YELLOW, "News report"),
        ("https://www.ibm.com/blog/post", {}, YELLOW, "Company page"),
        ("https://en.wikipedia.org/wiki/Plastic", {}, RED, "Encyclopedia, blog or forum"),
        ("https://example.org/page", {}, YELLOW, "Unknown kind of source"),
    ],
)
def test_assess_source(url, kwargs, badge, kind):
    cred = assess_source(_src(url, **kwargs))
    assert (cred.badge, cred.kind) == (badge, kind)


def test_old_source_keeps_badge_but_warns():
    from datetime import date

    cred = assess_source(_src("https://www.nature.com/a", year=2005), today=date(2026, 1, 1))
    assert cred.badge == GREEN
    assert "2005" in cred.reason


def test_classify_source_unchanged_for_pipeline_alias():
    from graphs.pipeline import _classify_source

    assert _classify_source is classify_source
    assert classify_source("https://www.nasa.gov/x") == "government"


# ---------------------------------------------------------------------------
# Reading path
# ---------------------------------------------------------------------------


def test_reading_path_orders_intro_then_review_then_original():
    path = build_reading_path(_document())
    assert [s.level for s in path] == sorted(s.level for s in path)
    by_title = {s.title: s.level for s in path}
    assert by_title["An introduction to microplastics"] == 1
    assert by_title["A systematic review of exposure"] == 2
    assert by_title["Particle counts in tissue"] == 3
    assert [s.number for s in path] == [1, 2, 3]


def test_reading_path_skips_red_sources_and_uses_paper_table_finding():
    doc = _document([
        _src("https://en.wikipedia.org/wiki/Plastic", "Plastic"),
        _src("https://www.nature.com/articles/b", "Particle counts in tissue", source_type=SourceType.ACADEMIC),
    ])
    table = PaperExtractionTable(papers=[
        PaperExtract(title="Particle counts in tissue", url="https://www.nature.com/articles/b",
                     study_design="Observational study", key_finding="Particles were found in all samples.")
    ])
    path = build_reading_path(doc, table)
    assert [s.title for s in path] == ["Particle counts in tissue"]
    assert "Particles were found in all samples" in path[0].why


def test_reading_path_empty_when_no_usable_sources():
    assert build_reading_path(_document([_src("https://en.wikipedia.org/wiki/X")])) == []


# ---------------------------------------------------------------------------
# Study agent
# ---------------------------------------------------------------------------


def _kit_draft():
    good = _QuizDraft(question="What are microplastics?", options=["Tiny plastic pieces", "A metal", "A virus", "A mineral"],
                      correct_index=0, explanation="They are small plastic particles.", section="Overview")
    dup_options = _QuizDraft(question="Bad one", options=["A", "A", "B", "C"], correct_index=0, explanation="x")
    bad_index = _QuizDraft(question="Bad index", options=["A", "B", "C", "D"], correct_index=7, explanation="x")
    three = _QuizDraft(question="Three options", options=["A", "B", "C"], correct_index=0, explanation="x")
    return _KitDraft(
        flashcards=[Flashcard(front="Microplastic?", back="Plastic under 5 mm.", section="Overview"),
                    Flashcard(front="microplastic?", back="duplicate front"),
                    Flashcard(front="", back="empty front"),
                    Flashcard(front="Where?", back="Everywhere.", section="Not a real section")],
        quiz=[good, dup_options, bad_index, three],
    )


def test_study_agent_validates_and_shuffles():
    misc = _MisconceptionBatch(items=[
        _MisconceptionDraft(myth="Plastic is harmless", reality="Evidence is mixed.", source_numbers=[2, 99]),
        _MisconceptionDraft(myth="Invented source", reality="No such source.", source_numbers=[50]),
        _MisconceptionDraft(myth="No sources", reality="Nothing cited.", source_numbers=[]),
    ])
    with patch.object(study_module.BaseAgent, "_run_gemini_chain", side_effect=[misc, _kit_draft()]):
        result = StudyAgent().run(_report(), _document())

    kit = result.data.study_kit
    assert [m.myth for m in kit.misconceptions] == ["Plastic is harmless"]
    assert kit.misconceptions[0].source_numbers == [2]          # 99 dropped, 2 kept
    assert [c.front for c in kit.flashcards] == ["Microplastic?", "Where?"]
    assert kit.flashcards[1].section == ""                      # unknown section name cleared
    assert len(kit.quiz) == 1                                   # only the valid question survives
    q = kit.quiz[0]
    assert q.options[q.correct_index] == "Tiny plastic pieces"  # answer tracked through the shuffle
    assert sorted(q.options) == sorted(["Tiny plastic pieces", "A metal", "A virus", "A mineral"])


def test_study_agent_shuffle_is_stable():
    first = StudyAgent._shuffled("Q?", ["a", "b", "c", "d"], 1)
    assert StudyAgent._shuffled("Q?", ["a", "b", "c", "d"], 1) == first


def test_study_agent_keeps_kit_when_one_call_fails():
    def fake(self, schema, prompt, inputs):
        if schema is _MisconceptionBatch:
            raise RuntimeError("model overloaded")
        return _kit_draft()

    with patch.object(study_module.BaseAgent, "_run_gemini_chain", fake):
        result = StudyAgent().run(_report(), _document())
    kit = result.data.study_kit
    assert kit.misconceptions == []
    assert len(kit.flashcards) == 2 and len(kit.quiz) == 1


# ---------------------------------------------------------------------------
# Study kit is built on request, kept with the saved report, and printed in the PDF
# ---------------------------------------------------------------------------


def test_research_pipeline_has_no_study_step():
    from graphs.pipeline import pipeline

    assert "study" not in pipeline.get_graph().nodes


def test_library_update_report_keeps_the_study_kit(tmp_path, monkeypatch):
    from schemas.research import ResearchPlan
    from utils import library

    monkeypatch.setattr(library, "DB_PATH", tmp_path / "lib.db")
    plan = ResearchPlan(topic="Microplastics", audience="Student", depth="Advanced", keywords=["k"], sections=["Overview"])
    saved_id = library.save_session("me", "microplastics", plan, _document(), _report())

    misc = _MisconceptionBatch(items=[_MisconceptionDraft(myth="Plastic is harmless", reality="Evidence is mixed.", source_numbers=[1])])
    with patch.object(study_module.BaseAgent, "_run_gemini_chain", side_effect=[misc, _kit_draft()]):
        with_kit = StudyAgent().run(_report(), _document()).data

    assert library.update_report("someone else", saved_id, with_kit) is False
    assert library.update_report("me", saved_id, with_kit) is True
    loaded = library.load_session("me", saved_id)
    assert loaded["library_id"] == saved_id
    assert loaded["report"].study_kit.flashcards[0].front == "Microplastic?"


def test_pdf_contains_new_sections():
    from pypdf import PdfReader

    from tools.export import PDFExporter

    misc = _MisconceptionBatch(items=[_MisconceptionDraft(myth="Plastic is harmless", reality="Evidence is mixed.", source_numbers=[1])])
    with patch.object(study_module.BaseAgent, "_run_gemini_chain", side_effect=[misc, _kit_draft()]):
        report = StudyAgent().run(_report(), _document()).data

    pdf = PDFExporter().export(report, _document())
    text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)
    for expected in ("Reading Path", "Easy to Get Wrong", "Flashcards", "Practice Quiz", "Answer key", "Can cite"):
        assert expected in text


def test_pdf_without_study_kit_has_no_study_sections():
    from pypdf import PdfReader

    from tools.export import PDFExporter

    text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(PDFExporter().export(_report(), _document()))).pages)
    assert "Flashcards" not in text and "Practice Quiz" not in text
    assert "Reading Path" in text
