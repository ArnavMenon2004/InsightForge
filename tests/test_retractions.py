"""Retracted papers must never be used as evidence. No test here uses the network."""

from unittest.mock import MagicMock

import pytest

from agents.researcher import ResearcherAgent
from schemas.research import ResearchPlan, ResearchSection, SectionSummary
from schemas.source import Source, SourceType
from tools.academic_search import AcademicSearchTool
from tools.retractions import find_retracted, paper_ids, title_says_retracted
from tools.source_credibility import RED, assess_source

TITLE = (
    "Impact of Microplastic Exposure on Human Health: A Systematic Review of Mechanisms, "
    "Biomarkers, and Clinical Outcomes"
)


def _source(url: str, title: str = "A page", **kwargs) -> Source:
    return Source(title=title, url=url, snippet="Text.", **kwargs)


def _provider(id_type: str, value: str) -> MagicMock:
    """OpenAlex that knows one retracted paper, under one kind of id."""
    provider = MagicMock()
    provider.find_retracted.side_effect = lambda kind, ids: (
        [{"title": TITLE, "ids": {id_type: value}}] if kind == id_type else []
    )
    return provider


@pytest.mark.parametrize("title, expected", [
    ("Retracted: Impact of Microplastic Exposure", True),
    ("RETRACTED ARTICLE: Something", True),
    ("[Retracted] Something", True),
    ("Retraction notice to \u201cSomething\u201d", True),
    ("Retraction: Something", True),
    ("Retraction rates in medical journals", False),
    ("Why papers are retracted", False),
    ("Retracted papers still get cited", False),
])
def test_title_says_retracted(title, expected):
    assert title_says_retracted(title) is expected


@pytest.mark.parametrize("url, expected", [
    ("https://pmc.ncbi.nlm.nih.gov/articles/PMC12848325", {"pmcid": "12848325"}),
    ("https://pubmed.ncbi.nlm.nih.gov/41613683/", {"pmid": "41613683"}),
    ("https://www.nature.com/articles/s41586-025-09848-5", {"doi": "10.1038/s41586-025-09848-5"}),
    ("https://onlinelibrary.wiley.com/doi/full/10.1002/abc.123/full", {"doi": "10.1002/abc.123"}),
    ("https://example.com/blog", {}),
])
def test_paper_ids(url, expected):
    assert paper_ids(_source(url)) == expected


@pytest.mark.parametrize("url, id_type, value", [
    ("https://pmc.ncbi.nlm.nih.gov/articles/PMC12848325", "pmcid",
     "https://www.ncbi.nlm.nih.gov/pmc/articles/12848325"),
    ("https://pubmed.ncbi.nlm.nih.gov/41613683/", "pmid", "https://pubmed.ncbi.nlm.nih.gov/41613683"),
    ("https://doi.org/10.7759/cureus.100295", "doi", "https://doi.org/10.7759/Cureus.100295"),
])
def test_retraction_found_by_each_kind_of_id(url, id_type, value):
    other = _source("https://pubmed.ncbi.nlm.nih.gov/1/")
    assert find_retracted([_source(url), other], _provider(id_type, value)) == {url}


def test_copy_under_another_address_is_found_by_title():
    """The case InsightForge 0.10.2 missed: two copies, one with a cut-off title."""
    pmc = _source("https://pmc.ncbi.nlm.nih.gov/articles/PMC12848325", TITLE[:85])
    copy = _source("https://dermatology.cureus.com/articles/428553.pdf", TITLE + " | Cureus")
    unrelated = _source("https://example.com/x", "Impact of Microplastic Exposure on Human Health")
    provider = _provider("pmcid", "https://www.ncbi.nlm.nih.gov/pmc/articles/12848325")
    assert find_retracted([pmc, copy, unrelated], provider) == {str(pmc.url), str(copy.url)}


def test_lookups_are_batched_and_skipped_without_ids():
    provider = MagicMock()
    provider.find_retracted.return_value = []
    find_retracted([_source("https://example.com/a")], provider)
    provider.find_retracted.assert_not_called()

    find_retracted([_source(f"https://pubmed.ncbi.nlm.nih.gov/{n}/") for n in range(40)], provider)
    assert provider.find_retracted.call_count == 1


def test_retracted_badge_is_red():
    badge = assess_source(_source("https://doi.org/10.1/x", "Retracted: A study", source_type=SourceType.ACADEMIC))
    assert badge.badge == RED and badge.kind == "Retracted paper"


def test_paper_search_drops_retracted_and_withdrawn_papers():
    work = {"id": "https://openalex.org/W1", "title": "T", "abstract_inverted_index": {"Text": [0]}}
    assert AcademicSearchTool._from_openalex(work) is not None
    assert AcademicSearchTool._from_openalex({**work, "is_retracted": True}) is None

    paper = {"title": "T", "abs_url": "https://arxiv.org/abs/1", "abstract": "We study withdrawn drugs."}
    assert AcademicSearchTool._from_arxiv(paper) is not None
    paper["abstract"] = "This paper has been withdrawn by the authors."
    assert AcademicSearchTool._from_arxiv(paper) is None


def _agent(flagged) -> ResearcherAgent:
    agent = ResearcherAgent(search_tool=MagicMock(), fetch_tool=MagicMock(), find_retracted=flagged)
    agent._summarise_section = MagicMock(return_value=SectionSummary(summary="new summary"))
    return agent


PLAN = ResearchPlan(topic="T", audience="Student", depth="Basic", keywords=[], sections=["S"])


def _section() -> ResearchSection:
    return ResearchSection(
        title="S", summary="old summary",
        sources=[_source(f"https://example.com/{n}") for n in range(7)],
    )


def test_section_written_from_a_retracted_paper_is_written_again():
    agent, saved = _agent(lambda sources: {"https://example.com/1"}), []
    section = agent._leave_out_retracted([_section()], PLAN, saved.append)[0]

    assert section.summary == "new summary"
    assert [str(s.url) for s in section.retracted] == ["https://example.com/1"]
    assert "https://example.com/1" not in [str(s.url) for s in section.sources]
    used = agent._summarise_section.call_args.args[1]
    assert "https://example.com/1" not in [str(s.url) for s in used]
    assert saved == [section]  # a resumed run starts from the corrected section


def test_unused_retracted_paper_costs_no_extra_request():
    agent = _agent(lambda sources: {"https://example.com/6"})
    section = agent._leave_out_retracted([_section()], PLAN, None)[0]
    assert section.summary == "old summary" and len(section.sources) == 6
    agent._summarise_section.assert_not_called()


def test_failed_check_does_not_stop_the_report():
    def broken(sources):
        raise RuntimeError("OpenAlex is down")

    section = _section()
    assert _agent(broken)._leave_out_retracted([section], PLAN, None) == [section]
