"""Page passages, source choice, consensus labels and paper years."""

from types import SimpleNamespace

import pytest

from agents.consensus import ConsensusAgent, _Judgement
from agents.paper_matrix import PaperMatrixAgent
from agents.researcher import ResearcherAgent
from schemas.source import Source, SourceType
from tools.pdf_extractor import find_year
from tools.report_text import best_passages


def _source(url: str, score: float | None = 0.6, **kwargs) -> Source:
    return Source(title="T", url=url, snippet="s", score=score, **kwargs)


# ── Page passages ──────────────────────────────────────────────────────────

INTRO = "Welcome to our website, where we publish articles about many things every week. " * 4
MATCH = "Microplastics were found in human blood samples collected from 22 healthy donors. " * 4
OUTRO = "Please subscribe to our newsletter for more stories about travel and cooking. " * 4


def test_relevant_passage_is_kept_wherever_it_is_on_the_page():
    text = "\n\n".join([INTRO, OUTRO, MATCH])
    passages = best_passages(text, "microplastics in human blood", 500)
    assert "22 healthy donors" in passages and "newsletter" not in passages
    assert len(passages) <= 500


def test_gaps_between_passages_are_marked():
    text = "\n\n".join([MATCH, OUTRO, MATCH.replace("22", "35")])
    passages = best_passages(text, "microplastics in human blood", 720)
    assert passages.index("22 healthy") < passages.index("[...]") < passages.index("35 healthy")


@pytest.mark.parametrize("limit", [200, 400, 777, 1500, 5000])
def test_passages_stay_within_the_limit(limit):
    text = "\n\n".join([INTRO, MATCH, OUTRO] * 6)
    assert 0 < len(best_passages(text, "microplastics blood donors", limit)) <= limit


def test_short_page_is_returned_whole():
    assert best_passages("One.\n\nTwo.", "anything", 100) == "One.\n\nTwo."


# ── Source choice ──────────────────────────────────────────────────────────

def test_trusted_sources_win_close_calls_but_relevance_still_decides():
    blog = _source("https://blog.example.com/a", 0.70)
    journal = _source("https://www.nature.com/articles/x", 0.62)
    off_topic_journal = _source("https://www.nature.com/articles/y", 0.50)
    ordered = ResearcherAgent._best_first([off_topic_journal, blog, journal])
    assert ordered == [journal, blog, off_topic_journal]


def test_prompt_uses_three_web_pages_and_two_papers():
    web = [_source(f"https://example.com/{n}") for n in range(6)]
    papers = [_source(f"https://doi.org/10.1/{n}", None, source_type=SourceType.ACADEMIC) for n in range(3)]
    assert ResearcherAgent._prompt_sources(web + papers) == web[:3] + papers[:2]
    assert ResearcherAgent._prompt_sources(web) == web[:5]


# ── Consensus ──────────────────────────────────────────────────────────────

def _consensus(summary: str, caveats=(), limited: bool = False) -> str:
    sources = [_source(f"https://example.com/{n}") for n in range(24)]
    judgement = _Judgement(
        claim="C", supporting=list(range(1, 14)), contradicting=[14, 15, 16],
        summary=summary, caveats=list(caveats), evidence_is_limited=limited,
    )
    return ConsensusAgent()._build(judgement, sources).verdict


def test_strong_support_is_kept_for_settled_evidence():
    assert _consensus("Large trials agree on this effect.") == "Strong support"


def test_strong_is_held_back_when_evidence_is_unsettled():
    # The wording InsightForge 0.10.2 labelled "Strong support" (13 for, 3 against).
    real = (
        "While many studies identify these particles as a potential health threat, researchers frequently "
        "note that definitive evidence of adverse human health outcomes remains limited or requires further "
        "investigation."
    )
    assert _consensus(real) == "Moderate support"
    assert _consensus("Sources agree.", ["Most evidence is derived from in vitro models."]) == "Moderate support"
    assert _consensus("Sources agree.", limited=True) == "Moderate support"


# ── Paper years ────────────────────────────────────────────────────────────

def _pdf(*pages: str):
    return SimpleNamespace(pages=[SimpleNamespace(extract_text=lambda text=text: text) for text in pages])


@pytest.mark.parametrize("text, year", [
    ("arXiv:2504.10496v2  [cs.IR]  7 Aug 2025", 2025),
    ("arXiv:2512.02589v2 [cs.AI] 1 Feb 2026\nACM Reference Format:\nJ. Hou. 2026. PaperDebugger.", 2026),
    ("Published: 12 March 2024", 2024),
    ("Copyright \u00a9 2025, Ririe et al.", 2025),
    # Years of cited work, and arXiv numbers in references, are not the paper's year.
    ("As shown by Smith (2019) and arXiv:1706.03762, models improved in 2023.", None),
    ("", None),
])
def test_find_year(text, year):
    assert find_year(_pdf(text)) == year


def test_paper_compare_ignores_a_year_made_up_by_the_model():
    assert PaperMatrixAgent._authors_year("Li et al., 2024", 2025) == "Li et al., 2025"
    assert PaperMatrixAgent._authors_year("Li et al. (2024)", None) == "Li et al., year not stated"
    assert PaperMatrixAgent._authors_year("Not stated", 2025) == "Authors not stated, 2025"



# ── Parallel searches and downloads ────────────────────────────────────────

def test_parallel_downloads_keep_order_and_fallbacks(monkeypatch):
    import threading
    import time as clock
    from unittest.mock import MagicMock

    from schemas.research import SearchQueries

    running, most = [0], [0]
    lock = threading.Lock()

    def slow(value, delay=0.05):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        clock.sleep(delay)
        with lock:
            running[0] -= 1
        return value

    search = MagicMock()
    search.execute.side_effect = lambda query, max_results: slow(
        [_source(f"https://example.com/{query}/{n}") for n in range(3)] + [_source("https://example.com/shared")]
    )
    fetch = MagicMock()
    # Pages ending in 1 cannot be read and keep their snippet.
    fetch.fetch.side_effect = lambda url, max_chars, focus: slow("" if url.endswith("/1") else f"page text of {url} " * 3)

    agent = ResearcherAgent(search_tool=search, fetch_tool=fetch)
    start = clock.time()
    found = agent._collect_and_enrich_sources(SearchQueries(queries=["a", "b", "c", "d"]), focus="topic")
    took = clock.time() - start

    expected = [f"https://example.com/{q}/{n}" for q in "abcd" for n in range(3)]
    expected.insert(3, "https://example.com/shared")
    assert [str(s.url) for s in found] == expected  # same order and duplicates removed as before
    assert [s.snippet for s in found if str(s.url).endswith("/1")] == ["s"] * 4
    assert all(s.snippet.startswith("page text") for s in found if not str(s.url).endswith("/1"))
    assert most[0] == 5  # never more than PARALLEL_DOWNLOADS at once
    assert took < 0.5  # 4 searches + 13 downloads of 0.05s each take 0.85s one after another
