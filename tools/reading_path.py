"""
Reading path: the run's sources put in the order a newcomer should read them,
from plain-language introductions to the original studies.

Rule-based (no LLM calls), so it costs no Gemini requests and works for
reports saved before this feature existed. Each source gets a level:

  1 Start here   introductions, explainers, government/university pages, news explainers
  2 Go deeper    review articles, surveys and meta-analyses
  3 Advanced     original studies, technical papers and preprints

Sources the "Can I cite this?" rules mark red are left out: a path should
not send a student to pages they cannot use in coursework.
"""
from __future__ import annotations

from dataclasses import dataclass

from schemas.report import PaperExtractionTable
from schemas.research import ResearchDocument
from schemas.source import Source, SourceType
from tools.report_text import unique_sources
from tools.source_credibility import RED, Credibility, assess_source, classify_source

LEVELS = {
    1: ("Start here", "Plain-language introductions. Read these first to get the big picture."),
    2: ("Go deeper", "Reviews and surveys that pull many studies together."),
    3: ("Advanced", "Original studies and technical papers. Read these once the basics make sense."),
}
MAX_PER_LEVEL = 5

_INTRO_WORDS = (
    "introduction", "intro to", "primer", "overview", "basics", "beginner", "what is",
    "guide", "explained", "explainer", "tutorial", "fundamentals", "101", "handbook",
    "frequently asked", "faq", "for dummies", "in a nutshell",
)
_REVIEW_WORDS = (
    "review", "survey", "meta-analysis", "systematic", "state of the art", "state-of-the-art",
    "perspective", "roadmap", "challenges and opportunities", "taxonomy", "tutorial",
)
_TECHNICAL_WORDS = (
    "we propose", "we present", "algorithm", "theorem", "proof", "monte carlo", "simulation",
    "benchmark", "experimental", "novel", "framework for", "randomized", "cohort",
)
_REVIEW_DESIGNS = {"systematic review", "meta-analysis", "review"}


@dataclass(frozen=True)
class PathStep:
    number: int            # position in the whole path, from 1
    level: int             # 1, 2 or 3
    source_number: int     # number in the Sources tab
    title: str
    url: str
    kind: str              # from the credibility rules, e.g. "Research paper"
    badge: str             # green / yellow
    why: str               # one line on what the student gets from it
    meta: str              # authors, venue, year when known


def _has(text: str, words) -> bool:
    text = text.lower()
    return any(w in text for w in words)


def _level(source: Source, cred: Credibility, design: str | None) -> tuple[int, str]:
    """(level, why) for one source."""
    text = f"{source.title} {source.snippet[:400]}"
    kind = "academic" if source.source_type == SourceType.ACADEMIC else classify_source(str(source.url))

    if kind == "academic":
        if (design or "").lower() in _REVIEW_DESIGNS or _has(source.title, _REVIEW_WORDS):
            return 2, "A review that summarises many studies, so it is a good map of the field."
        if _has(source.title, _INTRO_WORDS):
            return 1, "A paper written to introduce the subject."
        why = "An original study."
        if _has(text, _TECHNICAL_WORDS) or source.cited_by is not None:
            why = "An original technical study; read it after the reviews."
        return 3, why

    if _has(text, _INTRO_WORDS):
        return 1, "Written to introduce the subject in plain language."
    if kind == "government":
        return 1, "A public body or university explaining the topic; usually clear and reliable."
    if kind == "news":
        return 1, "A news article. Easy to read for background; check the study behind any claim."
    if kind == "industry":
        return 2, "A company's own account. Useful detail, but read it knowing the company's interests."
    if _has(text, _REVIEW_WORDS):
        return 2, "Gives an overview of the area."
    return 2, "Adds detail on the topic."


def _meta(source: Source) -> str:
    who = ""
    if source.authors:
        who = ", ".join(source.authors[:3]) + (" et al." if len(source.authors) > 3 else "")
    return " · ".join(str(b) for b in (who, source.venue, source.year) if b)


def build_reading_path(
    document: ResearchDocument,
    paper_extracts: PaperExtractionTable | None = None,
) -> list[PathStep]:
    """Sources ordered Start here → Go deeper → Advanced, at most MAX_PER_LEVEL each."""
    designs = {p.url: p.study_design for p in (paper_extracts.papers if paper_extracts else [])}
    findings = {p.url: p.key_finding for p in (paper_extracts.papers if paper_extracts else [])}

    buckets: dict[int, list[tuple[float, int, Source, Credibility, str]]] = {1: [], 2: [], 3: []}
    for number, source in enumerate(unique_sources(document), start=1):
        cred = assess_source(source)
        if cred.badge == RED:
            continue
        url = str(source.url)
        level, why = _level(source, cred, designs.get(url))
        if level == 3 and findings.get(url):
            why = f"Original study. Finding: {findings[url].rstrip('.')}."
        # Within a level: better search relevance first; for papers, more cited first.
        rank = (source.cited_by or 0) / 1000 + (source.score or 0)
        buckets[level].append((rank, number, source, cred, why))

    steps: list[PathStep] = []
    for level in (1, 2, 3):
        chosen = sorted(buckets[level], key=lambda item: (-item[0], item[1]))[:MAX_PER_LEVEL]
        for _, number, source, cred, why in chosen:
            steps.append(
                PathStep(
                    number=len(steps) + 1,
                    level=level,
                    source_number=number,
                    title=source.title,
                    url=str(source.url),
                    kind=cred.kind,
                    badge=cred.badge,
                    why=why,
                    meta=_meta(source),
                )
            )
    return steps
