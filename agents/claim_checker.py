from __future__ import annotations

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from prompts.papers import CLAIM_CHECK_PROMPT
from schemas.source import Source
from tools.academic_search import AcademicSearchTool
from tools.report_text import best_excerpt


class ClaimPaper(BaseModel):
    """One retrieved paper, how it bears on the claim, and the text it was judged on."""

    title: str
    url: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    stance: str  # "supports", "contradicts" or "mentions"
    excerpt: str  # taken from the abstract by code, not written by the model


class ClaimCheckResult(BaseModel):
    claim: str
    verdict: str  # computed in code from the counts
    supporting: int = 0
    contradicting: int = 0
    mentioning: int = 0
    considered: int = 0  # papers retrieved and read
    summary: str = ""
    papers: list[ClaimPaper] = Field(default_factory=list)


class _Sorting(BaseModel):
    supporting: list[int] = Field(default_factory=list)
    contradicting: list[int] = Field(default_factory=list)
    mentioning: list[int] = Field(default_factory=list)
    summary: str


class ClaimCheckAgent(BaseAgent):
    """
    Checks a claim the user typed against papers from the scholarly APIs.

    The paper search is free. One LLM call sorts the retrieved papers into
    supporting / contradicting / mentioning; the counts and verdict are
    computed in code, and every paper's details and excerpt come from the
    retrieved record. If too few papers are found, no call is made.
    """

    MAX_PAPERS = 8
    EXCERPT_CHARS = 420
    MIN_TAKING_A_SIDE = 3  # below this the verdict is "Not enough evidence"

    def __init__(self, search_tool: AcademicSearchTool | None = None) -> None:
        super().__init__("Claim Check Agent")
        self._search = search_tool or AcademicSearchTool()

    def check(self, claim: str) -> ClaimCheckResult:
        claim = " ".join(claim.split())
        papers = self._search.execute(claim, max_results=self.MAX_PAPERS)

        if len(papers) < 2:
            return ClaimCheckResult(
                claim=claim, verdict="Not enough evidence", considered=len(papers),
                summary="Too few papers matching this claim were found to judge it. "
                        "Try wording it with the key technical terms.",
            )

        excerpts = [best_excerpt(self._abstract(p), claim, self.EXCERPT_CHARS) for p in papers]
        sorting: _Sorting = self._run_gemini_chain(
            schema=_Sorting,
            prompt=CLAIM_CHECK_PROMPT,
            inputs={
                "claim": claim,
                "papers_text": "\n".join(
                    f"[{i}] {p.title[:120]}: {e}" for i, (p, e) in enumerate(zip(papers, excerpts), start=1)
                ),
            },
        )

        placed: dict[int, str] = {}
        for stance, numbers in (
            ("contradicts", sorting.contradicting),
            ("supports", sorting.supporting),
            ("mentions", sorting.mentioning),
        ):
            for n in numbers:
                if 1 <= n <= len(papers) and n not in placed:
                    placed[n] = stance

        count = lambda stance: sum(1 for v in placed.values() if v == stance)
        return ClaimCheckResult(
            claim=claim,
            verdict=self._verdict(count("supports"), count("contradicts")),
            supporting=count("supports"),
            contradicting=count("contradicts"),
            mentioning=count("mentions"),
            considered=len(papers),
            summary=sorting.summary.strip(),
            papers=[
                ClaimPaper(
                    title=papers[n - 1].title, url=str(papers[n - 1].url),
                    authors=papers[n - 1].authors or [], year=papers[n - 1].year,
                    venue=papers[n - 1].venue, stance=stance, excerpt=excerpts[n - 1],
                )
                for n, stance in sorted(placed.items(), key=lambda kv: ("supports", "contradicts", "mentions").index(kv[1]))
            ],
        )

    @staticmethod
    def _abstract(paper: Source) -> str:
        head, sep, rest = paper.snippet.partition("\n\n")
        return rest if sep else paper.snippet

    def _verdict(self, supports: int, contradicts: int) -> str:
        sided = supports + contradicts
        if sided < self.MIN_TAKING_A_SIDE:
            return "Not enough evidence"
        if supports / sided >= 0.8:
            return "Supported by these papers"
        if contradicts / sided >= 0.8:
            return "Disputed by these papers"
        if supports / sided >= 0.6:
            return "Mostly supported"
        if contradicts / sided >= 0.6:
            return "Mostly disputed"
        return "Mixed evidence"
