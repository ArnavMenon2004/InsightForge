from __future__ import annotations

import re
import time

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from config.llm import GEMINI_MODEL
from prompts.consensus import CONSENSUS_PROMPT
from schemas.report import ConsensusReport, ConsensusSource, FinalReport
from schemas.research import ResearchDocument
from schemas.result import AgentResult
from schemas.source import Source, SourceType
from tools.report_text import best_excerpt, unique_sources


class _Judgement(BaseModel):
    """What the model returns: only the claim and which sources fall where."""

    claim: str
    supporting: list[int] = Field(default_factory=list)
    contradicting: list[int] = Field(default_factory=list)
    mixed: list[int] = Field(default_factory=list)
    summary: str
    evidence_is_limited: bool = False
    caveats: list[str] = Field(default_factory=list)


# Words that say the evidence is not settled. "Strong" is not used when the
# model's own summary or caveats contain one of them.
_UNSETTLED = re.compile(
    r"\b(inconclusive|uncertain(?:ty)?|unclear|unresolved|preliminary|insufficient|early[- ]stage|in its infancy"
    r"|not (?:yet )?(?:been )?(?:established|proven|known|demonstrated|understood)"
    r"|(?:further|more) (?:research|studies|evidence|data|study)"
    r"|(?:evidence|data|research|understanding|studies)\b[^.]{0,60}\b(?:limited|lacking|scarce|sparse)"
    r"|(?:limited|lack of|little|no definitive|no conclusive) (?:\w+ ){0,2}(?:evidence|data|studies|research)"
    r"|in vitro|animal (?:models?|studies|experiments)|laboratory (?:models?|studies|tests?|experiments))\b",
    re.I,
)


class ConsensusAgent(BaseAgent):
    """
    Measures how the collected sources lean on the report's central claim.

    One LLM call. The model reads a short, relevance-picked excerpt of each
    source and sorts the sources into supporting / contradicting / mixed.
    The counts and the verdict label are then computed in code, and "Strong"
    is held back when the evidence is described as unsettled.
    """

    MAX_SOURCES = 24      # papers first, then the best-scored web pages
    EXCERPT_CHARS = 260   # per source; chosen by relevance, not the page's first lines
    MIN_RELEVANT = 4      # below this the verdict is "Not enough evidence"
    MIN_FOR_STRONG = 8    # "Strong" needs this many sources addressing the claim

    def __init__(self) -> None:
        super().__init__("Consensus Agent")

    def run(self, report: FinalReport, document: ResearchDocument, keywords: list[str]) -> AgentResult:
        return self.execute(report=report, document=document, keywords=keywords)

    def execute(self, **kwargs) -> AgentResult:  # type: ignore[override]
        report: FinalReport = kwargs["report"]
        document: ResearchDocument = kwargs["document"]
        focus = " ".join([document.topic, *kwargs.get("keywords", [])])

        start = time.perf_counter()
        sources = self._pick_sources(document)

        if len(sources) < self.MIN_RELEVANT:
            consensus = ConsensusReport(
                claim=document.topic, verdict="Not enough evidence", considered=len(sources),
                summary="Too few sources were collected to judge how the evidence leans.",
            )
        else:
            sources_text = "\n".join(
                f"[{i}] {s.title[:110]}: {best_excerpt(self._body(s), focus, self.EXCERPT_CHARS)}"
                for i, s in enumerate(sources, start=1)
            )
            judgement: _Judgement = self._run_gemini_chain(
                schema=_Judgement,
                prompt=CONSENSUS_PROMPT,
                inputs={
                    "topic": document.topic,
                    "summary": report.executive_summary[:600],
                    "sources_text": sources_text,
                },
            )
            consensus = self._build(judgement, sources)

        return AgentResult(
            success=True,
            data=report.model_copy(update={"consensus": consensus}),
            model=GEMINI_MODEL,
            execution_time=time.perf_counter() - start,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _pick_sources(self, document: ResearchDocument) -> list[Source]:
        sources = unique_sources(document)
        papers = sorted(
            (s for s in sources if s.source_type == SourceType.ACADEMIC),
            key=lambda s: -(s.cited_by or 0),
        )
        web = sorted(
            (s for s in sources if s.source_type != SourceType.ACADEMIC),
            key=lambda s: -(s.score or 0),
        )
        return (papers + web)[: self.MAX_SOURCES]

    @staticmethod
    def _body(source: Source) -> str:
        """Paper snippets open with an 'authors (year) venue' line; skip it."""
        head, sep, rest = source.snippet.partition("\n\n")
        return rest if sep and source.source_type == SourceType.ACADEMIC else source.snippet

    def _build(self, judgement: _Judgement, sources: list[Source]) -> ConsensusReport:
        placed: dict[int, str] = {}
        for stance, numbers in (
            ("contradicts", judgement.contradicting),
            ("mixed", judgement.mixed),
            ("supports", judgement.supporting),
        ):
            for n in numbers:
                if 1 <= n <= len(sources) and n not in placed:
                    placed[n] = stance

        counts = {s: sum(1 for v in placed.values() if v == s) for s in ("supports", "contradicts", "mixed")}
        return ConsensusReport(
            claim=judgement.claim.strip(),
            verdict=self._verdict(
                counts["supports"], counts["contradicts"], counts["mixed"],
                unsettled=judgement.evidence_is_limited
                or bool(_UNSETTLED.search(" ".join([judgement.summary, *judgement.caveats]))),
            ),
            supporting=counts["supports"],
            contradicting=counts["contradicts"],
            mixed=counts["mixed"],
            considered=len(sources),
            summary=judgement.summary.strip(),
            caveats=[c.strip() for c in judgement.caveats[:3] if c.strip()],
            sources=[
                ConsensusSource(title=sources[n - 1].title, url=str(sources[n - 1].url), stance=stance)
                for n, stance in sorted(placed.items())
            ],
        )

    def _verdict(self, supports: int, contradicts: int, mixed: int, unsettled: bool = False) -> str:
        relevant = supports + contradicts + mixed
        if relevant < self.MIN_RELEVANT:
            return "Not enough evidence"
        strong = relevant >= self.MIN_FOR_STRONG and not unsettled
        if supports / relevant >= 0.75 and strong:
            return "Strong support"
        if supports / relevant >= 0.55:
            return "Moderate support"
        if contradicts / relevant >= 0.75 and strong:
            return "Strong opposition"
        if contradicts / relevant >= 0.55:
            return "Moderate opposition"
        return "Mixed evidence"
