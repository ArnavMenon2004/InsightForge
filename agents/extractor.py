from __future__ import annotations

import time

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from config.llm import GEMINI_MODEL
from prompts.papers import PAPER_EXTRACTION_PROMPT
from schemas.report import PaperExtract, PaperExtractionTable
from schemas.research import ResearchDocument
from schemas.result import AgentResult
from schemas.source import Source, SourceType
from tools.report_text import best_excerpt, unique_sources

_HIGH = {"systematic review", "meta-analysis", "randomized trial"}
_MODERATE = {"observational study", "experimental study", "survey"}


class _Row(BaseModel):
    number: int
    study_design: str
    sample_size: str = "Not stated"
    key_finding: str
    limitation: str = "Not stated"


class _Rows(BaseModel):
    papers: list[_Row] = Field(default_factory=list)


class ExtractorAgent(BaseAgent):
    """
    Builds the paper table: study design, sample size, key finding and
    limitation for every paper the run collected.

    One LLM call for all papers. The model reads a relevance-picked excerpt
    of each abstract and returns only those four fields, keyed by number;
    title, authors, year, venue and links come from the scholarly API
    record, so they cannot be altered. No call is made for fewer than two papers.
    """

    MAX_PAPERS = 21
    EXCERPT_CHARS = 420
    # Words that mark the sentences worth showing the model.
    _FOCUS = "method design sample participants studies trial results found findings showed limitation however"

    def __init__(self) -> None:
        super().__init__("Extractor Agent")

    def run(self, document: ResearchDocument) -> AgentResult:
        return self.execute(document=document)

    def execute(self, **kwargs) -> AgentResult:  # type: ignore[override]
        document: ResearchDocument = kwargs["document"]
        start = time.perf_counter()

        papers = [
            s for s in unique_sources(document) if s.source_type == SourceType.ACADEMIC
        ][: self.MAX_PAPERS]

        table = PaperExtractionTable(papers=[])
        if len(papers) >= 2:
            focus = f"{self._FOCUS} {document.topic}"
            papers_text = "\n".join(
                f"[{i}] {p.title[:120]}: {best_excerpt(self._abstract(p), focus, self.EXCERPT_CHARS)}"
                for i, p in enumerate(papers, start=1)
            )
            rows: _Rows = self._run_gemini_chain(
                schema=_Rows,
                prompt=PAPER_EXTRACTION_PROMPT,
                inputs={"topic": document.topic, "papers_text": papers_text},
            )
            table = PaperExtractionTable(papers=self._join(rows, papers))

        return AgentResult(
            success=True,
            data=table,
            model=GEMINI_MODEL,
            execution_time=time.perf_counter() - start,
        )

    @staticmethod
    def _abstract(paper: Source) -> str:
        """Paper snippets open with an 'authors (year) venue' line; skip it."""
        head, sep, rest = paper.snippet.partition("\n\n")
        return rest if sep else paper.snippet

    @staticmethod
    def evidence_level(study_design: str) -> str:
        """Rule-of-thumb level from the study type alone (not a quality appraisal)."""
        design = study_design.strip().lower()
        return "High" if design in _HIGH else "Moderate" if design in _MODERATE else "Low"

    def _join(self, rows: _Rows, papers: list[Source]) -> list[PaperExtract]:
        """Attach the model's four fields to the API record with the same number."""
        out: list[PaperExtract] = []
        seen: set[int] = set()
        for row in rows.papers:
            if not 1 <= row.number <= len(papers) or row.number in seen:
                continue
            seen.add(row.number)
            paper = papers[row.number - 1]
            out.append(
                PaperExtract(
                    title=paper.title,
                    authors=paper.authors or [],
                    year=paper.year,
                    venue=paper.venue,
                    url=str(paper.url),
                    pdf_url=paper.pdf_url,
                    study_design=row.study_design.strip() or "Other",
                    sample_size=row.sample_size.strip() or "Not stated",
                    key_finding=row.key_finding.strip(),
                    limitation=row.limitation.strip() or "Not stated",
                    evidence_level=self.evidence_level(row.study_design),
                )
            )
        return out
