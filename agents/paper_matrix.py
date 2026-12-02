from __future__ import annotations

import re

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from prompts.papers import PAPER_MATRIX_PROMPT
from tools.report_text import best_excerpt


class MatrixRow(BaseModel):
    """One paper in the comparison."""

    file_name: str = ""
    title: str = ""  # from the PDF itself, set in code
    authors_year: str = "Not stated"
    objective: str = ""
    method: str = ""
    data: str = "Not stated"
    key_finding: str = ""
    limitation: str = "Not stated"


class PaperMatrix(BaseModel):
    rows: list[MatrixRow] = Field(default_factory=list)
    agreements: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class _Row(BaseModel):
    number: int
    authors: str = "Not stated"
    objective: str
    method: str
    data: str = "Not stated"
    key_finding: str
    limitation: str = "Not stated"


class _Matrix(BaseModel):
    papers: list[_Row] = Field(default_factory=list)
    agreements: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class PaperMatrixAgent(BaseAgent):
    """
    Compares 2-5 uploaded papers side by side in one LLM call.

    A whole paper is far too long to send five times over, so the text sent
    for each paper is picked in code: its first page (title, authors,
    abstract) plus the sentences elsewhere that best match method, data,
    results and limitations. That keeps the prompt near 4k tokens for five
    papers instead of 50k.
    """

    MAX_PAPERS = 5
    HEAD_CHARS = 1500   # title, authors and (most of) the abstract
    BODY_CHARS = 1500   # best-matching sentences from the rest of the paper
    _FOCUS = (
        "method methodology design approach participants sample dataset data collected experiment "
        "results findings showed significant accuracy outperform conclusion limitation limitations future work"
    )

    def __init__(self) -> None:
        super().__init__("Paper Matrix Agent")

    def select_text(self, text: str, title: str) -> str:
        """The part of one paper that is sent to the model."""
        text = " ".join(text.split())
        head, rest = text[: self.HEAD_CHARS], text[self.HEAD_CHARS:]
        if not rest:
            return head
        return f"{head} [...] {best_excerpt(rest, f'{self._FOCUS} {title}', self.BODY_CHARS)}"

    @staticmethod
    def _authors_year(authors: str, year: int | None) -> str:
        """Authors from the model and the year from the PDF; a year the model adds is dropped."""
        authors = re.sub(r"[\s,(]*\b(?:19|20)\d\d\b\)?", "", authors).strip(" ,") or "Authors not stated"
        if authors.lower() == "not stated":
            authors = "Authors not stated"
        return f"{authors}, {year}" if year else f"{authors}, year not stated"

    def compare(self, papers: list[dict]) -> PaperMatrix:
        """
        Args:
            papers: [{"file_name", "title", "text", "year"}], already cleaned
                    (see tools.pdf_extractor). The year is read from the PDF
                    by code, because the model tends to guess one.
        """
        papers = papers[: self.MAX_PAPERS]
        papers_text = "\n\n".join(
            f"=== PAPER {i}: {p['title'] or p['file_name']} ===\n{self.select_text(p['text'], p['title'])}"
            for i, p in enumerate(papers, start=1)
        )
        result: _Matrix = self._run_gemini_chain(
            schema=_Matrix,
            prompt=PAPER_MATRIX_PROMPT,
            inputs={"papers_text": papers_text},
        )

        by_number = {row.number: row for row in result.papers if 1 <= row.number <= len(papers)}
        rows: list[MatrixRow] = []
        for i, paper in enumerate(papers, start=1):
            row = by_number.get(i)
            rows.append(
                MatrixRow(
                    file_name=paper["file_name"],
                    title=paper["title"] or paper["file_name"],
                    authors_year=self._authors_year(row.authors if row else "", paper.get("year")),
                    **(row.model_dump(exclude={"number", "authors"}) if row else {}),
                )
            )
        clean = lambda items, n: [x.strip() for x in items[:n] if x.strip()]
        return PaperMatrix(
            rows=rows,
            agreements=clean(result.agreements, 4),
            differences=clean(result.differences, 4),
            gaps=clean(result.gaps, 3),
        )
