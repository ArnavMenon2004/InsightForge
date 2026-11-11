from __future__ import annotations

import re

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from prompts.qa import QA_PROMPT
from schemas.report import FinalReport
from schemas.research import ResearchDocument
from tools.report_text import best_excerpt, rank, split_sections, unique_sources


class QAAnswer(BaseModel):
    answer: str
    covered: bool = Field(
        default=True,
        description="False when the context does not contain the answer.",
    )


class QAAgent(BaseAgent):
    """
    Answers a follow-up question from one finished report and its sources.

    Retrieval is done in code: the report's paragraphs and the sources'
    stored text are ranked against the question and only the best few are
    sent. One LLM call per question, with a prompt of roughly 1.5k tokens
    whatever the size of the report.
    """

    TOP_PARAGRAPHS = 3
    TOP_SOURCES = 4
    PARAGRAPH_CHARS = 900
    SOURCE_CHARS = 450
    HISTORY_TURNS = 2

    def __init__(self) -> None:
        super().__init__("Q&A Agent")

    def answer(
        self,
        question: str,
        report: FinalReport,
        document: ResearchDocument,
        history: list[dict] | None = None,
    ) -> dict:
        """Return {"answer", "covered", "sources": [numbers cited]}."""
        history = (history or [])[-self.HISTORY_TURNS:]
        context, offered = self.build_context(question, report, document, history)

        result: QAAnswer = self._run_gemini_chain(
            schema=QAAnswer,
            prompt=QA_PROMPT,
            inputs={
                "title": report.title,
                "audience": document.audience,
                "context": context,
                "history": "\n".join(
                    f"Q: {t['question']}\nA: {t['answer'][:300]}" for t in history
                ) or "(none)",
                "question": question,
            },
        )

        # The model sometimes tags report text as "[Report Excerpts]"; only
        # numbered source citations are meaningful to the reader.
        result.answer = re.sub(r"\s*\[(?!\d)[^\]]*\]", "", result.answer)
        # Accept "[12]" and "[3, 12]" alike.
        groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", result.answer)
        cited = sorted({int(n) for g in groups for n in re.split(r"\s*,\s*", g)} & offered)
        return {"answer": result.answer.strip(), "covered": result.covered, "sources": cited}

    def build_context(
        self,
        question: str,
        report: FinalReport,
        document: ResearchDocument,
        history: list[dict],
    ) -> tuple[str, set[int]]:
        """Pick the passages to send. Returns (context text, source numbers offered)."""
        # A follow-up ("and what about children?") leans on the previous question.
        query = " ".join([question] + [t["question"] for t in history[-1:]])

        paragraphs = [
            (title, p) for title, paras in split_sections(report.markdown) for p in paras
        ]
        ranked = rank(query, [f"{title}. {p}" for title, p in paragraphs])
        if ranked:
            picked = [paragraphs[i] for i, _ in ranked[: self.TOP_PARAGRAPHS]]
        else:
            # Nothing matches word for word: give an overview instead of nothing,
            # so a rephrased question can still be answered.
            picked = [(title, paras[0]) for title, paras in split_sections(report.markdown) if paras]

        sources = unique_sources(document)
        source_rank = rank(query, [f"{s.title}. {s.snippet}" for s in sources])[: self.TOP_SOURCES]

        lines = [f"REPORT SUMMARY\n{report.executive_summary[:600]}", "", "REPORT EXCERPTS"]
        lines += [f"({title}) {p[: self.PARAGRAPH_CHARS]}" for title, p in picked]
        offered: set[int] = set()
        if source_rank:
            lines += ["", "SOURCE EXCERPTS"]
            for i, _ in source_rank:
                offered.add(i + 1)
                lines.append(
                    f"[{i + 1}] {sources[i].title[:110]}: "
                    f"{best_excerpt(sources[i].snippet, query, self.SOURCE_CHARS)}"
                )
        return "\n".join(lines), offered
