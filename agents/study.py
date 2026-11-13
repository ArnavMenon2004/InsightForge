from __future__ import annotations

import hashlib
import random
import time

from pydantic import BaseModel, Field

from agents.base_agent import BaseAgent
from config.llm import GEMINI_MODEL
from prompts.study import MISCONCEPTIONS_PROMPT, STUDY_KIT_PROMPT
from schemas.report import FinalReport
from schemas.research import ResearchDocument
from schemas.result import AgentResult
from schemas.study import Flashcard, Misconception, QuizQuestion, StudyKit
from tools.report_text import split_sections, unique_sources


class _MisconceptionDraft(BaseModel):
    myth: str
    reality: str
    source_numbers: list[int] = Field(default_factory=list)


class _MisconceptionBatch(BaseModel):
    items: list[_MisconceptionDraft] = Field(default_factory=list)


class _QuizDraft(BaseModel):
    question: str
    options: list[str]
    correct_index: int
    explanation: str
    section: str = ""


class _KitDraft(BaseModel):
    flashcards: list[Flashcard] = Field(default_factory=list)
    quiz: list[_QuizDraft] = Field(default_factory=list)


class StudyAgent(BaseAgent):
    """
    Builds the study kit for a finished report: common misconceptions,
    flashcards and a multiple-choice quiz.

    Built on request (the Study tab's button), not during a research run.
    Two LLM calls. Each is independent, so if one fails the other still
    lands in the kit. The model's output is checked in code: a misconception
    must cite at least one real source number, a quiz question must have
    four distinct options and a valid answer, and answer positions are
    shuffled here so the correct option is not always in the same place.
    """

    MAX_MISCONCEPTIONS = 5
    MAX_FLASHCARDS = 12
    MAX_QUIZ = 6
    MAX_SOURCES_SHOWN = 30
    NOTE_CHARS = 600       # per section, in the misconceptions prompt
    # Per section, in the study-kit prompt. Sections are about 2,000 characters,
    # so this sends each one whole and the quiz can test all of it.
    REPORT_SECTION_CHARS = 2400

    def __init__(self) -> None:
        super().__init__("Study Agent")

    def run(self, report: FinalReport, document: ResearchDocument) -> AgentResult:
        return self.execute(report=report, document=document)

    def execute(self, **kwargs) -> AgentResult:  # type: ignore[override]
        report: FinalReport = kwargs["report"]
        document: ResearchDocument = kwargs["document"]
        start = time.perf_counter()

        misconceptions: list[Misconception] = []
        try:
            misconceptions = self._misconceptions(report, document)
        except Exception:
            self.logger.exception(f"{self.name}: misconceptions failed; continuing.")

        flashcards: list[Flashcard] = []
        quiz: list[QuizQuestion] = []
        try:
            flashcards, quiz = self._flashcards_and_quiz(report, document)
        except Exception:
            self.logger.exception(f"{self.name}: flashcards and quiz failed; continuing.")

        kit = StudyKit(misconceptions=misconceptions, flashcards=flashcards, quiz=quiz)
        return AgentResult(
            success=True,
            data=report.model_copy(update={"study_kit": kit}),
            model=GEMINI_MODEL,
            execution_time=time.perf_counter() - start,
        )

    # ------------------------------------------------------------------

    def _misconceptions(self, report: FinalReport, document: ResearchDocument) -> list[Misconception]:
        sources = unique_sources(document)
        sources_text = "\n".join(
            f"[{n}] {s.title[:110]}: {' '.join(s.snippet.split())[:160]}"
            for n, s in enumerate(sources[: self.MAX_SOURCES_SHOWN], start=1)
        )
        batch: _MisconceptionBatch = self._run_gemini_chain(
            schema=_MisconceptionBatch,
            prompt=MISCONCEPTIONS_PROMPT,
            inputs={
                "topic": document.topic,
                "evidence_text": self._evidence_text(report, document),
                "sources_text": sources_text,
            },
        )
        return self._check_misconceptions(batch, shown=min(len(sources), self.MAX_SOURCES_SHOWN))

    def _evidence_text(self, report: FinalReport, document: ResearchDocument) -> str:
        parts = [f"## {s.title}\n{s.summary[: self.NOTE_CHARS]}" for s in document.sections]
        if report.consensus and report.consensus.summary:
            parts.append(f"How the sources lean on the central claim: {report.consensus.summary}")
            parts += [f"Caveat: {c}" for c in report.consensus.caveats]
        if report.contradiction_report:
            parts += [
                f"Sources or sections disagree: {c.claim_a} / {c.claim_b}"
                for c in report.contradiction_report.contradictions
            ]
        return "\n\n".join(parts)

    def _check_misconceptions(self, batch: _MisconceptionBatch, shown: int) -> list[Misconception]:
        """Keep an item only if it has both texts and cites at least one source that exists."""
        out: list[Misconception] = []
        seen: set[str] = set()
        for item in batch.items:
            myth, reality = item.myth.strip(), item.reality.strip()
            numbers = sorted({n for n in item.source_numbers if 1 <= n <= shown})
            if not myth or not reality or not numbers or myth.lower() in seen:
                continue
            seen.add(myth.lower())
            out.append(Misconception(myth=myth, reality=reality, source_numbers=numbers))
        return out[: self.MAX_MISCONCEPTIONS]

    # ------------------------------------------------------------------

    def _flashcards_and_quiz(
        self, report: FinalReport, document: ResearchDocument
    ) -> tuple[list[Flashcard], list[QuizQuestion]]:
        report_text = "\n\n".join(
            f"## {title}\n{' '.join(paragraphs)[: self.REPORT_SECTION_CHARS]}"
            for title, paragraphs in split_sections(report.markdown)
        )
        draft: _KitDraft = self._run_gemini_chain(
            schema=_KitDraft,
            prompt=STUDY_KIT_PROMPT,
            inputs={"topic": document.topic, "report_text": report_text},
        )
        titles = {title for title, _ in split_sections(report.markdown)}
        return self._check_flashcards(draft, titles), self._check_quiz(draft, titles)

    def _check_flashcards(self, draft: _KitDraft, titles: set[str]) -> list[Flashcard]:
        out: list[Flashcard] = []
        seen: set[str] = set()
        for card in draft.flashcards:
            front, back = card.front.strip(), card.back.strip()
            if not front or not back or front.lower() in seen:
                continue
            seen.add(front.lower())
            out.append(Flashcard(front=front, back=back, section=card.section if card.section in titles else ""))
        return out[: self.MAX_FLASHCARDS]

    def _check_quiz(self, draft: _KitDraft, titles: set[str]) -> list[QuizQuestion]:
        out: list[QuizQuestion] = []
        seen: set[str] = set()
        for q in draft.quiz:
            question = q.question.strip()
            options = [o.strip() for o in q.options]
            distinct = {o.lower() for o in options}
            if (
                not question
                or question.lower() in seen
                or len(options) != 4
                or "" in options
                or len(distinct) != 4
                or not 0 <= q.correct_index < 4
                or not q.explanation.strip()
            ):
                continue
            seen.add(question.lower())
            options, correct = self._shuffled(question, options, q.correct_index)
            out.append(
                QuizQuestion(
                    question=question,
                    options=options,
                    correct_index=correct,
                    explanation=q.explanation.strip(),
                    section=q.section if q.section in titles else "",
                )
            )
        return out[: self.MAX_QUIZ]

    @staticmethod
    def _shuffled(question: str, options: list[str], correct_index: int) -> tuple[list[str], int]:
        """Shuffle options (the same way every time for a given question) and track the answer."""
        seed = int(hashlib.sha1(question.encode("utf-8")).hexdigest()[:8], 16)
        order = list(range(len(options)))
        random.Random(seed).shuffle(order)
        return [options[i] for i in order], order.index(correct_index)
