"""
Schemas for the study kit: misconceptions, flashcards and quiz.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Study kit
# ---------------------------------------------------------------------------


class Misconception(BaseModel):
    """A common wrong belief about the topic, with what the sources say instead."""

    myth: str
    reality: str
    # One-based numbers into the Sources tab list (see tools.report_text.unique_sources).
    source_numbers: list[int] = Field(default_factory=list)


class Flashcard(BaseModel):
    front: str
    back: str
    section: str = ""


class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    correct_index: int
    explanation: str
    section: str = ""


class StudyKit(BaseModel):
    """Everything the study step produces. Any list may be empty if its call failed."""

    misconceptions: list[Misconception] = Field(default_factory=list)
    flashcards: list[Flashcard] = Field(default_factory=list)
    quiz: list[QuizQuestion] = Field(default_factory=list)
