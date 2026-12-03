"""
Streamlit views for the student features: the Study tab (points that are
easy to get wrong, flashcards, quiz), the reading path and the
"Can I cite this?" badge shown in the Sources tab.

Kept out of app.py so that file stays about layout. Everything here reads
finished data (FinalReport, ResearchDocument); nothing calls an LLM.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io

import streamlit as st

from schemas.report import FinalReport
from schemas.research import ResearchDocument
from tools.reading_path import LEVELS, build_reading_path
from tools.report_text import unique_sources
from tools.source_credibility import Credibility, assess_all, badge_counts

STUDENT_CSS = """
<style>
.cite-badge {
    font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; letter-spacing: 0.1em;
    padding: 0.14rem 0.5rem; border-radius: 2px; text-transform: uppercase; font-weight: 500;
    white-space: nowrap;
}
.cite-green  { background-color: var(--hi-bg); color: var(--hi-fg); border: 1px solid var(--hi-bd); }
.cite-yellow { background-color: var(--md-bg); color: var(--md-fg); border: 1px solid var(--md-bd); }
.cite-red    { background-color: var(--lo-bg); color: var(--lo-fg); border: 1px solid var(--lo-bd); }
.cite-reason { font-size: 0.78rem; color: var(--muted); line-height: 1.5; margin-top: 0.3rem; }
.cite-kind { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: var(--dim); margin-left: 0.5rem; }
.flash-card {
    background-color: var(--surface); border: 1px solid var(--border-strong); border-radius: 4px;
    padding: 2.2rem 1.6rem; margin: 0.6rem 0; min-height: 9rem; text-align: center;
    display: flex; flex-direction: column; justify-content: center; align-items: center;
}
.flash-card .fc-side { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; letter-spacing: 0.14em;
    color: var(--dim); text-transform: uppercase; margin-bottom: 0.8rem; }
.flash-card .fc-text { font-size: 1.05rem; color: var(--text-strong); line-height: 1.6; max-width: 640px; }
.flash-card.back { border-color: var(--accent-border); }
.myth-label { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; letter-spacing: 0.12em;
    text-transform: uppercase; font-weight: 500; }
.myth-label.myth { color: var(--lo-fg); }
.myth-label.fact { color: var(--hi-fg); }
.path-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--dim); }
</style>
"""

_BADGE_CSS = {"green": "cite-green", "yellow": "cite-yellow", "red": "cite-red"}


def cite_badge_html(cred: Credibility) -> str:
    return f'<span class="cite-badge {_BADGE_CSS[cred.badge]}">{html.escape(cred.label)}</span>'


def cite_reason_html(cred: Credibility) -> str:
    return (
        f'<div class="cite-reason"><b>{html.escape(cred.kind)}.</b> {html.escape(cred.reason)}</div>'
    )


def _report_key(report: FinalReport) -> str:
    """Short id so each report keeps its own flashcard and quiz state."""
    return hashlib.sha1(report.title.encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Can I cite this? summary for the Sources tab
# ---------------------------------------------------------------------------


def render_cite_summary(document: ResearchDocument) -> None:
    counts = badge_counts(assess_all(document))
    st.markdown(
        '<div class="evidence-header">'
        f'<span class="cite-badge cite-green">{counts["green"]} can cite</span>'
        f'<span class="cite-badge cite-yellow">{counts["yellow"]} cite with care</span>'
        f'<span class="cite-badge cite-red">{counts["red"]} don\'t cite</span>'
        '</div>'
        '<div class="export-sub">A rule of thumb from the kind of source (paper, government page, '
        'news, company, blog). It does not say a page is right or wrong, and your teacher has the '
        'final say on what counts as an acceptable source.</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Study tab
# ---------------------------------------------------------------------------


def render_study_kit(report: FinalReport, document: ResearchDocument) -> None:
    kit = report.study_kit
    if not kit or not (kit.misconceptions or kit.flashcards or kit.quiz):
        st.info("No study material was generated for this report.")
        return

    key = _report_key(report)
    if kit.misconceptions:
        _render_misconceptions(kit.misconceptions, document)
    if kit.flashcards:
        st.markdown('<hr class="if-rule">', unsafe_allow_html=True)
        _render_flashcards(kit.flashcards, key)
    if kit.quiz:
        st.markdown('<hr class="if-rule">', unsafe_allow_html=True)
        _render_quiz(kit.quiz, key)


def _render_misconceptions(items, document: ResearchDocument) -> None:
    sources = unique_sources(document)
    st.markdown('<div class="if-eyebrow">Easy to get wrong</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="export-sub">Beliefs a newcomer might hold, each answered from the sources collected '
        'for this report. The beliefs are the model\'s suggestions; the answers are tied to the numbered sources.</div>',
        unsafe_allow_html=True,
    )
    for item in items:
        links = " ".join(
            f'<a href="{html.escape(str(sources[n - 1].url))}" target="_blank" rel="noopener noreferrer" '
            f'title="{html.escape(sources[n - 1].title)}">[{n}]</a>'
            for n in item.source_numbers
            if 1 <= n <= len(sources)
        )
        st.markdown(
            '<div class="claim-card">'
            '<span class="myth-label myth">A common belief</span>'
            f'<div class="claim-text" style="margin-bottom:0.8rem;">{html.escape(item.myth)}</div>'
            '<span class="myth-label fact">What the sources say</span>'
            f'<div class="claim-text">{html.escape(item.reality)}</div>'
            + (f'<div class="source-meta">Sources: {links}</div>' if links else "")
            + '</div>',
            unsafe_allow_html=True,
        )


# ── Flashcards ──────────────────────────────────────────────────────────────


def _fc_move(state_key: str, step: int, total: int) -> None:
    state = st.session_state[state_key]
    state["i"] = (state["i"] + step) % total
    state["flipped"] = False


def _fc_flip(state_key: str) -> None:
    state = st.session_state[state_key]
    state["flipped"] = not state["flipped"]


def _flashcards_csv(cards) -> bytes:
    """Tab-separated front/back pairs, which Anki and Quizlet can import."""
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t")
    for card in cards:
        writer.writerow([card.front, card.back])
    return out.getvalue().encode("utf-8")


def _render_flashcards(cards, key: str) -> None:
    state_key = f"fc_{key}"
    state = st.session_state.setdefault(state_key, {"i": 0, "flipped": False})
    total = len(cards)
    state["i"] = min(state["i"], total - 1)
    card = cards[state["i"]]
    side = "back" if state["flipped"] else "front"
    text = card.back if state["flipped"] else card.front

    st.markdown('<div class="if-eyebrow">Flashcards</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="flash-card {side}">'
        f'<div class="fc-side">{"Answer" if state["flipped"] else "Question"} &nbsp;·&nbsp; '
        f'{state["i"] + 1} of {total}'
        + (f' &nbsp;·&nbsp; {html.escape(card.section)}' if card.section else "")
        + '</div>'
        f'<div class="fc-text">{html.escape(text)}</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    left, middle, right = st.columns(3)
    left.button("← Previous", key=f"fc_prev_{key}", on_click=_fc_move, args=(state_key, -1, total), use_container_width=True)
    middle.button("Flip card", key=f"fc_flip_{key}", on_click=_fc_flip, args=(state_key,), use_container_width=True)
    right.button("Next →", key=f"fc_next_{key}", on_click=_fc_move, args=(state_key, 1, total), use_container_width=True)
    st.download_button(
        "Download flashcards (for Anki or Quizlet)",
        data=_flashcards_csv(cards),
        file_name="insightforge_flashcards.tsv",
        mime="text/tab-separated-values",
        key=f"fc_dl_{key}",
    )


# ── Quiz ────────────────────────────────────────────────────────────────────


def _quiz_reset(key: str, total: int) -> None:
    st.session_state.pop(f"quiz_result_{key}", None)
    for i in range(total):
        st.session_state.pop(f"qz_{key}_{i}", None)


def _render_quiz(quiz, key: str) -> None:
    result_key = f"quiz_result_{key}"
    st.markdown('<div class="if-eyebrow">Practice quiz</div>', unsafe_allow_html=True)

    with st.form(f"quiz_form_{key}"):
        picks: list[str | None] = []
        for i, q in enumerate(quiz):
            picks.append(
                st.radio(f"{i + 1}. {q.question}", q.options, index=None, key=f"qz_{key}_{i}")
            )
        submitted = st.form_submit_button("Check answers →")

    if submitted:
        chosen = [q.options.index(p) if p in q.options else None for q, p in zip(quiz, picks)]
        st.session_state[result_key] = chosen

    chosen = st.session_state.get(result_key)
    if chosen is None:
        return

    score = sum(1 for q, c in zip(quiz, chosen) if c == q.correct_index)
    unanswered = sum(1 for c in chosen if c is None)
    css = "confidence-high" if score / len(quiz) >= 0.8 else "confidence-medium" if score / len(quiz) >= 0.5 else "confidence-low"
    st.markdown(
        '<div class="evidence-header">'
        f'<span class="confidence-badge {css}">{score} of {len(quiz)} correct</span>'
        + (f'<span class="verdict-tally">{unanswered} not answered</span>' if unanswered else "")
        + '</div>',
        unsafe_allow_html=True,
    )
    for i, (q, c) in enumerate(zip(quiz, chosen), start=1):
        right = c == q.correct_index
        label, css = ("Correct", "vl-supported") if right else ("Not answered" if c is None else "Not quite", "vl-unsupported")
        st.markdown(
            '<div class="claim-card">'
            f'<div class="claim-verdict-row"><span class="verdict-label {css}">{label}</span></div>'
            f'<div class="claim-text">{i}. {html.escape(q.question)}</div>'
            f'<div class="claim-text"><b>Answer:</b> {html.escape(q.options[q.correct_index])}</div>'
            f'<div class="claim-explanation">{html.escape(q.explanation)}'
            + (f' &nbsp;(Section: {html.escape(q.section)})' if q.section else "")
            + '</div></div>',
            unsafe_allow_html=True,
        )
    st.button("Try again", key=f"quiz_again_{key}", on_click=_quiz_reset, args=(key, len(quiz)))


# ---------------------------------------------------------------------------
# Reading path (shown inside the Sources tab)
# ---------------------------------------------------------------------------


def render_reading_path(report: FinalReport, document: ResearchDocument) -> None:
    steps = build_reading_path(document, report.paper_extracts)
    if not steps:
        st.info("There were not enough citable sources to suggest a reading order.")
        return

    st.markdown(
        '<div class="export-sub">The sources for this report, in the order a newcomer should read them: '
        'introductions first, then reviews, then original studies. The order comes from rules based on '
        'the title and the kind of source, so treat it as a guide. Pages marked "Don\'t cite" are left out.</div>',
        unsafe_allow_html=True,
    )
    current = 0
    for step in steps:
        if step.level != current:
            current = step.level
            name, blurb = LEVELS[current]
            st.markdown(
                f'<div class="if-eyebrow" style="margin-top:1.6rem;">{current}. {html.escape(name)}</div>'
                f'<div class="export-sub">{html.escape(blurb)}</div>',
                unsafe_allow_html=True,
            )
        badge = _BADGE_CSS[step.badge]
        label = {"green": "Can cite", "yellow": "Cite with care"}[step.badge]
        st.markdown(
            '<div class="source-item">'
            f'<span class="source-num">{step.number:02d}</span>'
            '<div class="source-body">'
            f'<a class="source-title" href="{html.escape(step.url)}" target="_blank" rel="noopener noreferrer">{html.escape(step.title)}</a>'
            + (f'<div class="source-meta">{html.escape(step.meta)}</div>' if step.meta else "")
            + f'<div class="cite-reason">{html.escape(step.why)}</div>'
            '</div>'
            f'<span class="cite-badge {badge}">{label}</span>'
            '</div>',
            unsafe_allow_html=True,
        )
