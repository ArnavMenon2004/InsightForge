"""
Text helpers shared by the features that read a finished report:
splitting it into sections, listing its sources, and ranking passages
against a question. Plain code, no LLM calls: picking the relevant
passages here is what keeps the prompts of those features small.
"""
from __future__ import annotations

import math
import re

from schemas.research import ResearchDocument
from schemas.source import Source

_STOP = {
    "the", "and", "for", "with", "from", "into", "that", "this", "these", "those", "their",
    "what", "which", "when", "where", "who", "why", "how", "are", "was", "were", "has", "have",
    "had", "its", "can", "could", "does", "did", "about", "than", "then", "them", "they", "you",
    "your", "our", "not", "but", "any", "all", "such", "also", "more", "most", "some", "been",
    "being", "will", "would", "should", "there", "here", "over", "under", "between", "tell",
    "explain", "describe", "give", "say", "says", "said", "report", "according",
}


def terms(text: str) -> list[str]:
    """Lower-cased content words, lightly stemmed so plurals match."""
    out = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) < 3 or word in _STOP:
            continue
        out.append(word[:-1] if len(word) > 4 and word.endswith("s") else word)
    return out


def unique_sources(document: ResearchDocument) -> list[Source]:
    """Sources in first-seen order: the numbering the Sources tab shows."""
    seen: set[str] = set()
    out: list[Source] = []
    for section in document.sections:
        for source in section.sources:
            key = str(source.url)
            if key not in seen:
                seen.add(key)
                out.append(source)
    return out


def split_sections(markdown: str) -> list[tuple[str, list[str]]]:
    """Report markdown → [(section title, [paragraphs])]."""
    sections: list[tuple[str, list[str]]] = []
    for idx, raw in enumerate(re.split(r"\n---\n", markdown), start=1):
        raw = raw.strip()
        if not raw:
            continue
        m = re.match(r"^##\s+(.+)", raw)
        title = m.group(1).strip() if m else f"Section {idx}"
        body = raw[m.end():].strip() if m else raw
        sections.append((title, [p.strip() for p in body.split("\n\n") if p.strip()]))
    return sections


def rank(query: str, passages: list[str]) -> list[tuple[int, float]]:
    """
    Rank passages against a query (BM25). Returns (index, score) for every
    passage that shares at least one content word with the query, best first.
    """
    q_terms = set(terms(query))
    docs = [terms(p) for p in passages]
    if not q_terms or not docs:
        return []
    avg_len = sum(len(d) for d in docs) / len(docs) or 1.0
    n = len(docs)
    df = {t: sum(1 for d in docs if t in d) for t in q_terms}

    scored: list[tuple[int, float]] = []
    for i, doc in enumerate(docs):
        score = 0.0
        for t in q_terms:
            tf = doc.count(t)
            if not tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(doc) / avg_len))
        if score > 0:
            scored.append((i, score))
    return sorted(scored, key=lambda pair: -pair[1])


def best_passages(text: str, query: str, limit: int) -> str:
    """
    The paragraphs of *text* most relevant to *query*, in their original order,
    within *limit* characters. "[...]" marks every gap, so sentences from
    different parts of a page never read as if they followed each other.
    """
    paragraphs = [" ".join(p.split()) for p in text.split("\n\n") if p.strip()]
    if len("\n\n".join(paragraphs)) <= limit:
        return "\n\n".join(paragraphs)

    order = [i for i, _ in rank(query, paragraphs)] or list(range(len(paragraphs)))
    chosen: dict[int, str] = {}
    used = 0
    for i in order:
        room = limit - used - 9  # 9 = the longest separator, "\n\n[...]\n\n"
        piece = paragraphs[i]
        if len(piece) > room:
            # Shorten at the end of a sentence, and only if enough is left to be useful.
            end = max(piece.rfind(mark, 0, room) for mark in (". ", "! ", "? "))
            if end < 200:
                continue
            piece = piece[:end + 1]
        chosen[i] = piece
        used += len(piece) + 9
    if not chosen:
        return paragraphs[0][:limit]

    out, previous = "", None
    for i in sorted(chosen):
        if previous is not None:
            out += "\n\n" if i == previous + 1 and chosen[previous] == paragraphs[previous] else "\n\n[...]\n\n"
        out += chosen[i]
        previous = i
    return out


def best_excerpt(text: str, query: str, limit: int) -> str:
    """
    The sentences of *text* most relevant to *query*, in their original
    order, within *limit* characters. Falls back to the start of the text.
    """
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    order = [i for i, _ in rank(query, sentences)] or list(range(len(sentences)))

    chosen: list[int] = []
    used = 0
    for i in order:
        size = len(sentences[i]) + 1
        if used + size > limit:
            continue
        chosen.append(i)
        used += size
    if not chosen:
        return text[:limit]
    return " ".join(sentences[i] for i in sorted(chosen))
