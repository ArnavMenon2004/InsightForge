from __future__ import annotations

import re
from collections import Counter
from datetime import date

from pypdf import PdfReader

_REF_HEADING = re.compile(r"^\s*(?:\d+[.)]?\s*)?(references|bibliography|works cited)\s*$", re.I)
_PAGE_NUM = re.compile(r"^\s*(?:page\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?\s*$", re.I)
_ABSTRACT = re.compile(r"^\s*abstract\b", re.I)
_BAD_TITLE = re.compile(r"untitled|anonymous|unspecified|microsoft word|\.(docx?|pdf|tex)$", re.I)


def extract_paper(reader: PdfReader) -> tuple[str, str]:
    """
    Return (clean_text, title) for a research-paper PDF.

    Drops running headers/footers and page numbers, and cuts the reference
    list so the text budget goes to the paper's own content.
    """
    pages = [(page.extract_text() or "").splitlines() for page in reader.pages]

    # A line that appears on >=40% of pages (min 3) is a running header/footer.
    seen: Counter[str] = Counter()
    for lines in pages:
        seen.update({ln.strip() for ln in lines if len(ln.strip()) >= 6})
    threshold = max(3, int(len(pages) * 0.4))
    repeated = {ln for ln, count in seen.items() if count >= threshold and len(ln) < 120}

    lines = [
        ln.rstrip()
        for page in pages
        for ln in page
        if ln.strip() not in repeated and not _PAGE_NUM.match(ln)
    ]

    # Cut the reference list (last "References" heading in the back 60%).
    cut = next(
        (i for i in range(len(lines) - 1, int(len(lines) * 0.4), -1) if _REF_HEADING.match(lines[i])),
        None,
    )
    if cut is not None:
        lines = lines[:cut]

    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return text, _guess_title(reader, lines)


# Places on a paper's first pages that state its own year, most reliable first.
# Plain years in the text are ignored: most belong to the works it cites.
_OWN_YEAR = (
    # "ACM Reference Format: Names. 2026. Title ..."
    re.compile(r"ACM Reference Format:.{0,400}?\b((?:19|20)\d\d)\.", re.I | re.S),
    # "Published: 12 March 2024", "Published online 3 May 2023"
    re.compile(r"\bPublished(?: online)?:?\s+(?:on\s+)?(?:\d{1,2}\s+)?[A-Z][a-z]+\.?\s+(?:\d{1,2},?\s+)?((?:19|20)\d\d)\b"),
    # "(c) 2024 The Author(s)", "Copyright 2024"
    re.compile(r"(?:\u00a9|\(c\)|\bCopyright)\s*(?:\u00a9\s*)?((?:19|20)\d\d)\b", re.I),
)
# arXiv's stamp down the side of page 1: "arXiv:2504.10496v2 [cs.IR] 7 Aug 2025".
# The number starts with the year and month the paper was first posted. The
# "[cs.IR]" part sets the stamp apart from arXiv numbers in a reference list.
_ARXIV_STAMP = re.compile(r"arXiv:\s*(\d\d)(0[1-9]|1[0-2])\.\d{4,5}(?:v\d+)?\s*\[[\w.-]+\]")


def find_year(reader: PdfReader) -> int | None:
    """The year a paper gives for itself, or None. Never a guess."""
    first = [(page.extract_text() or "") for page in reader.pages[:2]]
    for pattern in _OWN_YEAR:
        for text in first:
            if m := pattern.search(text):
                year = int(m.group(1))
                if 1950 <= year <= date.today().year + 1:
                    return year
    if first and (m := _ARXIV_STAMP.search(first[0])):
        return 2000 + int(m.group(1))
    return None


def fit_to_limit(text: str, limit: int) -> str:
    """Keep the start and the end (conclusion) when the paper exceeds the budget."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.65)
    return text[:head] + "\n[... middle of paper omitted ...]\n" + text[-(limit - head):]


def _guess_title(reader: PdfReader, lines: list[str]) -> str:
    meta = str(reader.metadata.title).strip() if reader.metadata and reader.metadata.title else ""
    if len(meta) >= 8 and not _BAD_TITLE.search(meta):
        return meta

    top: list[str] = []
    for ln in lines[:12]:
        if _ABSTRACT.match(ln):
            break
        if ln.strip():
            top.append(ln.strip())
    candidate = " ".join(top[:3])
    return candidate if 0 < len(candidate) <= 200 else (top[0] if top else "")
