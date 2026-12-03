"""
Reference list of a report's sources as a Word (.docx) file in APA 7th style,
ready to paste into a student's report. No LLM calls, and nothing invented:
authors, year, venue and DOI are written only where the scholarly API supplied
them; web pages get "n.d." and the date they were accessed.
"""
from __future__ import annotations

import io
import re
from datetime import date
from urllib.parse import urlparse

from docx import Document
from docx.shared import Inches, Pt

from schemas.research import ResearchDocument
from schemas.source import Source, SourceType
from tools.report_text import unique_sources

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

# One reference is a list of (text, italic) pieces.
Piece = tuple[str, bool]


# Site names for hosts that students meet often; others show the web address.
_SITE_NAMES = {
    "pubmed.ncbi.nlm.nih.gov": "PubMed",
    "pmc.ncbi.nlm.nih.gov": "PubMed Central",
    "who.int": "World Health Organization",
    "cdc.gov": "Centers for Disease Control and Prevention",
    "nih.gov": "National Institutes of Health",
    "en.wikipedia.org": "Wikipedia",
}


def _site(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.hostname or url
    host = host[4:] if host.startswith("www.") else host
    if host == "ncbi.nlm.nih.gov" and parsed.path.startswith("/pmc/"):
        return "PubMed Central"
    return _SITE_NAMES.get(host, host)


def _clean_url(url: str) -> str:
    """PubMed links often carry tracking codes after "?"; the page is the same without them."""
    parsed = urlparse(url)
    if parsed.hostname == "pubmed.ncbi.nlm.nih.gov" and parsed.query:
        return parsed._replace(query="", fragment="").geturl()
    return url


def _page_title(title: str) -> str:
    """Drop a short site name that pages add to their titles: 'Title | PLOS Biology'."""
    for sep in (" | ", " - ", " – ", " — "):
        head, _, tail = title.rpartition(sep)
        if head and len(tail) <= 40 and len(head) >= 15:
            return head.strip()
    return title.strip()


def _initials(given: str) -> str:
    parts = []
    for name in given.split():
        bits = [b for b in name.split("-") if b]
        parts.append("-".join(b[0].upper() + "." for b in bits))
    return " ".join(parts)


def apa_author(name: str) -> str:
    """'Ada K. Lovelace' -> 'Lovelace, A. K.'. Names already in 'Last, First'
    form are kept in that order; a one-word name (an organisation) is unchanged."""
    name = " ".join(name.split())
    if "," in name:
        last, given = (p.strip() for p in name.split(",", 1))
    else:
        words = name.split()
        if len(words) < 2:
            return name
        last, given = words[-1], " ".join(words[:-1])
    return f"{last}, {_initials(given)}" if given else last


def _author_list(authors: list[str]) -> str:
    names = [apa_author(a) for a in authors if a.strip()]
    if len(names) > 20:  # APA 7: first 19, an ellipsis, then the last author
        return ", ".join(names[:19]) + ", . . . " + names[-1]
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + ", & " + names[-1]


def _end(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "?", "!")) else text + "."


def _long_date(d: date) -> str:
    return f"{d:%B} {d.day}, {d.year}"


def apa_reference(source: Source, accessed: date) -> list[Piece]:
    url = str(source.url)
    year = str(source.year) if source.year else "n.d."
    link = f"https://doi.org/{source.doi}" if source.doi else url
    is_paper = source.source_type == SourceType.ACADEMIC and bool(source.authors or source.year)

    if is_paper:
        pieces: list[Piece] = []
        if source.authors:
            pieces.append((f"{_end(_author_list(source.authors))} ({year}). {_end(source.title)} ", False))
        else:
            pieces.append((f"{_end(source.title)} ({year}). ", False))
        if source.venue == "arXiv":
            pieces[-1] = (pieces[-1][0].rstrip(". ") + " [Preprint]. ", False)
            pieces.append(("arXiv", True))
            pieces.append((f". {link}", False))
        elif source.venue:
            pieces.append((source.venue, True))
            pieces.append((f". {link}", False))
        else:
            pieces.append((link, False))
        return pieces

    # Web page: no author is known, so the title comes first (APA 7).
    title = (_end(_page_title(source.title)), True)
    if urlparse(url).hostname in ("doi.org", "dx.doi.org"):  # a DOI is permanent: no site or access date
        return [title, (f" ({year}). {url}", False)]
    return [
        title,
        (f" ({year}). {_site(url)}. Retrieved {_long_date(accessed)}, from {_clean_url(url)}", False),
    ]


def _sort_key(pieces: list[Piece]) -> str:
    return re.sub(r"[^a-z0-9 ]", "", "".join(text for text, _ in pieces).lower())


def export_references_docx(document: ResearchDocument, topic: str = "", accessed: date | None = None) -> bytes:
    accessed = accessed or date.today()
    references = sorted((apa_reference(s, accessed) for s in unique_sources(document)), key=_sort_key)

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    heading = doc.add_paragraph()
    heading.alignment = 1  # centre
    heading.add_run("References").bold = True

    note = doc.add_paragraph()
    note.add_run(
        (f"Sources collected by InsightForge for “{topic}”. " if topic else "Sources collected by InsightForge. ")
        + "Check each entry against the original before citing it."
    ).italic = True

    for pieces in references:
        par = doc.add_paragraph()
        fmt = par.paragraph_format
        fmt.left_indent = Inches(0.5)
        fmt.first_line_indent = Inches(-0.5)  # hanging indent
        fmt.line_spacing = 2.0
        fmt.space_after = Pt(0)
        for text, italic in pieces:
            par.add_run(text).italic = italic

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
