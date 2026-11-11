"""
BibTeX export of a report's sources. No LLM calls, and nothing invented:
authors, year, venue and DOI are written only where the scholarly API
supplied them; web pages are exported as @online with their access date.
"""
from __future__ import annotations

import re
from datetime import date
from urllib.parse import urlparse

from schemas.research import ResearchDocument
from schemas.source import Source, SourceType
from tools.report_text import unique_sources


def _site(url: str) -> str:
    host = urlparse(url).hostname or url
    return host[4:] if host.startswith("www.") else host


def _escape(text: str) -> str:
    return re.sub(r"([&%$#_])", r"\\\1", text.replace("{", "").replace("}", ""))


def _key(source: Source, used: set[str]) -> str:
    if source.authors:
        base = re.sub(r"[^a-z]", "", source.authors[0].split()[-1].lower()) or "ref"
        base += str(source.year or "")
    else:
        base = re.sub(r"[^a-z0-9]", "", _site(str(source.url)).split(".")[0].lower()) or "web"
    word = next((w for w in re.findall(r"[a-z]+", source.title.lower()) if len(w) > 3), "")
    key, n = f"{base}{word}", 2
    while key in used:
        key, n = f"{base}{word}{n}", n + 1
    used.add(key)
    return key


def export_bibtex(document: ResearchDocument, accessed: date | None = None) -> str:
    accessed = accessed or date.today()
    lines = ["% Sources collected by InsightForge. Check each entry before citing it.", ""]
    used: set[str] = set()
    for source in unique_sources(document):
        url = str(source.url)
        fields: list[tuple[str, str]] = []
        is_paper = source.source_type == SourceType.ACADEMIC and (source.authors or source.year)
        if is_paper:
            kind = "misc" if source.venue == "arXiv" else "article"
            if source.authors:
                fields.append(("author", " and ".join(_escape(a) for a in source.authors)))
            fields.append(("title", "{" + _escape(source.title) + "}"))
            if source.venue == "arXiv":
                fields.append(("howpublished", "arXiv preprint"))
            elif source.venue:
                fields.append(("journal", _escape(source.venue)))
            if source.year:
                fields.append(("year", str(source.year)))
            if source.doi:
                fields.append(("doi", source.doi))
        else:
            kind = "online"
            fields.append(("title", "{" + _escape(source.title) + "}"))
            fields.append(("organization", _site(url)))
            fields.append(("urldate", accessed.isoformat()))
        fields.append(("url", url))

        lines.append(f"@{kind}{{{_key(source, used)},")
        lines.extend(f"  {name} = {{{value}}}," for name, value in fields)
        lines.append("}")
        lines.append("")
    return "\n".join(lines)
