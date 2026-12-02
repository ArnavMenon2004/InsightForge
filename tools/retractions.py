"""
Finds retracted papers among a report's sources (no LLM calls).

Two checks:
1. The title. Publishers put "Retracted:" in front of it. This is free.
2. OpenAlex's records, for sources whose address contains a DOI, PubMed or
   PMC number. At most three small requests check a whole report.

A copy of a retracted paper under another address is caught by its title.
A retraction can still be missed: a page may carry none of these ids, or
OpenAlex may not have recorded it yet.
"""
from __future__ import annotations

import re

from providers.openalex_provider import OpenAlexProvider
from schemas.source import Source

# "Retracted: ...", "RETRACTED ARTICLE: ...", "[Retracted] ...", "Retraction notice to ...".
# A page about retractions in general ("Retraction rates in ...") does not match.
_RETRACTED_TITLE = re.compile(
    r"^\s*(?:[\[(]\s*retract(?:ed|ion)\b[^\])]{0,20}[\])]"
    r"|retract(?:ed|ion)(?:\s+(?:article|paper|notice|note))?\s*(?:[:\u2013\u2014]|-\s)"
    r"|retraction\s+(?:notice|note)\s+(?:to|for|of)\b)",
    re.I,
)


def title_says_retracted(title: str) -> bool:
    return bool(_RETRACTED_TITLE.match(title or ""))


def title_key(title: str) -> str:
    """
    A title reduced to its words, so copies of one paper compare equal.
    Empty when it is too short to identify a paper.
    """
    text = _RETRACTED_TITLE.sub("", title or "")
    key = re.sub(r"[^a-z0-9]", "", text.lower())
    return key if len(key) >= 40 else ""


def _same_title(a: str, b: str) -> bool:
    """Equal, or one is a long cut-off version of the other (a short title can start many papers' names)."""
    return a == b or (min(len(a), len(b)) >= 60 and (a.startswith(b) or b.startswith(a)))


def paper_ids(source: Source) -> dict[str, str]:
    """The DOI, PubMed and PMC numbers found in a source's details or address."""
    url = str(source.url)
    ids: dict[str, str] = {}
    if m := re.search(r"/articles/PMC(\d+)", url, re.I):
        ids["pmcid"] = m.group(1)
    if m := re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", url):
        ids["pmid"] = m.group(1)
    if source.doi:
        ids["doi"] = source.doi.lower()
    elif m := re.search(r"(10\.\d{4,9}/[^?#\s]+)", url):
        ids["doi"] = re.sub(r"(/full|/pdf|/fulltext|/abstract|/epdf|\.pdf|/)+$", "", m.group(1).lower())
    elif m := re.search(r"nature\.com/articles/([a-z0-9-]+)", url):
        ids["doi"] = f"10.1038/{m.group(1)}"
    # A comma or pipe would change the meaning of the OpenAlex filter.
    return {k: v for k, v in ids.items() if not re.search(r"[,|]", v)}


def find_retracted(sources: list[Source], provider: OpenAlexProvider | None = None) -> set[str]:
    """Addresses of the retracted papers among *sources*."""
    flagged = {str(s.url) for s in sources if title_says_retracted(s.title)}
    titles = {title_key(s.title) for s in sources if str(s.url) in flagged}

    ids = {str(s.url): paper_ids(s) for s in sources}
    provider = provider or OpenAlexProvider()
    for id_type in ("doi", "pmid", "pmcid"):
        wanted = sorted({found[id_type] for found in ids.values() if id_type in found})
        if not wanted:
            continue
        retracted_ids = set()
        for work in provider.find_retracted(id_type, wanted):
            # OpenAlex returns full addresses; the id is what follows the host.
            value = str((work.get("ids") or {}).get(id_type) or "").lower()
            number = value.rstrip("/").rsplit("/", 1)[-1].removeprefix("pmc")
            retracted_ids.add(value.split("doi.org/")[-1] if id_type == "doi" else number)
            titles.add(title_key(work.get("title") or ""))
        flagged |= {url for url, found in ids.items() if found.get(id_type) in retracted_ids}

    titles.discard("")
    for source in sources:
        key = title_key(source.title)
        # Search engines cut long titles short and add the site's name after them.
        if key and any(_same_title(key, t) for t in titles):
            flagged.add(str(source.url))
    return flagged
