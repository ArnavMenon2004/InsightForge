from __future__ import annotations

import re

from config.settings import SNIPPET_CHAR_LIMIT
from providers.arxiv_provider import ArXivProvider
from providers.openalex_provider import OpenAlexProvider
from schemas.source import Source, SourceType
from tools.base_tool import BaseTool
from utils.logger import logger

_STOP = {
    "the", "and", "for", "with", "from", "into", "that", "this", "their", "what", "how",
    "are", "its", "about", "using", "use", "new", "based", "between", "toward", "towards",
    "current", "future", "state", "overview", "introduction", "research", "study", "paper",
}


def _keywords(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP]


class AcademicSearchTool(BaseTool):
    """
    Searches OpenAlex and arXiv and returns papers as ``Source`` objects
    (source_type=ACADEMIC) carrying real bibliographic metadata.

    Makes no LLM calls. Same ``execute(query, max_results)`` interface as
    ``WebSearchTool``. Never raises: a failed provider just contributes nothing.
    """

    def __init__(
        self,
        openalex: OpenAlexProvider | None = None,
        arxiv: ArXivProvider | None = None,
    ) -> None:
        self._openalex = openalex or OpenAlexProvider()
        self._arxiv = arxiv or ArXivProvider()

    def execute(self, query: str, max_results: int = 3) -> list[Source]:
        terms = _keywords(query)
        if not terms:
            return []
        short_query = " ".join(dict.fromkeys(terms))  # de-duplicated, order kept

        candidates: list[Source] = []
        for raw in self._openalex.search(short_query, max_results=max_results * 2):
            source = self._from_openalex(raw)
            if source:
                candidates.append(source)
        # arXiv covers physics, maths and computing; ask only when OpenAlex is short.
        if len(candidates) < max_results:
            for raw in self._arxiv.search(short_query, max_results=max_results):
                source = self._from_arxiv(raw)
                if source:
                    candidates.append(source)

        kept: list[Source] = []
        seen: set[str] = set()
        for source in candidates:
            key = re.sub(r"[^a-z0-9]", "", source.title.lower())[:80]
            if key in seen or not self._is_relevant(source, terms):
                continue
            seen.add(key)
            kept.append(source)

        logger.debug(f"AcademicSearchTool: '{short_query}' → {len(kept[:max_results])} papers.")
        return kept[:max_results]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_relevant(source: Source, terms: list[str]) -> bool:
        """Keep a paper only if it shares enough query words (drops off-topic hits)."""
        text = f"{source.title} {source.snippet}".lower()
        hits = sum(1 for t in set(terms) if t in text)
        return hits >= min(2, len(set(terms)))

    @staticmethod
    def _snippet(authors: list[str], year: int | None, venue: str | None, abstract: str) -> str:
        who = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        head = " ".join(p for p in [who, f"({year})" if year else "", venue or ""] if p)
        return (f"{head}\n\n{abstract}" if head else abstract)[:SNIPPET_CHAR_LIMIT]

    @classmethod
    def _from_openalex(cls, work: dict) -> Source | None:
        try:
            title = " ".join((work.get("title") or "").split())
            index = work.get("abstract_inverted_index") or {}
            if not title or not index or work.get("is_retracted"):
                return None
            positions = sorted((pos, word) for word, places in index.items() for pos in places)
            abstract = " ".join(word for _, word in positions)

            authors = [
                (a.get("author") or {}).get("display_name", "")
                for a in work.get("authorships") or []
            ]
            authors = [a for a in authors if a]
            year = work.get("publication_year")
            venue = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
            doi_url = work.get("doi") or ""
            paper_id = (work.get("id") or "").rsplit("/", 1)[-1]

            return Source(
                title=title,
                url=doi_url or work["id"],
                snippet=cls._snippet(authors, year, venue, abstract),
                source_type=SourceType.ACADEMIC,
                authors=authors or None,
                year=year,
                venue=venue,
                doi=doi_url.replace("https://doi.org/", "") or None,
                pdf_url=(work.get("open_access") or {}).get("oa_url"),
                cited_by=work.get("cited_by_count"),
                paper_id=paper_id or None,
                references=[r.rsplit("/", 1)[-1] for r in work.get("referenced_works") or []] or None,
            )
        except Exception as exc:
            logger.debug(f"AcademicSearchTool: OpenAlex parse error: {exc}")
            return None

    @classmethod
    def _from_arxiv(cls, paper: dict) -> Source | None:
        try:
            # arXiv keeps withdrawn papers and says so at the start of the abstract.
            if re.match(r"\s*(this (paper|article|submission|manuscript) (has been|is|was) )?withdrawn\b",
                        paper.get("abstract") or "", re.I):
                return None
            authors = [a for a in paper.get("authors") or [] if a]
            return Source(
                title=paper["title"],
                url=paper["abs_url"],
                snippet=cls._snippet(authors, paper.get("year"), "arXiv", paper.get("abstract", "")),
                source_type=SourceType.ACADEMIC,
                authors=authors or None,
                year=paper.get("year"),
                venue="arXiv",
                pdf_url=paper.get("pdf_url"),
            )
        except Exception as exc:
            logger.debug(f"AcademicSearchTool: arXiv parse error: {exc}")
            return None
