from __future__ import annotations

import threading
import time
import xml.etree.ElementTree as ET

import httpx

from utils.logger import logger

USER_AGENT = "InsightForge/0.6 (student research project)"


class ArXivProvider:
    """
    Wraps the arXiv Atom API (free, no key).

    Calls are spaced at least MIN_INTERVAL seconds apart across the whole
    process, as arXiv asks automated clients to pace their requests.
    """

    _URL = "https://export.arxiv.org/api/query"
    _NS = {"atom": "http://www.w3.org/2005/Atom"}
    MIN_INTERVAL = 3.0

    _lock = threading.Lock()
    _last_call = 0.0

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        """Return parsed arXiv entries for *query* ([] on any failure)."""
        with ArXivProvider._lock:
            wait = ArXivProvider.MIN_INTERVAL - (time.monotonic() - ArXivProvider._last_call)
            if wait > 0:
                time.sleep(wait)
            ArXivProvider._last_call = time.monotonic()

        try:
            resp = httpx.get(
                self._URL,
                params={
                    "search_query": f"all:{query}",
                    "start": 0,
                    "max_results": max(1, min(max_results, 25)),
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                },
                headers={"User-Agent": USER_AGENT},
                timeout=15,
                follow_redirects=True,
            )
            resp.raise_for_status()
            return self._parse_feed(resp.text)
        except Exception as exc:
            logger.warning(f"arXiv: search failed for '{query}': {exc}")
            return []

    def _parse_feed(self, xml_text: str) -> list[dict]:
        results: list[dict] = []
        for entry in ET.fromstring(xml_text).findall("atom:entry", self._NS):
            text = lambda tag: (entry.findtext(f"atom:{tag}", default="", namespaces=self._NS) or "").strip()
            raw_id = text("id")
            arxiv_id = raw_id.split("/abs/")[-1] if "/abs/" in raw_id else ""
            if not arxiv_id or not text("title"):
                continue
            published = text("published")
            results.append({
                "arxiv_id": arxiv_id,
                "title": " ".join(text("title").split()),
                "abstract": " ".join(text("summary").split()),
                "year": int(published[:4]) if published[:4].isdigit() else None,
                "authors": [
                    (a.findtext("atom:name", default="", namespaces=self._NS) or "").strip()
                    for a in entry.findall("atom:author", self._NS)
                ],
                "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
                "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
            })
        return results
