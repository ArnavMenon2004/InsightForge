from __future__ import annotations

import time

import httpx

from config.settings import OPENALEX_API_KEY
from utils.logger import logger

USER_AGENT = "InsightForge/0.6 (student research project)"


class OpenAlexProvider:
    """
    Wraps the OpenAlex works search (https://api.openalex.org).

    Works without a key on a small daily budget shared per IP address;
    set OPENALEX_API_KEY in .env to give the app its own free budget.
    """

    _URL = "https://api.openalex.org/works"
    _FIELDS = (
        "id,doi,title,publication_year,authorships,cited_by_count,open_access,"
        "primary_location,abstract_inverted_index,referenced_works"
    )

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        """Return raw OpenAlex work records for *query* ([] on any failure)."""
        params = {
            "search": query,
            "per-page": max(1, min(max_results, 25)),
            "filter": "has_abstract:true",
            "select": self._FIELDS,
        }
        if OPENALEX_API_KEY:
            params["api_key"] = OPENALEX_API_KEY

        for attempt in (1, 2):
            try:
                resp = httpx.get(
                    self._URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=15
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt == 1:
                    time.sleep(5)
                    continue
                resp.raise_for_status()
                return resp.json().get("results", [])
            except Exception as exc:
                if attempt == 1 and isinstance(exc, httpx.TransportError):
                    time.sleep(3)
                    continue
                logger.warning(f"OpenAlex: search failed for '{query}': {exc}")
                return []
        return []
