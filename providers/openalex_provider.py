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
        "primary_location,abstract_inverted_index,referenced_works,is_retracted"
    )

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        """Return raw OpenAlex work records for *query* ([] on any failure)."""
        # OpenAlex leaves retracted and withdrawn works out of a normal search. Do not
        # add an is_retracted filter here: it would bring withdrawn works back.
        return self._get({
            "search": query,
            "per-page": max(1, min(max_results, 25)),
            "filter": "has_abstract:true",
            "select": self._FIELDS,
        }, f"search for '{query}'")

    def find_retracted(self, id_type: str, ids: list[str]) -> list[dict]:
        """
        The retracted works among *ids* (``id_type`` is doi, pmid or pmcid).

        One request checks up to 50 ids and costs a tenth of a search. Returns []
        on failure, so a problem at OpenAlex never stops a report.
        """
        found: list[dict] = []
        for start in range(0, len(ids), 50):
            found += self._get({
                "filter": f"{id_type}:{'|'.join(ids[start:start + 50])},is_retracted:true",
                "per-page": 50,
                "select": "ids,title",
            }, f"retraction check ({id_type})")
        return found

    @staticmethod
    def _get(params: dict, what: str) -> list[dict]:
        headers = {"User-Agent": USER_AGENT}
        if OPENALEX_API_KEY:
            # Not in the address: a failed request's address is written to the log.
            headers["Authorization"] = f"Bearer {OPENALEX_API_KEY}"

        for attempt in (1, 2):
            try:
                resp = httpx.get(
                    OpenAlexProvider._URL, params=params, headers=headers, timeout=15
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
                logger.warning(f"OpenAlex: {what} failed: {exc}")
                return []
        return []
