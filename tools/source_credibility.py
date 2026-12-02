"""
Rule-based source judgement for students (no LLM calls).

``classify_source`` sorts a URL into academic / news / government / industry /
other. ``assess_source`` turns that, plus whatever bibliographic details the
source carries, into a "Can I cite this?" badge with a one-line reason in
plain words.

Green  = usually fine to cite in coursework.
Yellow = usable with care; the reason says what to watch for.
Red    = a starting point only; follow its references instead of citing it.

The badge is a rule of thumb from the kind of source. It is not a judgement
of whether a particular page is correct, and the student's teacher has the
final word on what is acceptable.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from urllib.parse import urlparse

from schemas.research import ResearchDocument
from schemas.source import Source, SourceType
from tools.report_text import unique_sources
from tools.retractions import title_says_retracted

_ACADEMIC = (
    "arxiv.org", "ieee.org", "acm.org", "nature.com", "science.org", "sciencedirect.com",
    "springer.com", "springeropen.com", "wiley.com", "tandfonline.com", "sagepub.com",
    "aps.org", "aip.org", "iop.org", "frontiersin.org", "mdpi.com", "plos.org", "cell.com",
    "preprints.org", "biorxiv.org", "medrxiv.org", "ssrn.com", "openreview.net", "doi.org",
    "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov", "researchgate.net", "semanticscholar.org", "jstor.org",
)
_NEWS = (
    "reuters.com", "bbc.com", "bbc.co.uk", "cnn.com", "nytimes.com", "theguardian.com",
    "forbes.com", "bloomberg.com", "wsj.com", "ft.com", "economist.com", "cnbc.com",
    "techcrunch.com", "wired.com", "theverge.com", "arstechnica.com", "zdnet.com",
    "venturebeat.com", "technologyreview.com", "quantamagazine.org", "newscientist.com",
    "phys.org", "sciencedaily.com", "sciencemediacentre.org", "prnewswire.com",
    "businesswire.com", "globenewswire.com", "quantumcomputingreport.com", "thequantuminsider.com",
)
_INDUSTRY_HOSTS = (
    "ibm.com", "microsoft.com", "aws.amazon.com", "google.com", "nvidia.com",
    "quantinuum.com", "ionq.com", "quera.com", "rigetti.com", "dwavesys.com",
)
_INDUSTRY_PATHS = ("/blog", "/insights", "/press", "/whitepaper", "/resources")


def classify_source(url: str) -> str:
    """Rule-based source-type classifier (no LLM), matched on the URL's host."""
    parsed = urlparse(url.lower())
    host = parsed.hostname or ""

    def on(domains) -> bool:
        return any(host == d or host.endswith("." + d) for d in domains)

    if on(_ACADEMIC):
        return "academic"
    if on(_NEWS):
        return "news"
    if (
        host.endswith((".gov", ".edu", ".mil", ".gov.uk", ".ac.uk", ".gc.ca"))
        or on(("who.int", "un.org", "europa.eu", "oecd.org", "worldbank.org"))
    ):
        return "government"
    if on(_INDUSTRY_HOSTS) or any(p in parsed.path for p in _INDUSTRY_PATHS) or "/blog" in host:
        return "industry"
    return "other"


# ---------------------------------------------------------------------------
# Can I cite this?
# ---------------------------------------------------------------------------

GREEN, YELLOW, RED = "green", "yellow", "red"

BADGE_LABELS = {GREEN: "Can cite", YELLOW: "Cite with care", RED: "Don't cite"}

_PREPRINT_HOSTS = (
    "arxiv.org", "biorxiv.org", "medrxiv.org", "ssrn.com", "preprints.org",
    "openreview.net", "researchsquare.com", "chemrxiv.org", "osf.io",
)
# DOI prefixes registered to preprint servers (arXiv, bioRxiv/medRxiv, SSRN, Preprints.org).
_PREPRINT_DOI_PREFIXES = ("10.48550/", "10.1101/", "10.2139/", "10.20944/")
_PREPRINT_VENUE_WORDS = ("arxiv", "biorxiv", "medrxiv", "ssrn", "preprint", "research square", "chemrxiv")
_REFERENCE_HOSTS = ("wikipedia.org", "wikihow.com", "britannica.com", "quora.com", "reddit.com", "medium.com")
_OLD_AFTER_YEARS = 10


@dataclass(frozen=True)
class Credibility:
    badge: str    # GREEN, YELLOW or RED
    kind: str     # short name of the kind of source, e.g. "Peer-reviewed paper"
    reason: str   # one sentence in plain words

    @property
    def label(self) -> str:
        return BADGE_LABELS[self.badge]


def _host(url: str) -> str:
    host = (urlparse(url.lower()).hostname or "")
    return host[4:] if host.startswith("www.") else host


def _on(host: str, domains) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def is_preprint(source: Source) -> bool:
    host = _host(str(source.url))
    doi = (source.doi or "").lower().replace("https://doi.org/", "")
    venue = (source.venue or "").lower()
    return (
        _on(host, _PREPRINT_HOSTS)
        or doi.startswith(_PREPRINT_DOI_PREFIXES)
        or any(word in venue for word in _PREPRINT_VENUE_WORDS)
    )


def assess_source(source: Source, today: date | None = None) -> Credibility:
    """Badge, kind and reason for one source."""
    url = str(source.url)
    host = _host(url)
    kind = classify_source(url)
    if source.source_type == SourceType.ACADEMIC:
        kind = "academic"

    if title_says_retracted(source.title):
        return Credibility(
            RED, "Retracted paper",
            "The journal has withdrawn this paper, so its findings cannot be relied on. Do not use it as evidence.",
        )

    if _on(host, _REFERENCE_HOSTS) or source.source_type in (SourceType.WIKIPEDIA, SourceType.BLOG):
        result = Credibility(
            RED, "Encyclopedia, blog or forum",
            "Anyone can write this. Use it to get oriented, then cite the sources it points to.",
        )
    elif kind == "academic" and is_preprint(source):
        result = Credibility(
            YELLOW, "Preprint",
            "A preprint has not been peer-reviewed yet. Say so if you cite it, and look for the published version.",
        )
    elif kind == "academic":
        result = Credibility(
            GREEN, "Research paper",
            "Published research. Good to cite for evidence; check the study's limits before leaning on one paper.",
        )
    elif kind == "government":
        result = Credibility(
            GREEN, "Government or university page",
            "Run by a public body or university, so usually reliable. Check the date and who wrote the page.",
        )
    elif kind == "news":
        result = Credibility(
            YELLOW, "News report",
            "Fine for recent events and background. For a scientific claim, cite the study the article reports on.",
        )
    elif kind == "industry":
        result = Credibility(
            YELLOW, "Company page",
            "A company describing its own work may stress the good news. Cross-check key claims elsewhere.",
        )
    elif source.source_type in (SourceType.OFFICIAL, SourceType.DOCUMENTATION):
        result = Credibility(
            YELLOW, "Official or documentation page",
            "Reliable for what the organisation itself does or says; not independent evidence about it.",
        )
    else:
        result = Credibility(
            YELLOW, "Unknown kind of source",
            "Check who wrote it, when, and whether it names its sources before you cite it.",
        )

    year = source.year
    if year and (today or date.today()).year - year >= _OLD_AFTER_YEARS:
        result = Credibility(
            result.badge, result.kind,
            f"{result.reason} Published in {year}, so look for newer work too.",
        )
    return result


def assess_all(document: ResearchDocument) -> list[tuple[int, Source, Credibility]]:
    """(number, source, credibility) in the numbering the Sources tab uses."""
    return [(n, s, assess_source(s)) for n, s in enumerate(unique_sources(document), start=1)]


def badge_counts(items: list[tuple[int, Source, Credibility]]) -> dict[str, int]:
    counts = {GREEN: 0, YELLOW: 0, RED: 0}
    for _, _, cred in items:
        counts[cred.badge] += 1
    return counts
