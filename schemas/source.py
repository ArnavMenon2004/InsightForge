from enum import Enum

from pydantic import BaseModel, HttpUrl


class SourceType(str, Enum):
    OFFICIAL = "Official"
    ACADEMIC = "Academic"
    GOVERNMENT = "Government"
    NEWS = "News"
    DOCUMENTATION = "Documentation"
    WIKIPEDIA = "Wikipedia"
    BLOG = "Blog"
    OTHER = "Other"


class Source(BaseModel):
    """
    Normalized search result used throughout the application.
    """

    title: str

    url: HttpUrl

    snippet: str

    source_type: SourceType = SourceType.OTHER

    score: float | None = None

    # Bibliographic metadata. Filled for papers from the scholarly APIs,
    # None for ordinary web pages (web search returns no authors or dates).
    authors: list[str] | None = None
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    pdf_url: str | None = None
    cited_by: int | None = None
    paper_id: str | None = None          # OpenAlex work id, e.g. "W2741809807"
    references: list[str] | None = None  # OpenAlex ids of the works this paper cites
