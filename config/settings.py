from dotenv import load_dotenv
import os

from utils.logger import logger

load_dotenv()

# ---------------------------------------------------------------------------
# API Keys
# ---------------------------------------------------------------------------

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
# Optional. Scholarly search works without it on a small shared daily budget;
# a free key from https://openalex.org/settings/api gives the app its own.
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY")

if not GEMINI_API_KEY:
    logger.error("GEMINI_API_KEY not found.")
    raise ValueError("GEMINI_API_KEY not found. Please add it to your .env file.")

logger.info("Environment variables loaded successfully.")

# ---------------------------------------------------------------------------
# LLM routing
#
# Every agent runs on Gemini (see config/llm.py for the model).
# ---------------------------------------------------------------------------

# Gemini free tier allows 15 requests a minute. Every Gemini call in the app
# waits for a slot under this ceiling, so bursts are queued, not rejected.
GEMINI_REQUESTS_PER_MINUTE: int = 14

# A failed run's plan and finished sections are kept this long, so running the
# same topic again resumes instead of starting over.
RESUME_HOURS: int = 6

# Extra pause between sections (researcher and writer loops). Not needed: the
# request pacer above already keeps the app under Gemini's per-minute limit.
SECTION_RATE_LIMIT_DELAY: int = 0

# --- Researcher budget ---
MAX_RESULTS_PER_QUERY: int = 3
MAX_SOURCES_FOR_PROMPT: int = 5
# Characters kept per source: the passages of the page that best match the
# section, not its first lines. The fact-checker reads the same text for up to
# FC_MAX_SOURCES sources (about 45k tokens at most, in one request).
SNIPPET_CHAR_LIMIT: int = 1500
# Added to the search score of academic and government pages when choosing which
# pages a section is written from. Small, so relevance still decides first.
TRUSTED_SOURCE_BONUS: float = 0.15
# Web searches and page downloads that run at the same time for one section.
# They cost no Gemini requests. 1 runs them one after another. Kept low so
# websites are not flooded with requests.
PARALLEL_DOWNLOADS: int = 5

# --- Academic search (OpenAlex + arXiv; no LLM calls) ---
ACADEMIC_RESULTS_PER_SECTION: int = 3
# How many of the MAX_SOURCES_FOR_PROMPT slots go to papers when any are found,
# so the section is written from them without making the prompt longer.
ACADEMIC_SOURCES_IN_PROMPT: int = 2

# The Citation step maps claims to sources, but nothing in the app, the PDF or
# the Ask tab reads that mapping (the fact-check already names the source behind
# each verdict). It is off to save one Gemini request per run; set True to run it.
RUN_CITATION_STEP: bool = False

# --- Source quality filter ---
MIN_SOURCE_SCORE: float = 0.5

# Domains dropped from search results: social posts, forums, blogs and press-release
# wires are weak evidence for a research report. Edit freely.
LOW_QUALITY_DOMAINS: tuple[str, ...] = (
    "facebook.com", "instagram.com", "tiktok.com", "x.com", "twitter.com",
    "reddit.com", "quora.com", "medium.com", "youtube.com", "youtu.be",
    "pinterest.com", "linkedin.com", "finance.yahoo.com", "wikipedia.org",
    "cryptorank.io", "cointelegraph.com", "coindesk.com", "decrypt.co", "bitcoinist.com",
    "newsbtc.com", "stocktitan.net", "benzinga.com", "seekingalpha.com", "investing.com",
    "marketbeat.com", "tipranks.com", "zacks.com", "fool.com",
)

# --- FactChecker / CitationAgent budget ---
# Must cover every source the researcher collects, otherwise claims backed by
# later sources are wrongly marked UNVERIFIABLE (a run can gather 50+).
FC_MAX_SOURCES: int = 120  # web sources plus papers; a long run can reach ~100
# Same as SNIPPET_CHAR_LIMIT: the checker must see what the writer saw, or it
# marks claims from later in a page as UNVERIFIABLE.
FC_SNIPPET_CHARS: int = SNIPPET_CHAR_LIMIT
# Paper to PPT: max characters of paper text sent to the LLM (~10k tokens)
PPT_PAPER_CHAR_LIMIT: int = 40000
