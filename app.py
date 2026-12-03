"""
InsightForge — Streamlit front-end.
Redesigned UI: research intelligence platform aesthetic.
All pipeline logic, schemas, and backend calls are unchanged.
"""

import html
import re
import time
from datetime import date
from urllib.parse import urlparse

import streamlit as st
import streamlit.components.v1 as components
from pypdf import PdfReader

from agents.base_agent import BaseAgent
from agents.claim_checker import ClaimCheckAgent
from agents.paper_matrix import PaperMatrixAgent
from agents.qa import QAAgent
from agents.study import StudyAgent
from config.settings import PPT_PAPER_CHAR_LIMIT, RESUME_HOURS
from prompts.ppt import PPT_OUTLINE_PROMPT, SlideOutline
from schemas.state import GraphState
from tools.export import PDFExporter
from tools.knowledge_graph import generate_knowledge_graph_html
from tools.reference_export import DOCX_MIME, export_references_docx
from tools.report_text import unique_sources
from tools.source_credibility import assess_source, classify_source
from tools.table_export import XLSX_MIME, to_xlsx
from tools.pdf_extractor import extract_paper, find_year, fit_to_limit
from tools.ppt_checker import unverified_numbers
from tools.ppt_generator import PPTGenerator
from student_ui import (
    STUDENT_CSS,
    cite_badge_html,
    cite_reason_html,
    render_cite_summary,
    render_reading_path,
    render_study_kit,
)
from utils import checkpoint, library, research_jobs
from utils.logger import logger


def friendly_error(error, prefix: str) -> str:
    """Turn a raw exception/error string into a short, user-readable message."""
    text = str(error)
    low = text.lower()
    if "perday" in low:
        why = ("Gemini's free daily limit has been used up. It resets at midnight Pacific time "
               "(1:30 PM in India). Finished sections are saved, so the same topic continues from "
               "there after the reset.")
    elif "500 internal" in low or "internal error" in low:
        why = ("Google's AI service hit a temporary internal error. "
               "Please try again in a minute or two.")
    elif "503" in text or "unavailable" in low or "high demand" in low:
        why = ("The AI model is temporarily overloaded on Google's side. "
               "This usually clears within a few minutes — please try again shortly.")
    elif "429" in text or "resource_exhausted" in low or "quota" in low or "rate limit" in low:
        why = "The API rate limit or daily quota was reached. Wait a bit, or check your API usage, then try again."
    elif "timed out" in low or "timeout" in low or "deadline" in low:
        why = "The AI model took too long to respond. Please try again."
    elif "api key" in low or "api_key" in low or "permission_denied" in low or "401" in text or "403" in text:
        why = "There is a problem with an API key. Check GEMINI_API_KEY and TAVILY_API_KEY in your .env file."
    else:
        why = "Something unexpected went wrong. Details are in the terminal log."
    logger.error(f"{prefix} {text}")
    return f"{prefix} {why}"

def run_page_script(js: str) -> None:
    """Run a small script against the page (Streamlit gives no way to scroll it)."""
    markup = f"<script>{js}</script>"
    try:
        components.html(markup, height=0)
    except Exception:
        st.iframe(markup, height=1)  # components.html is being retired in newer Streamlit



# Links this browser to its research run, so a reload, a lost connection or a
# new tab finds the run again. The page address never contains the run's id.
RUN_COOKIE = "insightforge_run"
SHOW_ENDED_RUN_FOR = 60 * 60  # seconds; later, a new page starts empty


def remember_run(job_id: str) -> None:
    run_page_script(
        f"window.parent.document.cookie='{RUN_COOKIE}={job_id}; path=/; max-age=43200; SameSite=Lax';"
    )


def current_job():
    """This page's research run, or None."""
    if "job_id" not in st.session_state:
        # A new page (or a reconnection after the old one was forgotten).
        job_id = st.context.cookies.get(RUN_COOKIE, "")
        job = research_jobs.get(job_id)
        if job and not job.running and time.time() - job.ended_at > SHOW_ENDED_RUN_FOR:
            job_id = ""
        st.session_state["job_id"] = job_id if job else ""
    return research_jobs.get(st.session_state["job_id"])


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="InsightForge",
    page_icon="◈",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Colours: a light mode (the default) and the original dark mode
# ---------------------------------------------------------------------------

DARK_PALETTE = {
    "bg": "#0c0c0e", "surface": "#0f0f14", "surface-2": "#111118",
    "border": "#1c1c26", "border-strong": "#2a2a3a",
    "text-strong": "#ffffff", "text": "#e0e0f0", "text-soft": "#c8c8e0",
    "muted": "#a0a0c0", "dim": "#8888aa", "placeholder": "#6f6f8a",
    "accent": "#8f8fe0", "accent-border": "#4a4a7a", "exec-accent": "#4a4a8a",
    "hover-bg": "#18182a", "hover-bg-2": "#14142a",
    "hi-bg": "#0d1f0d", "hi-fg": "#6ac86a", "hi-bd": "#1e3a1e",
    "md-bg": "#1a1a0a", "md-fg": "#c8c840", "md-bd": "#2e2e10",
    "lo-bg": "#1f0d0d", "lo-fg": "#c86060", "lo-bd": "#3a1a1a",
    "vs-bg": "#0a180a", "vs-fg": "#5aaa5a", "vs-bd": "#1a2e1a",
    "vu-bg": "#18180a", "vu-fg": "#aaaa30", "vu-bd": "#28280e",
    "vx-bg": "#180a0a", "vx-fg": "#aa4040", "vx-bd": "#2e1010",
    "t-ok": "#6ab06a", "t-warn": "#b0b040", "t-bad": "#b05050", "done": "#7ab87a",
    "strip-bd": "#1e2e1e", "strip-accent": "#4a7a4a",
    "bar-ok": "#5aaa5a", "bar-warn": "#aaaa30", "bar-bad": "#aa4040",
    "alert-bd": "#2a1a1a", "alert-fg": "#cc8888", "amber": "#d9a441",
    "body-weight": "300", "input-frame": "#0c0c0e",
}
LIGHT_PALETTE = {
    "bg": "#f7f7f5", "surface": "#ffffff", "surface-2": "#ffffff",
    "border": "#e4e4ea", "border-strong": "#cfcfdb",
    "text-strong": "#0b0b10", "text": "#17171f", "text-soft": "#262636",
    "muted": "#3d3d52", "dim": "#4f4f66", "placeholder": "#74748a",
    "accent": "#4b4bb8", "accent-border": "#9a9ad6", "exec-accent": "#7d7dcc",
    "hover-bg": "#eeeefa", "hover-bg-2": "#eeeefa",
    "hi-bg": "#e7f4ea", "hi-fg": "#1d6b32", "hi-bd": "#b9dcc2",
    "md-bg": "#fbf3d6", "md-fg": "#7a5a00", "md-bd": "#e8d48a",
    "lo-bg": "#fbe9e9", "lo-fg": "#a32727", "lo-bd": "#ecbcbc",
    "vs-bg": "#e7f4ea", "vs-fg": "#1d6b32", "vs-bd": "#b9dcc2",
    "vu-bg": "#fbf3d6", "vu-fg": "#7a5a00", "vu-bd": "#e8d48a",
    "vx-bg": "#fbe9e9", "vx-fg": "#a32727", "vx-bd": "#ecbcbc",
    "t-ok": "#1d7a36", "t-warn": "#8a6a00", "t-bad": "#b02a2a", "done": "#1d7a36",
    "strip-bd": "#cfe5d5", "strip-accent": "#2f8a48",
    "bar-ok": "#3f9a55", "bar-warn": "#c9a227", "bar-bad": "#c0443f",
    "alert-bd": "#ecd2d2", "alert-fg": "#8f2a2a", "amber": "#9a6400",
    "body-weight": "400",  # thin 300 text looks faint on a white background
    "input-frame": "#cfcfdb",  # white text boxes need a visible edge on the off-white page
}

# The choice is kept in the page address (?theme=dark), so it survives a refresh.
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = st.query_params.get("theme") == "dark"
DARK = st.session_state.dark_mode
_palette = DARK_PALETTE if DARK else LIGHT_PALETTE
st.markdown(
    "<style>:root { " + " ".join(f"--{k}: {v};" for k, v in _palette.items())
    + f" color-scheme: {'dark' if DARK else 'light'}; }}</style>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* @import must stay the first rule: browsers ignore it after any other rule. */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }

    body, .stApp { background-color: var(--bg); color: var(--text); }

    #MainMenu, footer, header { visibility: hidden; }
    /* Newer Streamlit puts the button that reopens the sidebar in the hidden header. */
    [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapsedControl"] button { visibility: visible !important; }
    .block-container { padding-top: 2.5rem; padding-bottom: 4rem; max-width: 860px; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: var(--surface); border-right: 1px solid var(--border); }
    [data-testid="stSidebar"] .block-container { padding-top: 2rem; max-width: 100%; }

    .if-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem; font-weight: 500; letter-spacing: 0.12em;
        color: var(--muted); text-transform: uppercase; margin-bottom: 0.75rem;
    }
    .if-wordmark {
        font-size: 1.1rem; font-weight: 600; letter-spacing: 0.18em;
        color: var(--text-strong); text-transform: uppercase; font-family: 'Inter', sans-serif; margin-bottom: 0.1rem;
    }
    .if-tagline {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        letter-spacing: 0.1em; color: var(--dim); text-transform: uppercase; margin-bottom: 1.8rem;
    }

    /* Sidebar pipeline stages */
    .pipe-stage {
        display: flex; align-items: center; gap: 0.75rem; padding: 0.4rem 0;
        font-size: 0.9rem; color: var(--text); font-family: 'Inter', sans-serif; font-weight: 400;
    }
    .pipe-stage .stage-num {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        color: var(--dim); min-width: 20px;
    }
    .pipe-stage .stage-dot { font-size: 0.72rem; color: var(--dim); }

    .sidebar-rule { border: none; border-top: 1px solid var(--border); margin: 1.2rem 0; }

    .sidebar-version {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        color: var(--dim); letter-spacing: 0.1em; text-transform: uppercase; margin-top: 2rem;
    }

    /* Page header */
    .if-header { margin-bottom: 3rem; padding-bottom: 2rem; border-bottom: 1px solid var(--border); }
    .if-header-mark { font-size: 0.9rem; color: var(--accent); margin-bottom: 0.5rem; display: block; }
    .if-descriptor {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        color: var(--dim); letter-spacing: 0.08em; margin-top: 0.6rem;
    }

    /* Input workspace */
    .workspace-label {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        letter-spacing: 0.14em; color: var(--muted); text-transform: uppercase; margin-bottom: 0.4rem;
    }
    .workspace-instruction { font-size: 1.0rem; color: var(--text-soft); margin-bottom: 1.2rem; font-weight: var(--body-weight); }

    [data-testid="stTextInput"] input {
        background-color: var(--surface-2) !important; border: 1px solid var(--border-strong) !important;
        border-radius: 4px !important; color: var(--text-strong) !important;
        font-size: 1.05rem !important; padding: 0.9rem 1rem !important; font-family: 'Inter', sans-serif !important;
    }
    [data-testid="stTextInput"] input:focus { border-color: var(--accent) !important; box-shadow: none !important; }
    /* Streamlit draws the visible box around the input; keep it in the palette unless focused. */
    [data-testid="stTextInputRootElement"]:not(:focus-within) {
        border-color: var(--input-frame) !important; background-color: var(--bg) !important;
    }
    [data-testid="stTextInput"] input::placeholder { color: var(--placeholder) !important; }
    [data-testid="stTextInput"] label { display: none !important; }

    [data-testid="stSelectbox"] > div > div {
        background-color: var(--surface-2) !important; border: 1px solid var(--border-strong) !important;
        border-radius: 4px !important; color: var(--text) !important; font-size: 0.9rem !important;
    }
    [data-testid="stSelectbox"] label {
        font-family: 'JetBrains Mono', monospace !important; font-size: 0.72rem !important;
        letter-spacing: 0.1em !important; color: var(--muted) !important; text-transform: uppercase !important;
    }

    /* Run button */
    [data-testid="stButton"] > button {
        background-color: transparent !important; border: 1px solid var(--accent-border) !important;
        border-radius: 3px !important; color: var(--text-soft) !important;
        font-family: 'JetBrains Mono', monospace !important; font-size: 0.75rem !important;
        letter-spacing: 0.1em !important; padding: 0.65rem 1.8rem !important;
        text-transform: uppercase !important; transition: all 0.15s ease !important; font-weight: 500 !important;
    }
    [data-testid="stButton"] > button:hover {
        border-color: var(--accent) !important; color: var(--text-strong) !important; background-color: var(--hover-bg) !important;
    }

    /* Pipeline status */
    .pipeline-status {
        background-color: var(--surface); border: 1px solid var(--border);
        border-radius: 4px; padding: 1.2rem 1.4rem; margin: 1.5rem 0;
    }
    .ps-label {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 0.9rem;
    }
    .ps-stages { display: flex; gap: 2rem; flex-wrap: wrap; }
    .ps-stage {
        display: flex; align-items: center; gap: 0.4rem;
        font-size: 0.82rem; color: var(--dim); font-family: 'Inter', sans-serif;
    }
    .ps-stage.done { color: var(--done); }
    .ps-stage.active { color: var(--text-strong); }
    .ps-stage .ps-dot { font-size: 0.72rem; }

    /* Complete strip */
    .complete-strip {
        background-color: var(--surface); border: 1px solid var(--strip-bd); border-left: 3px solid var(--strip-accent);
        border-radius: 3px; padding: 0.9rem 1.2rem; margin: 1.5rem 0;
        display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;
    }
    .cs-label {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        letter-spacing: 0.14em; color: var(--t-ok); text-transform: uppercase;
    }
    .cs-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--muted); letter-spacing: 0.05em; }

    /* Report header */
    .report-eyebrow {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        letter-spacing: 0.18em; color: var(--dim); text-transform: uppercase; margin-bottom: 0.7rem;
    }
    .report-title {
        font-size: 1.9rem; font-weight: 600; color: var(--text-strong);
        line-height: 1.25; letter-spacing: -0.01em; margin-bottom: 1.2rem; font-family: 'Inter', sans-serif;
    }
    .report-meta-strip { display: flex; gap: 2.5rem; flex-wrap: wrap; margin-bottom: 1.5rem; }
    .rms-item { display: flex; flex-direction: column; gap: 0.15rem; }
    .rms-label {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        letter-spacing: 0.12em; color: var(--dim); text-transform: uppercase;
    }
    .rms-value { font-size: 0.92rem; color: var(--text); font-weight: 400; }

    /* Export */
    .export-label {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
        letter-spacing: 0.14em; color: var(--dim); text-transform: uppercase; margin-bottom: 0.4rem;
    }
    .export-sub { font-size: 0.82rem; color: var(--muted); margin-bottom: 1rem; font-weight: var(--body-weight); }

    [data-testid="stDownloadButton"] > button {
        background-color: transparent !important; border: 1px solid var(--accent-border) !important;
        border-radius: 3px !important; color: var(--text-soft) !important;
        font-family: 'JetBrains Mono', monospace !important; font-size: 0.72rem !important;
        letter-spacing: 0.1em !important; padding: 0.55rem 1.4rem !important;
        text-transform: uppercase !important; transition: all 0.15s ease !important;
    }
    [data-testid="stDownloadButton"] > button:hover {
        border-color: var(--accent) !important; color: var(--text-strong) !important; background-color: var(--hover-bg-2) !important;
    }

    /* Executive summary */
    .exec-summary-block {
        background-color: var(--surface); border: 1px solid var(--border); border-left: 2px solid var(--exec-accent);
        border-radius: 3px; padding: 1.4rem 1.6rem; margin: 1.5rem 0 2rem 0;
    }
    .exec-summary-block .if-eyebrow { margin-bottom: 0.8rem; }
    .exec-summary-body { font-size: 0.95rem; line-height: 1.8; color: var(--text-soft); font-weight: var(--body-weight); max-width: 680px; }

    /* Report sections */
    .section-block { margin: 2.5rem 0; padding-bottom: 2.5rem; border-bottom: 1px solid var(--border); }
    .section-header { display: flex; align-items: baseline; gap: 1rem; margin-bottom: 1rem; }
    .section-num { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--dim); min-width: 24px; }
    .section-title { font-size: 1.0rem; font-weight: 500; color: var(--text-strong); text-transform: uppercase; font-family: 'Inter', sans-serif; }
    .section-body { font-size: 0.92rem; line-height: 1.85; color: var(--text-soft); font-weight: var(--body-weight); max-width: 700px; padding-left: 1.6rem; }
    .section-body p { margin-bottom: 1rem; }

    /* Evidence review */
    .evidence-header { display: flex; align-items: center; gap: 2rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
    .confidence-badge {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; letter-spacing: 0.14em;
        padding: 0.28rem 0.75rem; border-radius: 2px; text-transform: uppercase; font-weight: 500;
    }
    .confidence-high { background-color: var(--hi-bg); color: var(--hi-fg); border: 1px solid var(--hi-bd); }
    .confidence-medium { background-color: var(--md-bg); color: var(--md-fg); border: 1px solid var(--md-bd); }
    .confidence-low { background-color: var(--lo-bg); color: var(--lo-fg); border: 1px solid var(--lo-bd); }

    .verdict-tally { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; letter-spacing: 0.05em; }
    .tally-supported { color: var(--t-ok); }
    .tally-unverifiable { color: var(--t-warn); }
    .tally-unsupported { color: var(--t-bad); }

    .claim-card {
        background-color: var(--surface); border: 1px solid var(--border);
        border-radius: 3px; padding: 1rem 1.2rem; margin-bottom: 0.7rem;
    }
    .claim-verdict-row { display: flex; align-items: center; gap: 0.7rem; margin-bottom: 0.5rem; }
    .verdict-label {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; letter-spacing: 0.12em;
        padding: 0.18rem 0.55rem; border-radius: 2px; text-transform: uppercase; font-weight: 500;
    }
    .vl-supported { background-color: var(--vs-bg); color: var(--vs-fg); border: 1px solid var(--vs-bd); }
    .vl-unverifiable { background-color: var(--vu-bg); color: var(--vu-fg); border: 1px solid var(--vu-bd); }
    .vl-unsupported { background-color: var(--vx-bg); color: var(--vx-fg); border: 1px solid var(--vx-bd); }

    .claim-text { font-size: 0.88rem; color: var(--text-soft); line-height: 1.6; font-weight: var(--body-weight); margin-bottom: 0.5rem; }
    .claim-explanation { font-size: 0.8rem; color: var(--muted); line-height: 1.5; font-style: italic; }

    /* Sources */
    .source-item {
        display: flex; gap: 1rem; padding: 0.75rem 0;
        border-bottom: 1px solid var(--border); align-items: flex-start;
    }
    .source-num { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--dim); min-width: 24px; padding-top: 0.1rem; }
    .source-body { flex: 1; min-width: 0; }
    .source-title { font-size: 0.88rem; color: var(--muted); font-weight: 400; margin-bottom: 0.2rem; text-decoration: none; display: block; }
    .source-title:hover { color: var(--text-strong); }
    .source-domain { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--dim); letter-spacing: 0.04em; }
    .source-score { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--dim); white-space: nowrap; padding-top: 0.1rem; }

    /* Divider */
    .if-rule { border: none; border-top: 1px solid var(--border); margin: 2.5rem 0; }

    .stAlert { background-color: var(--surface) !important; border: 1px solid var(--alert-bd) !important; color: var(--alert-fg) !important; border-radius: 3px !important; }
    
    /* Pending pipeline stage: readable, but quieter than done/active */
    .ps-stages { gap: 0.6rem 1.6rem; }

    /* Sidebar library */
    [data-testid="stSidebar"] [data-testid="stTextInput"] input { font-size: 0.85rem !important; padding: 0.5rem 0.7rem !important; }
    [data-testid="stSidebar"] [data-testid="stButton"] > button { padding: 0.35rem 0.5rem !important; font-size: 0.72rem !important; width: 100% !important; }
    .lib-item { padding: 0.7rem 0 0.3rem 0; border-top: 1px solid var(--border); }
    .lib-title { font-size: 0.85rem; color: var(--text); line-height: 1.35; }
    .lib-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--dim); margin-top: 0.2rem; }

    .guide-block {
        background-color: var(--surface); border: 1px solid var(--border-strong); border-radius: 3px;
        padding: 1rem 1.2rem; margin: 1.2rem 0 0 1.6rem; max-width: 700px;
    }
    .guide-items { color: var(--muted); font-size: 0.82rem; line-height: 1.6; }
    .source-meta { font-size: 0.78rem; color: var(--muted); margin: 0.1rem 0 0.2rem 0; }
    .source-meta a { color: var(--accent); text-decoration: none; }

    /* Paper table */
    .paper-table-wrap { overflow-x: auto; margin-bottom: 0.8rem; }
    .paper-table { border-collapse: collapse; width: 100%; min-width: 760px; font-size: 0.82rem; }
    .paper-table th {
        font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; letter-spacing: 0.1em;
        text-transform: uppercase; text-align: left; color: var(--dim); font-weight: 500;
        padding: 0.6rem 0.7rem; border-bottom: 1px solid var(--border-strong);
    }
    .paper-table td { padding: 0.75rem 0.7rem; border-bottom: 1px solid var(--border); color: var(--text-soft); vertical-align: top; line-height: 1.5; }
    .paper-table td:first-child { min-width: 220px; }
    .paper-table a { color: var(--muted) !important; text-decoration: none !important; }
    .paper-table a:hover { color: var(--text-strong) !important; }
    .paper-meta { font-size: 0.75rem; color: var(--dim); margin-top: 0.25rem; }
    .paper-table .confidence-badge { display: inline-block; margin-top: 0.35rem; padding: 0.1rem 0.45rem; }
    /* "Low" only means the study type ranks low (e.g. a narrative review); keep it neutral, not red. */
    .level-neutral { background-color: var(--surface-2); color: var(--muted); border: 1px solid var(--border-strong); }

    /* Evidence consensus bar */
    .lean-bar { display: flex; height: 8px; border-radius: 2px; overflow: hidden; background: var(--border); margin: 0 0 0.9rem 0; }
    .lean-s { background: var(--bar-ok); } .lean-m { background: var(--bar-warn); } .lean-c { background: var(--bar-bad); }

    /* Form button (Ask) matches the other buttons */
    [data-testid="stFormSubmitButton"] > button {
        background-color: transparent !important; border: 1px solid var(--accent-border) !important;
        border-radius: 3px !important; color: var(--text-soft) !important;
        font-family: 'JetBrains Mono', monospace !important; font-size: 0.75rem !important;
        letter-spacing: 0.1em !important; padding: 0.55rem 1.4rem !important; text-transform: uppercase !important;
    }
    [data-testid="stForm"] { border: none !important; padding: 0 !important; }
    .source-item a.source-title { color: var(--muted) !important; text-decoration: none !important; }
    .source-item a.source-title:hover { color: var(--text-strong) !important; }

    /* Report tabs (the tab bar nested inside the Research tab) stay pinned to the
       top of the page while the report scrolls, so switching view needs no scroll-up. */
    [data-testid="stTabPanel"] [role="tablist"],
    [data-baseweb="tab-panel"] [data-baseweb="tab-list"] {
        position: sticky; top: 0; z-index: 50;
        background-color: var(--bg); padding-top: 0.6rem;
    }
    #report-top { scroll-margin-top: 0.5rem; }
    #report-tabs-top { scroll-margin-top: 0; }

    /* Streamlit's own elements follow the chosen mode (Streamlit's base theme is light,
       set in .streamlit/config.toml, so these rules matter most in dark mode). */
    [data-testid="stMarkdownContainer"], [data-testid="stText"] { color: var(--text); }
    [data-testid="stMarkdownContainer"] :is(h1, h2, h3, h4, h5, h6) { color: var(--text-strong); }
    [data-testid="stMarkdownContainer"] a { color: var(--accent); }
    [data-testid="stMarkdownContainer"] code { background-color: var(--surface-2); color: var(--text); }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
    [data-testid="stRadio"] label p, [data-testid="stCheckbox"] label p { color: var(--text-soft) !important; }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: var(--text) !important; }
    [data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { stroke: var(--muted) !important; color: var(--muted); }
    [data-testid="stTooltipContent"] {
        background-color: var(--surface-2) !important; color: var(--text) !important;
        border: 1px solid var(--border-strong) !important;
    }
    [data-testid="stSpinner"], [data-testid="stSpinner"] * { color: var(--muted) !important; }

    /* Tabs */
    /* The selected tab keeps Streamlit's accent colour (red), as in the original design. */
    [role="tab"] [data-testid="stMarkdownContainer"], [role="tab"] p { color: inherit !important; }
    [role="tab"]:not([aria-selected="true"]) { color: var(--text-strong) !important; }
    [data-baseweb="tab-border"] { background-color: var(--border) !important; }

    /* Selectbox value and its drop-down list */
    [data-testid="stSelectbox"] div[data-baseweb="select"] * { color: var(--text) !important; }
    [data-testid="stSelectbox"] input { color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; }
    [data-testid="stSelectboxVirtualDropdown"] {
        background-color: var(--surface-2) !important; border: 1px solid var(--border-strong) !important;
    }
    [data-testid="stSelectboxVirtualDropdown"] [role="option"] { color: var(--text) !important; }
    [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
    [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] { background-color: var(--hover-bg) !important; }
    [data-testid="stSelectbox"] svg { fill: var(--muted) !important; }
    [data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
        background-color: var(--surface-2) !important; border: 1px solid var(--border-strong) !important;
    }
    [data-baseweb="popover"] li, [data-baseweb="popover"] [role="option"] { color: var(--text) !important; background-color: transparent; }
    [data-baseweb="popover"] li:hover, [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="popover"] [aria-selected="true"] { background-color: var(--hover-bg) !important; }

    /* Expanders */
    [data-testid="stExpander"] details {
        background-color: var(--surface); border: 1px solid var(--border-strong) !important; border-radius: 4px;
    }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color: var(--text) !important; }
    [data-testid="stExpander"] summary:hover p { color: var(--text-strong) !important; }
    [data-testid="stExpander"] summary svg { fill: var(--muted); color: var(--muted); }

    /* File upload */
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--surface-2) !important; border: 1px dashed var(--border-strong) !important;
    }
    [data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploaderFile"] * { color: var(--muted); }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: transparent !important; border: 1px solid var(--accent-border) !important;
        color: var(--text-soft) !important;
    }

    /* Messages */
    .stAlert p, .stAlert li { color: inherit !important; }
    [data-testid="stSidebarCollapseButton"] svg, [data-testid="stExpandSidebarButton"] svg { color: var(--muted); }

    /* Phones */
    @media (max-width: 640px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.5rem; }
        .if-header { margin-bottom: 1.8rem; padding-bottom: 1.2rem; }
        .report-title { font-size: 1.4rem; }
        .report-meta-strip { gap: 1rem 1.5rem; }
        .section-header { flex-wrap: wrap; gap: 0.5rem; }
        .section-body { padding-left: 0; }
        .guide-block { margin-left: 0; }
        .exec-summary-block { padding: 1rem 1.1rem; }
        .evidence-header { gap: 0.8rem; }
        .source-score { display: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(STUDENT_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="if-wordmark">InsightForge</div>', unsafe_allow_html=True)
    st.markdown('<div class="if-tagline">Research Workspace</div>', unsafe_allow_html=True)

    def _remember_mode():
        if st.session_state.dark_mode:
            st.query_params["theme"] = "dark"
        else:
            st.query_params.pop("theme", None)

    st.toggle("Dark mode", key="dark_mode", on_change=_remember_mode)
    # ── Library: saved reports, kept apart by the name typed here ──────────
    st.markdown('<div class="if-eyebrow">Library</div>', unsafe_allow_html=True)
    library_name = st.text_input(
        "Library name", key="library_name",
        placeholder="Library name, e.g. your roll number",
        help=(
            "Reports are saved automatically when a research run finishes, but only while a name "
            "is typed here. They are kept in research_library.db, a file in the InsightForge folder "
            "on the computer running the app, not online. Type the same name next time to see them "
            "again; capital letters and spaces do not matter. The name is not a password: anyone "
            "using this copy of the app who types the same name can open these reports."
        ),
    )
    if not library.normalise_owner(library_name):
        st.caption("Reports are not saved until you type a name. Use the same name next time to find them.")
    else:
        st.caption(f"New reports are saved automatically to “{library.normalise_owner(library_name)}”.")
        library_search = st.text_input(
            "Search saved reports", key="library_search",
            placeholder="Search saved reports", label_visibility="collapsed",
        )
        saved_reports = library.list_sessions(library_name, library_search)
        if not saved_reports:
            st.caption("No reports match." if library_search.strip() else "No saved reports yet.")
        for row in saved_reports:
            meta = " · ".join(
                str(bit) for bit in (row["created_at"][:10], f'{row["sources_count"]} sources', row["confidence"]) if bit
            )
            st.markdown(
                f'<div class="lib-item"><div class="lib-title">{html.escape(row["title"] or row["query"])}</div>'
                f'<div class="lib-meta">{html.escape(meta)}</div></div>',
                unsafe_allow_html=True,
            )
            col_open, col_delete = st.columns(2)
            if col_open.button("Open", key=f"lib_open_{row['id']}"):
                loaded = library.load_session(library_name, row["id"])
                if loaded:
                    st.session_state["result"] = loaded
                    st.session_state["scroll_to_report"] = True
                    st.session_state.pop("lib_confirm", None)
                    st.session_state.pop("resumed_note", None)
                else:
                    st.error("This report could not be opened.")
            confirming = st.session_state.get("lib_confirm") == row["id"]
            if col_delete.button("Confirm" if confirming else "Delete", key=f"lib_del_{row['id']}"):
                if confirming:
                    library.delete_session(library_name, row["id"])
                    st.session_state.pop("lib_confirm", None)
                else:
                    st.session_state["lib_confirm"] = row["id"]
                st.rerun()
            if confirming:
                st.caption("Press Confirm to delete this report for good.")

    st.markdown('<hr class="sidebar-rule">', unsafe_allow_html=True)
    st.markdown('<div class="if-eyebrow">Pipeline</div>', unsafe_allow_html=True)

    for num, name in [("01","Planner"),("02","Researcher"),("03","Writer"),("04","Fact Checker"),
                      ("05","Consistency"),("06","Consensus"),("07","Paper Table"),("08","Source Mix")]:
        st.markdown(
            f'<div class="pipe-stage"><span class="stage-num">{num}</span>'
            f'<span class="stage-dot">◦</span>{name}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="sidebar-rule">', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-version">v0.11.0</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(["Research", "Paper to PPT", "Claim Check", "Paper Compare"])

# Paper to PPT is filled first so a st.stop() in the Research tab cannot skip it.
with tab2:
    st.markdown('<div class="workspace-label">Paper to PPT</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="workspace-instruction">Upload a research paper and generate a full conference presentation (10-12 slides).</div>',
        unsafe_allow_html=True,
    )

    paper_file = st.file_uploader("Research paper (PDF)", type=["pdf"])
    ppt_mode = "Full Conference PPT"
    ppt_theme = st.radio("Theme", ["Dark", "Light (better for printing)"], horizontal=True)
    ppt_button = st.button("Generate Slides →")

    if ppt_button:
        if paper_file is None:
            st.error("Please upload a PDF first.")
        else:
            st.session_state.pop("ppt", None)
            try:
                with st.spinner("Reading paper and generating slides..."):
                    paper_text, paper_title = extract_paper(PdfReader(paper_file))
                    if not paper_text:
                        raise ValueError("No extractable text found in this PDF (it may be scanned).")

                    outline = BaseAgent("PPT Agent")._run_gemini_chain(
                        schema=SlideOutline,
                        prompt=PPT_OUTLINE_PROMPT,
                        inputs={
                            "paper_text": fit_to_limit(paper_text, PPT_PAPER_CHAR_LIMIT),
                            "mode": ppt_mode,
                            "paper_title": paper_title or "Unknown",
                        },
                    )
                    st.session_state["ppt"] = {
                        "outline": outline,
                        "bytes": PPTGenerator(
                            theme="light" if ppt_theme.startswith("Light") else "dark"
                        ).generate(outline),
                        "flags": unverified_numbers(outline, paper_text),
                    }
            except Exception as exc:
                logger.exception("PPT generation failed.")
                st.error(friendly_error(exc, "Slide generation failed."))

    # Rendered from session_state so the deck survives the rerun a download click causes.
    ppt_result = st.session_state.get("ppt")
    if ppt_result:
        outline, flags = ppt_result["outline"], ppt_result["flags"]
        st.markdown('<hr class="if-rule">', unsafe_allow_html=True)
        st.download_button(
            label="Download PPTX",
            data=ppt_result["bytes"],
            file_name="insightforge_slides.pptx",
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )
        if flags:
            st.caption(
                "⚠ Some numbers could not be found in the paper text (they may be values the model "
                "calculated). Check the marked slides before presenting."
            )

        st.markdown(
            f'<div class="report-title" style="font-size:1.4rem;">{html.escape(outline.presentation_title)}</div>',
            unsafe_allow_html=True,
        )
        for idx, slide in enumerate(outline.slides):
            bullets_html = "".join(f"<p>• {html.escape(b)}</p>" for b in slide.bullets)
            warn_html = (
                f'<p style="color:var(--amber);font-size:0.8rem;">⚠ Not found in paper: '
                f'{html.escape(", ".join(flags[idx]))}</p>'
                if idx in flags
                else ""
            )
            st.markdown(
                f"""<div class="claim-card">
                    <div class="claim-verdict-row">
                        <span class="section-num">{idx + 1:02d}</span>
                        <span class="section-title">{html.escape(slide.title)}</span>
                    </div>
                    <div class="claim-text">{bullets_html}{warn_html}</div>
                </div>""",
                unsafe_allow_html=True,
            )

with tab4:
    MATRIX_LIMIT = 5
    st.markdown('<div class="workspace-label">Paper Compare</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="workspace-instruction">Upload 2 to 5 papers and compare them side by side.</div>',
        unsafe_allow_html=True,
    )
    matrix_files = st.file_uploader(
        "Research papers (PDF)", type=["pdf"], accept_multiple_files=True, key="matrix_files",
    )
    matrix_runs = st.session_state.setdefault("matrix_runs", 0)
    matrix_button = st.button("Compare Papers →", disabled=matrix_runs >= MATRIX_LIMIT)
    st.caption(
        f"{MATRIX_LIMIT - matrix_runs} of {MATRIX_LIMIT} comparisons left this session. Each paper is read from "
        "its first page and the sentences that best match method, data, results and limitations, not its full text."
    )

    if matrix_button:
        if len(matrix_files or []) < 2:
            st.error("Please upload at least 2 PDFs.")
        else:
            if len(matrix_files) > PaperMatrixAgent.MAX_PAPERS:
                st.caption(f"Only the first {PaperMatrixAgent.MAX_PAPERS} papers are compared.")
            st.session_state.pop("matrix", None)
            try:
                with st.spinner("Reading the papers and comparing them..."):
                    readable, skipped = [], []
                    for pdf in matrix_files[: PaperMatrixAgent.MAX_PAPERS]:
                        try:
                            reader = PdfReader(pdf)
                            text, title = extract_paper(reader)
                            year = find_year(reader)
                        except Exception:
                            text, title, year = "", "", None
                        if len(text) < 500:
                            skipped.append(pdf.name)  # scanned or unreadable
                        else:
                            readable.append({"file_name": pdf.name, "title": title, "text": text, "year": year})
                    if len(readable) < 2:
                        raise ValueError(
                            "Fewer than 2 of these PDFs contain readable text (they may be scanned images)."
                        )
                    st.session_state["matrix"] = {
                        "result": PaperMatrixAgent().compare(readable),
                        "skipped": skipped,
                    }
                    st.session_state["matrix_runs"] = matrix_runs + 1
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                logger.exception("Paper comparison failed.")
                st.error(friendly_error(exc, "The papers could not be compared."))

    # Rendered from session_state so the result survives the rerun a download click causes.
    matrix_state = st.session_state.get("matrix")
    if matrix_state:
        matrix = matrix_state["result"]
        if matrix_state["skipped"]:
            st.caption("Skipped (no readable text): " + ", ".join(matrix_state["skipped"]))

        st.markdown('<hr class="if-rule">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="if-eyebrow">Comparison &nbsp;—&nbsp; {len(matrix.rows)} papers</div>',
            unsafe_allow_html=True,
        )
        matrix_rows_html = "".join(
            '<tr>'
            f'<td><b>[{n}]</b> {html.escape(row.title)}'
            f'<div class="paper-meta">{html.escape(row.authors_year)} · {html.escape(row.file_name)}</div></td>'
            f'<td>{html.escape(row.objective)}</td>'
            f'<td>{html.escape(row.method)}</td>'
            f'<td>{html.escape(row.data)}</td>'
            f'<td>{html.escape(row.key_finding)}</td>'
            f'<td>{html.escape(row.limitation)}</td>'
            '</tr>'
            for n, row in enumerate(matrix.rows, start=1)
        )
        st.markdown(
            '<div class="paper-table-wrap"><table class="paper-table" style="min-width:980px;">'
            '<thead><tr><th>Paper</th><th>Objective</th><th>Method</th><th>Data</th>'
            '<th>Key finding</th><th>Limitation</th></tr></thead>'
            f'<tbody>{matrix_rows_html}</tbody></table></div>',
            unsafe_allow_html=True,
        )

        for heading, items in (
            ("Where the papers agree", matrix.agreements),
            ("Where they differ", matrix.differences),
            ("Questions none of them answers", matrix.gaps),
        ):
            if items:
                st.markdown(
                    '<div class="claim-card">'
                    f'<div class="rms-label">{heading}</div>'
                    '<ul class="claim-text" style="padding-left:1.1rem;margin:0.5rem 0 0 0;">'
                    + "".join(f"<li>{html.escape(item)}</li>" for item in items)
                    + '</ul></div>',
                    unsafe_allow_html=True,
                )

        st.download_button(
            label="Download comparison (Excel)",
            data=to_xlsx(
                "Paper comparison",
                ["Paper", "File", "Authors / year", "Objective", "Method", "Data", "Key finding", "Limitation"],
                [[row.title, row.file_name, row.authors_year, row.objective,
                  row.method, row.data, row.key_finding, row.limitation] for row in matrix.rows],
                widths=[40, 24, 20, 40, 40, 32, 50, 45],
            ),
            file_name="insightforge_paper_comparison.xlsx",
            mime=XLSX_MIME,
        )

with tab3:
    CLAIM_LIMIT = 10
    st.markdown('<div class="workspace-label">Claim Check</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="workspace-instruction">Type a claim and see how published papers treat it.</div>',
        unsafe_allow_html=True,
    )
    claim_checks = st.session_state.setdefault("claim_checks", [])

    with st.form("claim_form", clear_on_submit=True):
        claim_text = st.text_input(
            "Claim", key="claim_text", label_visibility="collapsed",
            placeholder="e.g. Microplastics have been detected in human blood",
        )
        claim_asked = st.form_submit_button("Check Claim →", disabled=len(claim_checks) >= CLAIM_LIMIT)

    if claim_asked and claim_text.strip():
        claim_text = " ".join(claim_text.split())
        if any(c.claim.lower() == claim_text.lower() for c in claim_checks):
            st.caption("You already checked this claim. The result is below.")
        else:
            try:
                with st.spinner("Searching papers and reading their abstracts..."):
                    claim_checks.append(ClaimCheckAgent().check(claim_text))
            except Exception as exc:
                logger.exception("Claim check failed.")
                st.error(friendly_error(exc, "The claim could not be checked."))

    st.caption(
        f"{CLAIM_LIMIT - len(claim_checks)} of {CLAIM_LIMIT} checks left this session. Papers come from "
        "OpenAlex and arXiv; each is judged from an excerpt of its abstract, shown under it."
    )

    for check in reversed(claim_checks):
        sided = check.supporting + check.contradicting
        check_css = (
            "confidence-high" if "upport" in check.verdict
            else "confidence-low" if "isputed" in check.verdict
            else "confidence-medium"
        )
        bar_html = "".join(
            f'<span class="{css}" style="width:{100 * n / sided:.1f}%"></span>'
            for css, n in (("lean-s", check.supporting), ("lean-c", check.contradicting))
            if sided and n
        )
        st.markdown(
            '<div class="claim-card">'
            '<div class="rms-label">Claim</div>'
            f'<div class="claim-text" style="font-size:0.95rem;">{html.escape(check.claim)}</div>'
            '<div class="evidence-header" style="margin:0.8rem 0 0.6rem 0;">'
            f'<span class="confidence-badge {check_css}">{html.escape(check.verdict)}</span>'
            '<span class="verdict-tally">'
            f'<span class="tally-supported">{check.supporting} support</span> &nbsp;·&nbsp; '
            f'<span class="tally-unsupported">{check.contradicting} contradict</span> &nbsp;·&nbsp; '
            f'{check.mentioning} mention &nbsp;·&nbsp; {check.considered} papers read'
            '</span>'
            '</div>'
            + (f'<div class="lean-bar">{bar_html}</div>' if bar_html else "")
            + f'<div class="claim-text">{html.escape(check.summary)}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        for paper in check.papers:
            stance_css = {"supports": "vl-supported", "contradicts": "vl-unsupported"}.get(paper.stance, "vl-unverifiable")
            who = ", ".join(paper.authors[:3]) + (" et al." if len(paper.authors) > 3 else "")
            meta = " · ".join(html.escape(str(bit)) for bit in (who, paper.venue, paper.year) if bit)
            st.markdown(
                '<div class="source-item">'
                '<div class="source-body">'
                f'<span class="verdict-label {stance_css}">{html.escape(paper.stance)}</span> &nbsp;'
                f'<a class="source-title" style="display:inline;" href="{html.escape(paper.url)}" target="_blank" '
                f'rel="noopener noreferrer">{html.escape(paper.title)}</a>'
                + (f'<div class="source-meta">{meta}</div>' if meta else "")
                + f'<div class="claim-explanation">{html.escape(paper.excerpt)}</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        st.markdown('<hr class="if-rule">', unsafe_allow_html=True)

with tab1:
    # ---------------------------------------------------------------------------
    # Page header
    # ---------------------------------------------------------------------------

    st.markdown(
        """
        <div class="if-header">
            <span class="if-header-mark">◈</span>
            <div class="if-wordmark" style="font-size:1.4rem;letter-spacing:0.22em;">INSIGHTFORGE</div>
            <div class="if-tagline" style="margin-bottom:0.6rem;">AI RESEARCH WORKSPACE</div>
            <div class="if-descriptor">
                Multi-agent research &nbsp;·&nbsp; Evidence synthesis &nbsp;·&nbsp; Source verification
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------------------------
    # Input workspace
    # ---------------------------------------------------------------------------

    st.markdown('<div class="workspace-label">New Research</div>', unsafe_allow_html=True)
    st.markdown('<div class="workspace-instruction">What would you like to investigate?</div>', unsafe_allow_html=True)

    query = st.text_input("query", placeholder="e.g. The future of quantum computing in drug discovery", label_visibility="collapsed")

    col_audience, col_depth, col_empty = st.columns([1, 1, 1.5])
    def choice_box(label, options):
        # filter_mode=None turns off typing so it behaves as a pure dropdown;
        # older Streamlit versions lack the argument, so fall back to the default.
        try:
            return st.selectbox(label, options=options, index=0, filter_mode=None)
        except TypeError:
            return st.selectbox(label, options=options, index=0)

    with col_audience:
        audience = choice_box("AUDIENCE", ["Auto","Beginner","Student","Developer","Executive"])
    with col_depth:
        depth = choice_box("DEPTH", ["Auto","Basic","Intermediate","Advanced"])
    with col_empty:
        st.markdown("<div style='margin-top:1.9rem;'></div>", unsafe_allow_html=True)
        use_academic = st.toggle(
            "Include academic papers", value=True,
            help="Adds papers from OpenAlex and arXiv to every section. Uses no extra Gemini requests or Tavily searches.",
        )

    audience_override = None if audience == "Auto" else audience
    depth_override    = None if depth == "Auto" else depth

    st.markdown("<div style='margin-top:1rem;'>", unsafe_allow_html=True)
    run_button = st.button("Begin Research →")
    st.markdown("</div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------------------
    # Pipeline status
    # ---------------------------------------------------------------------------

    # Messages and progress come and go inside this one container. If they were separate
    # items above the report, its tabs would move and Streamlit would reset them to Report.
    run_area           = st.container()
    status_placeholder = st.empty()

    PIPELINE_STAGES = [
        ("plan",        "Planning"),
        ("document",    "Research"),
        ("draft",       "Writing"),
        ("fact_check",  "Fact Check"),
        ("consistency", "Consistency"),
        ("consensus",   "Consensus"),
        ("extract",     "Paper Table"),
        ("diversity",   "Source Mix"),
    ]

    def stages_done(state) -> set:
        """Which pipeline stages have produced their output in this state."""
        done = {k for k in ("plan", "document", "draft", "report") if state.get(k) is not None}
        draft, report = state.get("draft"), state.get("report")
        if (draft and draft.fact_check) or (report and report.fact_check):
            done.add("fact_check")
        if report and report.contradiction_report is not None:
            done.add("consistency")
        if report and report.consensus is not None:
            done.add("consensus")
        if report and report.paper_extracts is not None:
            done.add("extract")
        if report and report.source_diversity is not None:
            done.add("diversity")
        return done

    def render_pipeline_status(done: set, active: str | None = None) -> str:
        stage_html = ""
        for key, label in PIPELINE_STAGES:
            if key in done:
                css, dot = "done", "✓"
            elif key == active:
                css, dot = "active", "●"
            else:
                css, dot = "", "○"
            stage_html += f'<div class="ps-stage {css}"><span class="ps-dot">{dot}</span> {label}</div>'

        label_color = "var(--dim)" if active else "var(--t-ok)"
        title       = "Research in Progress" if active else "Research Complete"

        return f"""
        <div class="pipeline-status">
            <div class="ps-label" style="color:{label_color};">{title}</div>
            <div class="ps-stages">{stage_html}</div>
        </div>"""

    # ---------------------------------------------------------------------------
    # Pipeline execution
    # ---------------------------------------------------------------------------

    # The run has its own thread (utils/research_jobs.py); this page only watches
    # it. Clicking anything, switching tabs or losing the connection cannot stop
    # it or start it again.

    @st.fragment(run_every=2)
    def show_running_job(job_id: str) -> None:
        """Progress and the Terminate button. Refreshes itself, not the whole page."""
        running = research_jobs.get(job_id)
        if running is None or not running.running:
            st.rerun()  # ended: draw the whole page again to show the result
        done   = stages_done(running.state)
        active = next((key for key, _ in PIPELINE_STAGES if key not in done), PIPELINE_STAGES[-1][0])
        minutes = running.minutes
        col_info, col_stop = st.columns([2.3, 1.7], vertical_alignment="center")
        # As plain text: a topic may contain characters Markdown would style.
        col_info.text(f"Topic: {running.inputs['query']}")
        col_info.caption(
            ("Started less than a minute ago. " if minutes < 1 else f"Running for {minutes} min. ")
            + "It keeps going if you switch tabs or close this page, as long as the app stays open "
            "and your computer stays awake."
        )
        if col_stop.button("Terminate Research", key="terminate_research", use_container_width=True):
            running.terminate()
            st.rerun()
        # Below the button, so Terminate stays in view on short screens.
        st.markdown(render_pipeline_status(done, active), unsafe_allow_html=True)

    job = current_job()

    with run_area:
        if run_button:
            if job and job.running:
                st.warning(
                    "Research is already in progress, so nothing was restarted. To research something "
                    "else or start again, terminate it first."
                )
            elif not query.strip():
                st.error("Please enter a research topic.")
            else:
                inputs: GraphState = {
                    "query": query.strip(), "audience": audience_override,
                    "depth": depth_override, "use_academic": use_academic,
                }
                try:
                    job = research_jobs.start(inputs, library_name)
                except research_jobs.AlreadyRunning as running:
                    # Most often a second tab of the same app: show the run already going.
                    job = running.job
                    st.session_state.pop("result", None)
                    st.session_state["job_id"] = job.id
                    st.info("This topic was already being researched, so this page now shows that run.")
                else:
                    logger.info(
                        f"Research started: '{query}' audience={audience_override} "
                        f"depth={depth_override} academic={use_academic}"
                    )
                    st.session_state.pop("result", None)
                    st.session_state.pop("run_error", None)
                    st.session_state["job_id"] = job.id

        if job and job.running:
            remember_run(job.id)
            show_running_job(job.id)

        elif job and job.status == research_jobs.DONE and st.session_state.get("shown_job") != job.id:
            st.session_state["shown_job"] = job.id
            st.session_state["scroll_to_report"] = True
            st.session_state["resumed_note"] = job.state.get("resumed_sections") or 0
            # The run saves its own report. This covers a library name typed after it started.
            already_saved = job.library_id is not None
            saved_id = job.save(library_name)
            st.session_state["result"] = {**job.state, "library_id": saved_id}
            if saved_id:
                st.session_state["saved_toast"] = True
            if saved_id and not already_saved:
                st.rerun()  # so the new report shows in the sidebar library
            # A report that could not be saved is flagged next to the report itself.

        elif job and job.status == research_jobs.FAILED and not st.session_state.get("result"):
            if "run_error" not in st.session_state:
                st.session_state["run_error"] = friendly_error(job.error, "The research stopped.")
            st.error(st.session_state["run_error"])
            if checkpoint.load_plan(job.key):
                st.caption(
                    f"Its progress is saved for {RESUME_HOURS} hours. Start the same topic with the same "
                    "settings to continue from there."
                )

        elif job and job.status == research_jobs.TERMINATED and not st.session_state.get("result"):
            has_progress = checkpoint.load_plan(job.key) is not None
            st.info(
                "Research terminated. No new requests will be sent, but one that was already sent may "
                "still count towards your limit."
                + (
                    f" Its progress is saved for {RESUME_HOURS} hours: start the same topic with the same "
                    "settings to continue, or clear the saved progress to start from the beginning."
                    if has_progress else ""
                )
            )
            if has_progress and st.button("Clear Saved Progress", key="clear_progress"):
                if research_jobs.clear_progress(job):
                    st.rerun()
                st.warning("This topic is being researched again, so its progress was not cleared.")

    # Rendered from session state so the report survives reruns
    # (download clicks, widget changes, reconnects after a long run).
    if st.session_state.get("result"):
        final_state = st.session_state["result"]
        report   = final_state["report"]
        document = final_state["document"]
        plan     = final_state["plan"]

        sources_total = len({str(s.url) for sec in document.sections for s in sec.sources})

        if not (job and job.running):  # an opened report can be read while another run is going
            status_placeholder.markdown(
                render_pipeline_status({key for key, _ in PIPELINE_STAGES}),
                unsafe_allow_html=True,
            )

        # A finished run that is not in the library yet: save it once a name is typed,
        # otherwise say plainly that it will be lost when the page closes.
        if final_state.get("library_id") is None:
            if library.normalise_owner(library_name):
                saved_id = library.save_session(
                    library_name, final_state.get("query") or plan.topic,
                    plan, document, final_state["report"],
                )
                if saved_id:
                    st.session_state["result"] = {**final_state, "library_id": saved_id}
                    st.session_state["saved_toast"] = True
                    st.rerun()  # so the report shows in the sidebar library
                st.warning("The report is shown below but could not be saved to your library.")
            else:
                st.info(
                    "This report is not saved. Type a library name in the sidebar to keep it; "
                    "otherwise it is lost when this page is closed."
                )
        if st.session_state.pop("saved_toast", False):
            st.toast(f"Saved to your library “{library.normalise_owner(library_name)}”.")

        resumed_area = st.container()
        if st.session_state.get("resumed_note"):
            resumed_area.caption(
                f"Resumed: {st.session_state['resumed_note']} section(s) were reused from your earlier "
                "attempt at this topic, so their searches and model calls were not repeated."
            )

        # Reports opened from the library were researched on their saved date.
        created = final_state.get("created_at")
        accessed_on = date.fromisoformat(created[:10]) if created else date.today()

        st.markdown(
            f"""<div class="complete-strip">
                <span class="cs-label">Research Complete</span>
                <span class="cs-meta">{sources_total} sources &nbsp;·&nbsp; {len(document.sections)} sections &nbsp;·&nbsp; {plan.depth or "—"} depth</span>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown('<hr class="if-rule">', unsafe_allow_html=True)

        # ── Report header ──────────────────────────────────────────────────────

        confidence_val = report.fact_check.overall_confidence if report.fact_check else "—"

        st.markdown(
            '<div id="report-top"></div><div class="report-eyebrow">Research Report</div>',
            unsafe_allow_html=True,
        )
        # The scroll script is there once and gone on the next click, so it also gets a fixed place.
        scroll_area = st.container()
        if st.session_state.pop("scroll_to_report", False):
            # Streamlit does not move the page when new content appears below, so a
            # finished report was easy to miss. The script runs in a tiny frame and
            # scrolls the page itself to the report's first line.
            with scroll_area:
                run_page_script(
                    "setTimeout(function(){var el=window.parent.document.getElementById('report-top');"
                    "if(el){el.scrollIntoView({behavior:'smooth',block:'start'});}},350);"
                )
        st.markdown(f'<div class="report-title">{report.title}</div>', unsafe_allow_html=True)
        st.markdown(
            f"""<div class="report-meta-strip">
                <div class="rms-item"><span class="rms-label">Audience</span><span class="rms-value">{plan.audience or "—"}</span></div>
                <div class="rms-item"><span class="rms-label">Depth</span><span class="rms-value">{plan.depth or "—"}</span></div>
                <div class="rms-item"><span class="rms-label">Sections</span><span class="rms-value">{len(document.sections)}</span></div>
                <div class="rms-item"><span class="rms-label">Sources</span><span class="rms-value">{sources_total}</span></div>
                <div class="rms-item"><span class="rms-label">Confidence</span><span class="rms-value">{confidence_val}</span></div>
            </div>""",
            unsafe_allow_html=True,
        )

        # ── PDF download only ──────────────────────────────────────────────────

        st.markdown('<div class="export-label">Export Report</div>', unsafe_allow_html=True)
        st.markdown('<div class="export-sub">Download the completed research report.</div>', unsafe_allow_html=True)

        try:
            pdf_exporter = PDFExporter()
            pdf_bytes    = pdf_exporter.export(report, document)
            st.download_button(
                label="Download PDF",
                data=pdf_bytes,
                file_name=f"insightforge_{plan.topic[:40].replace(' ', '_')}.pdf",
                mime="application/pdf",
            )
        except ImportError:
            st.caption("PDF export requires reportlab — run: pip install reportlab")

        st.markdown('<hr class="if-rule">', unsafe_allow_html=True)

        st.markdown('<div id="report-tabs-top"></div>', unsafe_allow_html=True)
        tab_report, tab_evidence, tab_study, tab_papers, tab_sources, tab_map, tab_ask = st.tabs(
            ["Report", "Evidence", "Study", "Papers", "Sources", "Source Map", "Ask"]
        )

        with tab_report:
            # ── Executive summary ──────────────────────────────────────────────────

            st.markdown(
                f"""<div class="exec-summary-block">
                    <div class="if-eyebrow">Executive Summary</div>
                    <div class="exec-summary-body">{report.executive_summary}</div>
                </div>""",
                unsafe_allow_html=True,
            )

            # ── Report sections ────────────────────────────────────────────────────

            for idx, raw in enumerate(re.split(r'\n---\n', report.markdown), start=1):
                raw = raw.strip()
                if not raw:
                    continue
                m = re.match(r'^##\s+(.+)', raw)
                section_title = m.group(1).strip() if m else f"Section {idx}"
                body          = raw[m.end():].strip() if m else raw
                paragraphs    = [p.strip() for p in body.split("\n\n") if p.strip()]
                body_html     = "".join(f"<p>{p}</p>" for p in paragraphs)

                # Per-section confidence badge (hidden when no claims were matched)
                conf_badge_html = ""
                sc = (report.section_confidences or {}).get(section_title)
                if sc and sc.total > 0:
                    sc_css = {"High":"confidence-high","Medium":"confidence-medium","Low":"confidence-low"}.get(sc.confidence_label,"confidence-medium")
                    conf_badge_html = (
                        f'<span class="confidence-badge {sc_css}">'
                        f'{sc.confidence_pct:.0f}% verified</span>'
                    )

                # Student Guide Mode block
                guidance_html = ""
                sg = (report.student_guidance or {}).get(section_title)
                if sg:
                    def _guide_row(label: str, items: list[str]) -> str:
                        return (
                            '<div style="margin-bottom:0.6rem;">'
                            f'<span class="rms-label">{label}</span>'
                            f'<div class="guide-items">{" &nbsp;·&nbsp; ".join(html.escape(i) for i in items)}</div>'
                            '</div>'
                        )
                    guidance_html = (
                        '<div class="guide-block">'
                        '<div class="if-eyebrow" style="margin-bottom:0.8rem;">How to Research Further</div>'
                        + _guide_row("Search terms", sg.search_terms)
                        + _guide_row("Source types", sg.source_types)
                        + _guide_row("Related subtopics", sg.related_subtopics)
                        + '</div>'
                    )

                # Built without blank/whitespace-only lines: Markdown ends an HTML
                # block at a blank line and renders later indented lines as code.
                st.markdown(
                    '<div class="section-block">'
                    '<div class="section-header">'
                    f'<span class="section-num">{idx:02d}</span>'
                    f'<span class="section-title">{section_title}</span>'
                    f'{conf_badge_html}'
                    '</div>'
                    f'<div class="section-body">{body_html}</div>'
                    f'{guidance_html}'
                    '</div>',
                    unsafe_allow_html=True,
                )

        with tab_evidence:
            # ── Evidence consensus ─────────────────────────────────────────────────

            if report.consensus:
                cs       = report.consensus
                relevant = cs.supporting + cs.mixed + cs.contradicting
                cs_css   = (
                    "confidence-high" if "support" in cs.verdict.lower()
                    else "confidence-low" if "opposition" in cs.verdict.lower()
                    else "confidence-medium"
                )
                bar_html = "".join(
                    f'<span class="{css}" style="width:{100 * n / relevant:.1f}%"></span>'
                    for css, n in (("lean-s", cs.supporting), ("lean-m", cs.mixed), ("lean-c", cs.contradicting))
                    if relevant and n
                )
                caveats_html = "".join(f"<li>{html.escape(c)}</li>" for c in cs.caveats)
                st.markdown('<div class="if-eyebrow">Evidence Consensus</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="claim-card">'
                    '<div class="rms-label">Claim the sources were read against</div>'
                    f'<div class="claim-text" style="font-size:0.95rem;">{html.escape(cs.claim)}</div>'
                    '<div class="evidence-header" style="margin:0.8rem 0 0.6rem 0;">'
                    f'<span class="confidence-badge {cs_css}">{html.escape(cs.verdict)}</span>'
                    '<span class="verdict-tally">'
                    f'<span class="tally-supported">{cs.supporting} support</span> &nbsp;·&nbsp; '
                    f'<span class="tally-unverifiable">{cs.mixed} mixed</span> &nbsp;·&nbsp; '
                    f'<span class="tally-unsupported">{cs.contradicting} contradict</span>'
                    '</span>'
                    '</div>'
                    f'<div class="lean-bar">{bar_html}</div>'
                    f'<div class="claim-text">{html.escape(cs.summary)}</div>'
                    + (f'<ul class="claim-explanation" style="font-style:normal;padding-left:1.1rem;">{caveats_html}</ul>' if caveats_html else "")
                    + f'<div class="claim-explanation">{relevant} of the {cs.considered} sources read addressed this claim '
                    '(judged from short excerpts). It shows how these sources lean; it is not a systematic review.</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                if cs.sources:
                    with st.expander("Which sources lean which way"):
                        for item in cs.sources:
                            st.markdown(
                                f'<div class="source-meta"><b>{html.escape(item.stance)}</b> &nbsp;·&nbsp; '
                                f'<a href="{html.escape(item.url)}" target="_blank" rel="noopener noreferrer">{html.escape(item.title)}</a></div>',
                                unsafe_allow_html=True,
                            )
                st.markdown('<hr class="if-rule">', unsafe_allow_html=True)

            # ── Evidence review ────────────────────────────────────────────────────

            if report.fact_check:
                st.markdown('<div class="if-eyebrow">Evidence Review</div>', unsafe_allow_html=True)

                conf     = report.fact_check.overall_confidence
                conf_css = {"High":"confidence-high","Medium":"confidence-medium","Low":"confidence-low"}.get(conf,"confidence-medium")
                results  = report.fact_check.results
                n_sup    = sum(1 for r in results if r.verdict == "SUPPORTED")
                n_unv    = sum(1 for r in results if r.verdict == "UNVERIFIABLE")
                n_uns    = sum(1 for r in results if r.verdict == "UNSUPPORTED")

                st.markdown(
                    f"""<div class="evidence-header">
                        <span class="confidence-badge {conf_css}">{conf} Confidence</span>
                        <span class="verdict-tally">
                            <span class="tally-supported">{n_sup} Supported</span> &nbsp;·&nbsp;
                            <span class="tally-unverifiable">{n_unv} Unverifiable</span> &nbsp;·&nbsp;
                            <span class="tally-unsupported">{n_uns} Unsupported</span>
                        </span>
                    </div>""",
                    unsafe_allow_html=True,
                )

                if conf == "Unclear":
                    st.caption("Too few of the report's sentences could be checked to give a confidence level.")
                if report.fact_check.left_out:
                    st.caption(
                        f"{report.fact_check.left_out} claim(s) the checker returned were not in this report, "
                        "so they were left out of the results and the confidence level."
                    )

                vdict = {"SUPPORTED":"vl-supported","UNVERIFIABLE":"vl-unverifiable","UNSUPPORTED":"vl-unsupported"}
                for fc in results:
                    st.markdown(
                        f"""<div class="claim-card">
                            <div class="claim-verdict-row">
                                <span class="verdict-label {vdict.get(fc.verdict,'vl-unverifiable')}">{fc.verdict}</span>
                            </div>
                            <div class="claim-text">{html.escape(fc.claim)}</div>
                            <div class="claim-explanation">{html.escape(fc.explanation)}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )

                st.markdown('<hr class="if-rule">', unsafe_allow_html=True)

            # ── Consistency check ──────────────────────────────────────────────────

            if report.contradiction_report:
                cr      = report.contradiction_report
                cr_css  = {"High":"confidence-high","Medium":"confidence-medium","Low":"confidence-low"}.get(cr.consistency_score,"confidence-medium")

                st.markdown('<div class="if-eyebrow">Consistency Check</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""<div class="evidence-header">
                        <span class="confidence-badge {cr_css}">{cr.consistency_score} Consistency</span>
                        <span class="verdict-tally">{len(cr.contradictions)} contradiction(s) found</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

                if not cr.contradictions:
                    st.markdown(
                        '<div class="claim-card"><div class="tally-supported" style="font-size:0.85rem;">'
                        'No contradictions detected across sections.</div></div>',
                        unsafe_allow_html=True,
                    )
                for c in cr.contradictions:
                    st.markdown(
                        f"""<div class="claim-card">
                            <div style="display:flex;gap:1.5rem;flex-wrap:wrap;">
                                <div style="flex:1;min-width:240px;">
                                    <div class="rms-label">{html.escape(c.section_a)}</div>
                                    <div class="claim-text">{html.escape(c.claim_a)}</div>
                                </div>
                                <div style="flex:1;min-width:240px;">
                                    <div class="rms-label">{html.escape(c.section_b)}</div>
                                    <div class="claim-text">{html.escape(c.claim_b)}</div>
                                </div>
                            </div>
                            <div class="claim-explanation">{html.escape(c.explanation)}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )


            if not report.fact_check and not report.contradiction_report and not report.consensus:
                st.caption("No evidence review is available for this report.")

        # ── Study: built on request, so a research run does not pay for it ─────

        with tab_study:
            kit = report.study_kit
            if kit and (kit.misconceptions or kit.flashcards or kit.quiz):
                render_study_kit(report, document)
            else:
                st.markdown(
                    '<div class="export-sub">Turn this report into study material: points that are easy to get '
                    'wrong, a flashcard deck and a 6-question quiz. It takes two model requests, so it is '
                    'built only when you ask for it.</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Build Study Kit →", key="build_study_kit"):
                    try:
                        with st.spinner("Writing the flashcards, the quiz and the points to watch..."):
                            updated = StudyAgent().run(report=report, document=document).data
                        built = updated.study_kit
                        if built.misconceptions or built.flashcards or built.quiz:
                            final_state["report"] = updated
                            library.update_report(library_name, final_state.get("library_id"), updated)
                            st.rerun()
                        else:
                            st.error("The study kit could not be built just now. Please try again in a minute.")
                    except Exception as exc:
                        logger.exception("Study kit failed.")
                        st.error(friendly_error(exc, "The study kit could not be built."))

        # ── Papers: study details of every paper the run collected ────────────

        with tab_papers:
            extracted = report.paper_extracts.papers if report.paper_extracts else []
            if not extracted:
                st.caption(
                    "No paper table for this report. It is built when a run collects at least two "
                    "academic papers (turn on \"Include academic papers\")."
                )
            else:
                st.markdown(
                    f'<div class="if-eyebrow">Paper Table &nbsp;—&nbsp; {len(extracted)} papers</div>',
                    unsafe_allow_html=True,
                )
                rows_html = ""
                for paper in extracted:
                    who = ", ".join(paper.authors[:2]) + (" et al." if len(paper.authors) > 2 else "")
                    meta = " · ".join(html.escape(str(bit)) for bit in (who, paper.venue, paper.year) if bit)
                    level_css = {"High": "confidence-high", "Moderate": "confidence-medium"}.get(paper.evidence_level, "level-neutral")
                    rows_html += (
                        '<tr>'
                        f'<td><a href="{html.escape(paper.url)}" target="_blank" rel="noopener noreferrer">{html.escape(paper.title)}</a>'
                        f'<div class="paper-meta">{meta}</div></td>'
                        f'<td>{html.escape(paper.study_design)}<br>'
                        f'<span class="confidence-badge {level_css}">{html.escape(paper.evidence_level)}</span></td>'
                        f'<td>{html.escape(paper.sample_size)}</td>'
                        f'<td>{html.escape(paper.key_finding)}</td>'
                        f'<td>{html.escape(paper.limitation)}</td>'
                        '</tr>'
                    )
                st.markdown(
                    '<div class="paper-table-wrap"><table class="paper-table">'
                    '<thead><tr><th>Paper</th><th>Design / level</th><th>Sample</th><th>Key finding</th><th>Limitation</th></tr></thead>'
                    f'<tbody>{rows_html}</tbody></table></div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Design, sample, finding and limitation were read from each abstract by the model. "
                    "The level is a rule of thumb from the study type only, not a quality review."
                )
                st.download_button(
                    label="Download table (Excel)",
                    data=to_xlsx(
                        "Paper table",
                        ["Title", "Authors", "Year", "Venue", "Study design", "Evidence level",
                         "Sample size", "Key finding", "Limitation", "URL"],
                        [[paper.title, "; ".join(paper.authors), paper.year or "", paper.venue or "",
                          paper.study_design, paper.evidence_level, paper.sample_size,
                          paper.key_finding, paper.limitation, paper.url] for paper in extracted],
                        widths=[45, 30, 8, 25, 22, 14, 18, 50, 45, 40],
                        link_column="URL",
                    ),
                    file_name="insightforge_paper_table.xlsx",
                    mime=XLSX_MIME,
                )

        # ── Sources ────────────────────────────────────────────────────────────

        with tab_sources:
            st.markdown(f'<div class="if-eyebrow">Sources &nbsp;—&nbsp; {sources_total} retrieved</div>', unsafe_allow_html=True)

            if report.source_diversity:
                sd     = report.source_diversity
                sd_css = {"High":"confidence-high","Medium":"confidence-medium","Low":"confidence-low"}.get(sd.diversity_score,"confidence-medium")
                st.markdown(
                    f"""<div class="evidence-header">
                        <span class="confidence-badge {sd_css}">{sd.diversity_score} Diversity</span>
                        <span class="verdict-tally">
                            Academic: {sd.academic} &nbsp;·&nbsp; News: {sd.news} &nbsp;·&nbsp;
                            Industry: {sd.industry} &nbsp;·&nbsp; Gov/Edu: {sd.government} &nbsp;·&nbsp;
                            Other: {sd.other}
                        </span>
                        <span class="verdict-tally">Dominant: {sd.dominant_type}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

            render_cite_summary(document)
            with st.expander("Reading path: these sources in the order to read them"):
                render_reading_path(report, document)

            file_stem = "insightforge_" + (re.sub(r"[^A-Za-z0-9]+", "_", plan.topic)[:40].strip("_") or "report")
            st.download_button(
                label="Download references (Word, APA style)",
                data=export_references_docx(document, plan.topic, accessed_on),
                file_name=f"{file_stem}_references.docx",
                mime=DOCX_MIME,
            )

            retracted = {str(s.url): s for section in document.sections for s in section.retracted}
            if retracted:
                st.warning(
                    f"{len(retracted)} retracted source(s) were found and left out of this report. Do not "
                    "cite them. Papers can be retracted later, so check important ones again before you submit."
                )
                for url, source in retracted.items():
                    st.markdown(
                        '<div class="source-meta"><b>Retracted</b> &nbsp;·&nbsp; '
                        f'<a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">'
                        f'{html.escape(source.title or url)}</a></div>',
                        unsafe_allow_html=True,
                    )

            seen: set = set()
            idx = 1
            for section in document.sections:
                for source in section.sources:
                    key = str(source.url)
                    if key in seen:
                        continue
                    seen.add(key)
                    host   = urlparse(key).hostname or key
                    domain = host[4:] if host.startswith("www.") else host

                    # Papers carry real bibliographic details; web pages do not.
                    meta_bits = []
                    if source.authors:
                        meta_bits.append(html.escape(", ".join(source.authors[:3]) + (" et al." if len(source.authors) > 3 else "")))
                    meta_bits += [html.escape(str(bit)) for bit in (source.venue, source.year) if bit]
                    if source.pdf_url:
                        meta_bits.append(f'<a href="{html.escape(source.pdf_url)}" target="_blank" rel="noopener noreferrer">Free PDF</a>')
                    meta_html = f'<div class="source-meta">{" · ".join(meta_bits)}</div>' if meta_bits else ""

                    if source.cited_by is not None:
                        side_html = f'<span class="source-score">cited by {source.cited_by}</span>'
                    elif source.score is not None:
                        side_html = f'<span class="source-score">{source.score:.2f}</span>'
                    else:
                        side_html = ""

                    cred = assess_source(source)

                    st.markdown(
                        '<div class="source-item">'
                        f'<span class="source-num">{idx:02d}</span>'
                        '<div class="source-body">'
                        f'<a class="source-title" href="{html.escape(key)}" target="_blank" rel="noopener noreferrer">{html.escape(source.title)}</a>'
                        f'{meta_html}'
                        f'<div class="source-domain">{html.escape(domain)}</div>'
                        f'<div style="margin-top:0.35rem;">{cite_badge_html(cred)}</div>'
                        f'{cite_reason_html(cred)}'
                        '</div>'
                        f'{side_html}'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    idx += 1

        # ── Source map ─────────────────────────────────────────────────────────

        with tab_map:
            st.markdown(
                '<div class="export-sub">Each section is linked to the sources it used. '
                'An arrow between two papers means one cites the other.</div>',
                unsafe_allow_html=True,
            )
            try:
                graph_html = generate_knowledge_graph_html(document, classify=classify_source, dark=DARK)
                # st.iframe replaces components.html in newer Streamlit versions.
                if hasattr(st, "iframe"):
                    st.iframe(graph_html, height=600)
                else:
                    components.html(graph_html, height=600)
            except Exception:
                logger.exception("Source map could not be built.")
                st.caption("The source map could not be built for this report.")

        # ── Ask: follow-up questions answered from this report only ───────────

        with tab_ask:
            QA_LIMIT = 10
            qa_key = f"{report.title}|{len(report.markdown)}"
            qa = st.session_state.get("qa")
            if not qa or qa["key"] != qa_key:
                qa = st.session_state["qa"] = {"key": qa_key, "turns": []}

            st.markdown(
                '<div class="export-sub">Ask about this report. Answers come only from the report and its '
                'sources; numbers in square brackets are the source numbers from the Sources tab.</div>',
                unsafe_allow_html=True,
            )
            with st.form("qa_form", clear_on_submit=True):
                question = st.text_input(
                    "Question", key="qa_question",
                    placeholder="e.g. What is the strongest evidence in this report?",
                    label_visibility="collapsed",
                )
                asked = st.form_submit_button("Ask →", disabled=len(qa["turns"]) >= QA_LIMIT)

            if asked and question.strip():
                question = question.strip()
                if any(turn["question"].lower() == question.lower() for turn in qa["turns"]):
                    st.caption("You already asked this. The answer is below.")
                else:
                    try:
                        with st.spinner("Reading the report and its sources..."):
                            result = QAAgent().answer(question, report, document, qa["turns"])
                        qa["turns"].append({"question": question, **result})
                    except Exception as exc:
                        logger.exception("Follow-up question failed.")
                        st.error(friendly_error(exc, "The question could not be answered."))

            st.caption(f"{QA_LIMIT - len(qa['turns'])} of {QA_LIMIT} questions left for this report.")

            numbered_sources = unique_sources(document)
            for turn in reversed(qa["turns"]):
                cited_html = " &nbsp;·&nbsp; ".join(
                    f'[{n}] <a href="{html.escape(str(numbered_sources[n - 1].url))}" target="_blank" '
                    f'rel="noopener noreferrer">{html.escape(numbered_sources[n - 1].title[:70])}</a>'
                    for n in turn["sources"] if 1 <= n <= len(numbered_sources)
                )
                note_html = "" if turn["covered"] else (
                    '<div class="claim-verdict-row"><span class="verdict-label vl-unverifiable">'
                    'Not covered by this report</span></div>'
                )
                st.markdown(
                    '<div class="claim-card">'
                    f'<div class="rms-label">{html.escape(turn["question"])}</div>'
                    f'{note_html}'
                    f'<div class="claim-text" style="margin-top:0.4rem;">{html.escape(turn["answer"])}</div>'
                    + (f'<div class="source-meta">{cited_html}</div>' if cited_html else "")
                    + '</div>',
                    unsafe_allow_html=True,
                )


        # The tab bar stays pinned while a view scrolls. When another view is chosen
        # from deep inside one, bring the page back to the top of the tabs so the new
        # view starts at its beginning instead of somewhere in the middle.
        run_page_script(
            "(function(){var d=window.parent.document;"
            "d.querySelectorAll('[data-testid=stTabPanel] [role=tablist] [role=tab]').forEach(function(tab){"
            "if(tab.dataset.ifScroll){return;}tab.dataset.ifScroll='1';"
            "tab.addEventListener('click',function(){setTimeout(function(){"
            "var a=d.getElementById('report-tabs-top');"
            "if(a&&a.getBoundingClientRect().top<0){a.scrollIntoView({block:'start'});}},80);});});})();"
        )
