# InsightForge

A multi-agent AI research assistant. It takes a topic, searches the web and the scholarly literature, writes a structured report, and then checks its own work: every claim, section and source can be inspected.

Version 0.11.0. Runs on free tiers: Google Gemini for the language model, Tavily for web search, OpenAlex and arXiv for papers.

---

## What it does

| Tab | What you get |
|---|---|
| **Research** | A report on any topic, with fact-check, consensus, paper table, sources, source map and follow-up questions |
| **Paper to PPT** | A 10-12 slide deck from an uploaded paper, with numbers checked against the paper |
| **Claim Check** | How published papers treat a claim you type: supporting, contradicting or mentioning |
| **Paper Compare** | A side-by-side table of 2-5 uploaded papers, plus agreements, differences and open questions |

A finished research report has these views:

| View | Contents |
|---|---|
| Report | Executive summary and sections, each with a "% verified" badge; for the Student audience, plainer wording that explains key terms, follows the chosen depth and has a "How to Research Further" block per section |
| Evidence | Evidence consensus, fact-check of key claims, and contradictions between sections |
| Study | Built on request: points that are easy to get wrong (each answered from numbered sources), a flashcard deck (TSV export for Anki or Quizlet) and a 6-question quiz |
| Papers | Study design, sample size, key finding and limitation of each collected paper (Excel download) |
| Sources | Source mix by type, a "Can I cite this?" badge with a reason on every source, a reading path from introductions to original studies, the full source list, and a reference list to download as a Word file in APA 7th style |
| Source Map | Interactive graph of sections and sources, with arrows where one paper cites another |
| Ask | Follow-up questions answered only from the report and its sources |

Reports can be saved to a local library (sidebar) and exported as PDF.

The app opens in a light theme. The **Dark mode** switch in the sidebar turns on the original dark theme; the choice is kept in the page address (`?theme=dark`), so it survives a refresh. Colours for both are set in `app.py` (`LIGHT_PALETTE`, `DARK_PALETTE`), and `.streamlit/config.toml` sets Streamlit's own widgets to light.

---

## Pipeline

```
Query
  │
  ▼
Planner         → plan: topic, audience, depth, keywords, sections
Researcher      → per section: search queries, web pages, up to 3 papers, summary;
                  then retracted papers are left out
Writer          → section text, title, executive summary, student guidance
Fact Checker    → verdict per sentence quoted from the report; overall and per-section confidence
Contradiction   → conflicts between sections
Consensus       → how the sources lean on the central claim
Extractor       → paper table
Source mix      → sources counted by type (no LLM)
  │
  ▼
Report → UI, PDF, library
```

The last four steps are optional extras: if one fails it is skipped and the report is still delivered.

Agents exchange typed Pydantic models only. Wherever a number or label can be computed in code (counts, confidence labels, verdicts, source types), it is, and the model is not asked for it.

---

## Quota use

Gemini requests per research run: **3 × sections + 7** (28 for a 7-section report), in any audience mode. One more is used for each section that has to be summarised again because it was written from a retracted paper, which should be rare. Retries after errors also count.

| Limit (free tier, as shown in AI Studio for this project in November 2026) | Value | Effect |
|---|---|---|
| Gemini requests per day | 500 | about 17 seven-section runs a day |
| Gemini requests per minute | 15 | the app paces itself to 14 |
| Gemini tokens per minute | 250K | not a constraint; a run is roughly 95k tokens in total (estimated at full source limits) |
| Tavily credits per month | 1,000 | about 35 seven-section runs a month (about 4 searches per section) |
| OpenAlex credits per day, without a key | 1,000 | a seven-section run uses about 70 for paper searches and 1 to 6 for the retraction check, so about 13 runs a day. After that, reports still run, but their papers come from arXiv only and new retractions are found only by title. A free key raises the limit 10 times. |

Check your own limits at https://aistudio.google.com/rate-limit. Each Ask question, claim check and paper comparison is one further Gemini request, and building a study kit is two. arXiv needs no key, and OpenAlex works without one.

How prompts are kept small:

- **Relevant passages only.** For Ask, Consensus, the paper table, Claim Check and Paper Compare, code ranks the text (BM25) and sends only the best-matching excerpts.
- **One call where one will do.** Student guidance, the paper table and the consensus each cover the whole report in a single request.
- **Limits on button features.** 10 questions per report, 10 claim checks and 5 comparisons per session; repeated questions are not sent again.

---

## Reliability

- **Background runs**: each run has its own thread (`utils/research_jobs.py`), and the page only watches it. Clicking, switching tabs, reloading or losing the connection does not stop or restart a run. A cookie links the browser to its run. The run still ends if the app is closed, and pauses while the computer sleeps. Closing the page does not end it, so it keeps using quota until it finishes or is terminated.
- **One run at a time**: pressing Begin Research during a run shows a message and starts nothing. **Terminate Research** stops it: no new requests are sent, and the answer to one already sent is thrown away (it still counts). Progress is kept, so the same topic can continue, or it can be cleared to start again. Pressing Begin Research in a tab opened before the run started shows that run, if the topic and settings are the same. A different topic would start a second run.
- **Daily limit**: when Gemini's daily limit is used up, the run stops at once with a message saying when it resets, instead of retrying for minutes. Finished sections are kept.
- **Parallel downloads**: a section's web searches and page downloads run up to `PARALLEL_DOWNLOADS` (5) at a time, keeping their order, so the same sources are chosen. In one timing of two sections on the same searches, this took 12 s instead of 45 s for one, but 22.5 s instead of 24.7 s for the other, where one slow site set the pace.
- **Request pacer**: no more than `GEMINI_REQUESTS_PER_MINUTE` calls in any 60 seconds.
- **Retries**: temporary Gemini errors (503, 429, 500, timeouts) are retried with waits of 15, 30, 60 and 90 seconds.
- **Resume**: a run saves its plan and each finished research section in `.cache/research/`. Running the same topic, audience, depth and academic setting again within `RESUME_HOURS` (6) continues from where it failed. The saved progress is deleted when a run finishes.
- **Claims come from the report**: the fact-checker must quote the report, and code looks for each quote. The claim shown is the report's own sentence. Quotes that are not in the report are left out of every score, SUPPORTED needs a named source, and no confidence level is given for fewer than five claims.
- **Retracted papers**: OpenAlex is checked by DOI, PubMed and PMC number, and titles are checked too. Retracted papers are listed separately and never used as evidence.
- **Query fallback**: if the query-writing call fails twice, plain queries are built from the topic, section title and keywords.

---

## Folder structure

```
InsightForge/
├── app.py                    # Streamlit UI
├── student_ui.py             # Views for the study kit, reading path and cite badge
├── agents/
│   ├── base_agent.py         # Shared Gemini call, retries, request pacer
│   ├── planner.py
│   ├── researcher.py         # Web + paper research per section; resume support
│   ├── writer.py             # Sections, metadata, student guidance
│   ├── fact_checker.py       # Claim verdicts and confidence
│   ├── citation.py           # Claim-to-source mapping; off by default (RUN_CITATION_STEP)
│   ├── contradiction.py
│   ├── consensus.py
│   ├── extractor.py          # Paper table
│   ├── qa.py                 # Ask tab
│   ├── study.py              # Study kit (on request)
│   ├── claim_checker.py      # Claim Check tab
│   └── paper_matrix.py       # Paper Compare tab
├── graphs/
│   └── pipeline.py           # LangGraph StateGraph; source-type classifier
├── prompts/                  # One module per agent family
├── schemas/                  # Pydantic models: state, research, report, source, result
├── providers/
│   ├── tavily_provider.py
│   ├── openalex_provider.py
│   └── arxiv_provider.py
├── tools/
│   ├── web_search.py         # Tavily search + relevance and domain filters
│   ├── web_fetch.py          # Page text extraction
│   ├── academic_search.py    # OpenAlex + arXiv → sources with real metadata
│   ├── report_text.py        # Section splitting, source numbering, BM25 ranking, page passages
│   ├── retractions.py        # Finds retracted papers among a report's sources
│   ├── export.py             # PDF report
│   ├── reference_export.py   # Reference list (Word, APA 7th style)
│   ├── table_export.py       # Paper tables as Excel files
│   ├── knowledge_graph.py    # Source Map
│   ├── source_credibility.py # Source-type rules and the "Can I cite this?" badge
│   ├── reading_path.py       # Sources ordered from introductions to original studies
│   ├── pdf_extractor.py      # Clean text from an uploaded paper
│   ├── ppt_generator.py      # Slide deck builder
│   └── ppt_checker.py        # Numbers on slides checked against the paper
├── config/
│   ├── settings.py           # Keys, limits and budgets
│   └── llm.py                # Gemini client (the model is set here only)
├── utils/
│   ├── logger.py
│   ├── library.py            # Saved reports (SQLite)
│   ├── checkpoint.py         # Saved progress of unfinished runs
│   ├── research_jobs.py      # Runs research in the background, one thread per run
│   └── cancel.py             # Stops a terminated run, even while it is waiting
├── tests/
├── requirements.txt
├── .streamlit/config.toml    # Streamlit's base theme (light)
└── .env.example
```

Layering: `Provider → Tool → Agent → Graph → UI`. The UI never calls a provider, and agents never call Tavily directly. Tools and agents take their dependencies through the constructor, so tests can pass mocks.

---

## Setup

```bash
git clone https://github.com/ArnavMenon2004/InsightForge.git
cd InsightForge
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then add your keys
streamlit run app.py
```

| Key | Required | Free tier | Where |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes | see Quota use | https://aistudio.google.com |
| `TAVILY_API_KEY` | Yes | 1,000 credits a month | https://tavily.com |
| `OPENALEX_API_KEY` | No | recommended: without it, paper search runs out after about 13 seven-section runs a day; a free key gives 10 times as much | https://openalex.org/settings/api |

---

## Tests

```bash
pytest tests/
```

The tests mock Gemini and Tavily, so they run without keys or quota. `tests/test_web_search.py` is not a test: it is a small script that makes one real Tavily search when run directly.

---

## Known limits

- The fact-checker is a language model reading the collected sources, so a verdict can be wrong. It checks up to 15 sentences, so mistakes in other sentences are not looked for. In one quick test with three planted mistakes, it chose two of those sentences and marked both UNSUPPORTED. That is not an accuracy measurement.
- At most 1,500 characters are used from each web page: the passages that best match the section. Pages that cannot be read use the search snippet, and papers are used as abstracts.
- Consensus, the paper table, Claim Check and Paper Compare judge from abstracts or selected excerpts, not full texts. They show how those sources lean; they are not systematic reviews.
- A retraction can still be missed if a page has no DOI, PubMed or PMC number, if OpenAlex has not recorded it yet, or if OpenAlex cannot be reached. Saved reports are not checked again. Claim Check drops papers that OpenAlex marks as retracted, but does not do the separate retraction check.
- Paper Compare shows "year not stated" when a PDF does not state its year in a form the code recognises.
- Student-mode wording is easier to read, but simplifying a sentence can sometimes change its meaning.
- Source types, the cite badge, the reading path and the paper table's evidence level are rules of thumb (web domain, title words, study type), not quality ratings.
- In the study kit, each "common belief" is the model's suggestion; only the answer is tied to sources, and the code checks that a cited source exists, not that it supports the statement.
- The library and saved progress are local files. On a hosted deployment they are lost on restart, and the library name separates users without being a password.
- A run takes several minutes and depends on Google's free tier, which can be temporarily unavailable.

---

## Stack

LangGraph · LangChain core · Google Gemini (`gemini-3.1-flash-lite`) · Tavily · OpenAlex · arXiv · Pydantic v2 · Streamlit · reportlab · python-pptx · pypdf · httpx · BeautifulSoup4
