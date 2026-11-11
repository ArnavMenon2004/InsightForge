# InsightForge vs ChatGPT / Claude free tier: evaluation protocol

## Fixed conditions (identical for every system)
- Same topic, **audience = Student, depth = Advanced** (set manually, never Auto).
- ChatGPT / Claude: the combined seven-stage prompt, one **new chat per topic**, web search on.
- Record for every run: date, system, whether web search was on, wall-clock time, any "limit reached" or "continue" message.
- Save every output (PDF for InsightForge, full chat text for the others) in `evaluation/data/`.

## Topics (pick before looking at any results)
1. The future of quantum computing (done once)
2. Microplastics and human health
3. Large language models in clinical diagnosis
4. Nuclear fusion as an energy source
5. Blockchain in supply-chain management
6. CRISPR gene editing: science and ethics
7. Grid-scale battery storage technologies

## Metrics
| # | Metric | How | Tool |
|---|--------|-----|------|
| 1 | Citation validity | % of cited URLs that load and match their title; count dead links | `python evaluation/check_links.py` |
| 2 | Claim support rate | Pick 10 claims per report at random (use a dice or `random.sample`), open the cited source, mark supported / not supported. Do it **blind** to which system wrote it | `results_template.csv` |
| 3 | Source authority | Share of sources that are academic, government or primary (company's own) pages | count from reference list |
| 4 | Self-reported vs checked confidence | Compare the system's own score with metric 2 | hand |
| 5 | Inconsistencies | Re-read each report for contradictions between sections; note how many the system itself flagged | hand |
| 6 | Time to finish | Stopwatch, minutes | hand |
| 7 | Free-tier capacity | Number of full runs before a limit message (ChatGPT/Claude); Gemini and Tavily requests used per run (InsightForge: AI Studio and Tavily dashboards) | dashboards |
| 8 | Coverage | Fixed checklist of 6-8 subtopics per topic, decided in advance; tick which appear | hand |

## Rules for credibility
- Report **every** metric for **every** system, including the ones where InsightForge loses.
- Say how many topics and runs each number is based on. Do not average over fewer than 5 topics.
- Treat `BLOCKED` links (HTTP 403) as "not checked", not as invalid. Open them by hand.
- Treat `OK_TITLE_MISMATCH` as "check by hand". Some sites show a bot-check page.
- Note the date: free-tier limits and model versions change.
