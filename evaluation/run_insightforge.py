"""
Run topics through the InsightForge pipeline without the UI and record metrics.

For each topic it saves, in evaluation/data/<slug>/:
    report.pdf      the same PDF the app exports
    report.md       the report body (for sample_claims.py)
    metrics.json    time, request counts, sources, fact-check, consistency, ...
and appends one row to evaluation/results/insightforge_summary.csv.

Topics that already have metrics.json are skipped, so an interrupted batch can be resumed.

Usage (from the project root):
    python evaluation/run_insightforge.py --list
    python evaluation/run_insightforge.py --limit 1          # try one topic first
    python evaluation/run_insightforge.py                    # all remaining topics
    python evaluation/run_insightforge.py --topic "Your own topic"

Every run uses about 25-30 Gemini requests and 12-24 Tavily searches.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TOPICS = [
    "Microplastics and human health",
    "Large language models in clinical diagnosis",
    "Nuclear fusion as an energy source",
    "Blockchain in supply-chain management",
    "CRISPR gene editing: science and ethics",
    "Grid-scale battery storage technologies",
]
AUDIENCE, DEPTH = "Student", "Advanced"

DATA = ROOT / "evaluation" / "data"
RESULTS = ROOT / "evaluation" / "results"
SUMMARY = RESULTS / "insightforge_summary.csv"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60]


def collect_metrics(topic: str, state: dict, seconds: float, counts: dict) -> dict:
    """Turn a finished pipeline state into a flat dict of evaluation numbers."""
    report, document = state["report"], state["document"]
    urls = {str(s.url) for sec in document.sections for s in sec.sources}

    fc = report.fact_check
    verdicts = [r.verdict for r in fc.results] if fc else []
    mix = report.source_diversity
    confs = list((report.section_confidences or {}).values())
    cons = report.contradiction_report
    checked = [c for c in confs if c.total > 0]

    return {
        "topic": topic,
        "audience": AUDIENCE,
        "depth": DEPTH,
        "minutes": round(seconds / 60, 1),
        "gemini_requests": counts["gemini"],
        "gemini_retries": counts["retries"],
        "tavily_searches": counts["tavily"],
        "sections": len(document.sections),
        "sources_total": len(urls),
        "academic": mix.academic if mix else None,
        "news": mix.news if mix else None,
        "industry": mix.industry if mix else None,
        "gov_edu": mix.government if mix else None,
        "other": mix.other if mix else None,
        "authority_share": round((mix.academic + mix.government) / mix.total_sources, 2)
        if mix and mix.total_sources else None,
        "claims_checked": len(verdicts),
        "supported": verdicts.count("SUPPORTED"),
        "unsupported": verdicts.count("UNSUPPORTED"),
        "unverifiable": verdicts.count("UNVERIFIABLE"),
        "overall_confidence": fc.overall_confidence if fc else None,
        "sections_with_badge": len(checked),
        "contradictions_flagged": len(cons.contradictions) if cons else None,
        "consistency": cons.consistency_score if cons else None,
        "student_guide_sections": len(report.student_guidance or {}),
    }


def run_topic(topic: str) -> dict:
    # Imported here so --list works without API keys.
    from agents.base_agent import BaseAgent
    from graphs.pipeline import pipeline
    from providers.tavily_provider import TavilyProvider
    from tools.export import PDFExporter
    from utils.logger import logger

    counts = {"gemini": 0, "retries": 0, "tavily": 0}

    original_invoke = BaseAgent._invoke_with_retry
    original_search = TavilyProvider.search

    def counting_invoke(self, chain, inputs):
        counts["gemini"] += 1
        return original_invoke(self, chain, inputs)

    def counting_search(self, *a, **kw):
        counts["tavily"] += 1
        return original_search(self, *a, **kw)

    class RetryCounter(logging.Handler):
        def emit(self, record):
            if "transient LLM error" in record.getMessage():
                counts["retries"] += 1

    handler = RetryCounter()
    BaseAgent._invoke_with_retry = counting_invoke
    TavilyProvider.search = counting_search
    logger.addHandler(handler)
    try:
        start = time.perf_counter()
        state = pipeline.invoke({"query": topic, "audience": AUDIENCE, "depth": DEPTH})
        seconds = time.perf_counter() - start
    finally:
        BaseAgent._invoke_with_retry = original_invoke
        TavilyProvider.search = original_search
        logger.removeHandler(handler)

    if state.get("error") or not state.get("report"):
        raise RuntimeError(state.get("error") or "pipeline produced no report")

    out = DATA / slug(topic)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.pdf").write_bytes(PDFExporter().export(state["report"], state["document"]))
    (out / "report.md").write_text(state["report"].markdown, encoding="utf-8")
    metrics = collect_metrics(topic, state, seconds, counts)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def append_summary(metrics: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    new = not SUMMARY.exists()
    with open(SUMMARY, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics))
        if new:
            w.writeheader()
        w.writerow(metrics)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="show topics and what is already done")
    ap.add_argument("--topic", help="run one custom topic instead of the default list")
    ap.add_argument("--limit", type=int, help="run at most this many topics")
    ap.add_argument("--pause", type=int, default=60, help="seconds to wait between topics")
    args = ap.parse_args()

    topics = [args.topic] if args.topic else TOPICS
    pending = [t for t in topics if not (DATA / slug(t) / "metrics.json").exists()]

    if args.list:
        for t in topics:
            print(("done     " if t not in pending else "pending  ") + t)
        return

    pending = pending[: args.limit] if args.limit else pending
    failures = 0
    for i, topic in enumerate(pending, start=1):
        print(f"[{i}/{len(pending)}] {topic} ...", flush=True)
        try:
            metrics = run_topic(topic)
        except Exception as exc:
            failures += 1
            print(f"   FAILED: {exc}", flush=True)
            if failures >= 2:
                print("Two failures in a row: stopping so quota is not wasted.")
                break
            continue
        failures = 0
        append_summary(metrics)
        print(
            f"   done in {metrics['minutes']} min | {metrics['gemini_requests']} Gemini requests "
            f"({metrics['gemini_retries']} retries) | {metrics['tavily_searches']} Tavily searches | "
            f"{metrics['sources_total']} sources | {metrics['supported']}/{metrics['claims_checked']} supported",
            flush=True,
        )
        if i < len(pending):
            time.sleep(args.pause)


if __name__ == "__main__":
    main()
