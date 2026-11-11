"""
Citation validity check for the InsightForge vs ChatGPT/Claude evaluation.

For every cited source it asks two questions:
  1. Does the URL load?
  2. Does the page actually contain the words of the title it was cited under?

Usage:
    python evaluation/check_links.py --pdf report.pdf  --out results.csv
    python evaluation/check_links.py --tsv sources.tsv --out results.csv

A .tsv has one source per line:  title<TAB>url
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; InsightForgeEval/1.0; research evaluation)"}
STOP = {"with", "from", "that", "this", "what", "your", "have", "into", "about", "their", "using", "quantum"}
BLOCKED_CODES = {401, 403, 429, 999}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3 and w not in STOP}


def load_pdf(path: str) -> list[tuple[str, str]]:
    """Read the numbered 'N. Title — URL' reference list of an InsightForge PDF."""
    from pypdf import PdfReader

    text = "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    text = text.replace("—", "—")
    text = text[text.rindex("References"):].splitlines()[1:]

    entries: list[str] = []
    for line in text:
        if re.match(r"^\d+\. ", line):
            entries.append(line)
        elif entries:
            # A line wrapped inside a URL has no space to rejoin on.
            in_url = "http" in entries[-1] and " " not in entries[-1].rsplit("http", 1)[1]
            entries[-1] += line if in_url else " " + line

    sources = []
    for entry in entries:
        m = re.match(r"^\d+\. (.*?)\s*\S?\s*(https?://\S+)\s*$", entry)
        if m:
            sources.append((m.group(1).strip(" —-�"), m.group(2)))
    return sources


def load_tsv(path: str) -> list[tuple[str, str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "\t" in line:
                title, url = line.rstrip("\n").split("\t", 1)
                rows.append((title.strip(), url.strip()))
    return rows


def check(title: str, url: str) -> dict:
    row = {"title": title, "url": url, "status": "", "http": "", "title_match": ""}
    try:
        r = requests.get(url, headers=HEADERS, timeout=20, allow_redirects=True)
    except requests.exceptions.RequestException as exc:
        row["status"] = "UNREACHABLE"
        row["http"] = type(exc).__name__
        return row

    row["http"] = r.status_code
    if r.status_code in (404, 410):
        row["status"] = "DEAD"
    elif r.status_code in BLOCKED_CODES or r.status_code >= 500:
        row["status"] = "BLOCKED"  # site refused the check; neither valid nor invalid
    elif "html" not in r.headers.get("Content-Type", "html").lower():
        row["status"] = "OK_NOT_HTML"  # PDFs etc.: loads, title not compared
    else:
        page = re.sub(r"<[^>]+>", " ", r.text[:400_000]).lower()
        want = words(title)
        share = sum(w in page for w in want) / len(want) if want else 1.0
        row["title_match"] = f"{share:.2f}"
        row["status"] = "OK" if share >= 0.5 else "OK_TITLE_MISMATCH"
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf")
    src.add_argument("--tsv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sources = load_pdf(args.pdf) if args.pdf else load_tsv(args.tsv)
    if not sources:
        sys.exit("No sources found in the input.")

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda s: check(*s), sources))

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["title", "url", "status", "http", "title_match"])
        w.writeheader()
        w.writerows(rows)

    counts = Counter(r["status"] for r in rows)
    total = len(rows)
    checkable = total - counts["BLOCKED"]
    valid = counts["OK"] + counts["OK_NOT_HTML"]
    print(f"Sources checked : {total}")
    for status, n in sorted(counts.items()):
        print(f"  {status:<18}{n}")
    print(f"Loads and matches title : {valid}/{checkable} checkable ({valid / checkable:.0%})"
          if checkable else "Nothing could be checked.")


if __name__ == "__main__":
    main()
