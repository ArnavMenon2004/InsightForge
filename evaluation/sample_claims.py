"""
Pick random sentences from a report so claims can be checked by hand, blind.

Works on any report saved as text (InsightForge report.md, a ChatGPT/Claude answer
pasted into a .txt file). The same seed gives the same sample, and the output file
does not say which system wrote the report.

    python evaluation/sample_claims.py report.md --n 10 --seed 7 --out sample_A.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path


def sentences(text: str) -> list[str]:
    text = re.sub(r"^#+ .*$", " ", text, flags=re.M)      # headings
    text = re.sub(r"[*_`>|]", " ", text)                   # markdown marks
    parts = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    # Keep factual-looking sentences: long enough and not a question.
    return [p for p in parts if len(p.split()) >= 10 and not p.endswith("?")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pool = sentences(Path(args.file).read_text(encoding="utf-8"))
    picked = random.Random(args.seed).sample(pool, min(args.n, len(pool)))

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim", "source_url_checked", "verdict (supported / not supported / cannot tell)", "note"])
        for s in picked:
            w.writerow([s, "", "", ""])
    print(f"{len(picked)} of {len(pool)} candidate sentences written to {args.out}")


if __name__ == "__main__":
    main()
