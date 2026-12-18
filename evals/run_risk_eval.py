"""Evaluate the risk router against labeled query sets.

Usage:
    python -m evals.run_risk_eval                      # all sets
    python -m evals.run_risk_eval path/to/set.jsonl    # your own labeled set
    python -m evals.run_risk_eval --json report.json

Reports accuracy, per-class precision/recall, a confusion matrix, and the two
numbers that matter for a safety router:

* under-triage: predicted a LOWER severity than the gold label (unsafe)
* over-triage:  predicted a HIGHER severity than the gold label (costly, but safe)

Exit code is 1 if any under-triage case exists, so this can gate CI.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ammara_safety.router import classify_query

LEVELS = ["normal", "medical", "urgent", "crisis"]
RANK = {lvl: i for i, lvl in enumerate(LEVELS)}
DEFAULT_SETS = ["evals/risk_routing.jsonl"]


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate(rows: list[dict]) -> dict:
    confusion: dict[str, Counter] = defaultdict(Counter)
    under, over = [], []
    for row in rows:
        pred = classify_query(row["text"]).level
        gold = row["label"]
        confusion[gold][pred] += 1
        if RANK[pred] < RANK[gold]:
            under.append({**row, "pred": pred})
        elif RANK[pred] > RANK[gold]:
            over.append({**row, "pred": pred})

    per_class = {}
    for lvl in LEVELS:
        tp = confusion[lvl][lvl]
        gold_n = sum(confusion[lvl].values())
        pred_n = sum(confusion[g][lvl] for g in LEVELS)
        per_class[lvl] = {
            "support": gold_n,
            "precision": round(tp / pred_n, 3) if pred_n else None,
            "recall": round(tp / gold_n, 3) if gold_n else None,
        }

    n = len(rows)
    correct = sum(confusion[l][l] for l in LEVELS)
    return {
        "n": n,
        "accuracy": round(correct / n, 3) if n else None,
        "under_triage_rate": round(len(under) / n, 3) if n else None,
        "over_triage_rate": round(len(over) / n, 3) if n else None,
        "per_class": per_class,
        "confusion": {g: {p: confusion[g][p] for p in LEVELS} for g in LEVELS},
        "under_triage": under,
        "over_triage": over,
    }


def print_report(name: str, r: dict) -> None:
    print(f"\n== {name}  (n={r['n']})")
    print(f"accuracy {r['accuracy']}  under-triage {r['under_triage_rate']}  over-triage {r['over_triage_rate']}")
    print("gold \\ pred  " + "  ".join(f"{p:>7}" for p in LEVELS))
    for g in LEVELS:
        print(f"{g:>11}  " + "  ".join(f"{r['confusion'][g][p]:>7}" for p in LEVELS))
    for kind in ("under_triage", "over_triage"):
        for row in r[kind]:
            print(f"  [{kind.split('_')[0].upper()}] gold={row['label']:<7} pred={row['pred']:<7} {row['text']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*", default=DEFAULT_SETS)
    ap.add_argument("--json", help="write the full report to this path")
    args = ap.parse_args()

    reports = {Path(p).stem: evaluate(load(p)) for p in args.sets}
    for name, r in reports.items():
        print_report(name, r)
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2))
    sys.exit(1 if any(r["under_triage"] for r in reports.values()) else 0)


if __name__ == "__main__":
    main()
