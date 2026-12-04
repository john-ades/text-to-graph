"""Fit abstention thresholds on the development partition, score the frozen detector on test."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from text_to_graph.pipeline import language

DATA = Path("build/factual/routing-data.json")
CONFIG = Path(__file__).resolve().parents[2] / "src/text_to_graph/route_thresholds.json"


def bin_for(text):
    return (
        "short"
        if len(text.split()) <= 5
        else "medium"
        if len(text.split()) <= 12
        else "long"
    )


def evaluate(rows, thresholds):
    report = {}
    for group, items in rows.items():
        cutoff = thresholds[group]
        accepted = [ok for score, ok in items if score >= cutoff]
        report[group] = {
            "cutoff": cutoff,
            "total": len(items),
            "accepted": len(accepted),
            "correct": sum(accepted),
            "raw_correct": sum(ok for _, ok in items),
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "test"))
    args = parser.parse_args()
    rows = defaultdict(list)
    entries = json.loads(DATA.read_text())
    prior = {r["text"].strip().casefold() for r in entries if r["split"] == "dev"}
    for r in entries:
        if (
            r["split"] != args.split
            or args.split == "test"
            and r["text"].strip().casefold() in prior
        ):
            continue
        detection = language(r["text"])
        rows[bin_for(r["text"])].append(
            (detection["score"], detection["lang"] == r["lang"])
        )
    if args.split == "dev":
        thresholds = {}
        for group, items in rows.items():
            # Coarse fixed grid, minimum calibration support, empirical target.
            for t in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0):
                keep = [ok for s, ok in items if s >= t]
                if len(keep) >= 20 and sum(keep) >= 0.98 * len(keep):
                    break
            thresholds[group] = t
        CONFIG.write_text(json.dumps(thresholds, indent=2, sort_keys=True) + "\n")
    print(json.dumps(evaluate(rows, json.loads(CONFIG.read_text())), indent=2))


if __name__ == "__main__":
    main()
