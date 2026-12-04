"""Recompute the paired benchmark, transfer, reader, and resource summaries from the audit."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from evaluation.graph_writer.run import offsets


def summarize(docs):
    by_arm = defaultdict(list)
    for doc in docs:
        for arm, result in doc["outputs"].items():
            by_arm[arm].append((doc, result))
    scores = {}
    for arm, entries in by_arm.items():
        core = [(doc, r) for doc, r in entries if doc["group"] == "benchmark"]
        count = sum(len(doc["units"]) for doc, _ in core)
        summary = {"benchmark_unit_count": count}
        if arm != "source_control":
            summary["graph_units"] = sum(len(r["graph_units"]) for _, r in core)
            for group in ("gum", "controls", "extra", "scene"):
                transfer = Counter(
                    r["target_grade"] for d, r in entries if d["group"] == group
                )
                if transfer:
                    summary[group] = dict(transfer)
            elapsed = sorted(r["seconds"] for _, r in entries)
            anchors = [offsets(d["text"], e[3]) for d, r in entries for e in r["links"]]
            summary.update(
                {
                    "runs": len(entries),
                    "invalid": sum("invalid_output" in r for _, r in entries),
                    "edges": len(anchors),
                    "unique_edges_within_document": sum(
                        len({tuple(edge[:3]) for edge in r["links"]})
                        for _, r in entries
                    ),
                    "unique_cue": sum(len(a) == 1 for a in anchors),
                    "multiple_cue": sum(len(a) > 1 for a in anchors),
                    "absent_cue": sum(not a for a in anchors),
                    "median_prompt_tokens": median(
                        r["usage"]["prompt_tokens"] for _, r in entries
                    ),
                    "median_seconds": round(median(elapsed), 2),
                    "p95_seconds": round(
                        elapsed[math.ceil(0.95 * len(elapsed)) - 1], 2
                    ),
                }
            )
        if core:
            summary.update(
                {
                    "paraphrase_units": sum(
                        len(r["paraphrase_units"]) for _, r in core
                    ),
                    "readings_with_unsupported": sum(
                        bool(r["unsupported"]) for _, r in core
                    ),
                    "complete_and_supported": sum(
                        len(r["paraphrase_units"]) == len(d["units"])
                        and not r["unsupported"]
                        for d, r in core
                    ),
                }
            )
            if arm != "source_control":
                summary["encoded_and_conveyed"] = sum(
                    len(set(r["graph_units"]) & set(r["paraphrase_units"]))
                    for _, r in core
                )
                summary["complete_supported_by_source_and_graph"] = sum(
                    len(r["graph_units"])
                    == len(r["paraphrase_units"])
                    == len(d["units"])
                    and not r["unsupported"]
                    for d, r in core
                )
        scores[arm] = summary
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "audit", type=Path, nargs="?", default=Path(__file__).with_name("results.json")
    )
    args = ap.parse_args()
    print(
        json.dumps(summarize(json.loads(args.audit.read_text())["documents"]), indent=2)
    )
