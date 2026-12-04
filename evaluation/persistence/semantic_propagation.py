"""Trace incompatible entity assignments and fragmentation in a shared replay."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def compare_labels(left, right):
    doc, chain, title = left
    other, group, external = right
    if title and external:
        return title == external
    if doc == other:
        return chain == group
    return None


def summarize(result, final=False):
    counts = Counter()
    origins = defaultdict(set)
    fragmented = defaultdict(set)
    mixed = set()
    groups = defaultdict(list)
    for row in result["observations"]:
        groups[row["primary"] or row["mention"]].append(row)
    history = defaultdict(list)
    for rows in groups.values():
        row = next(r for r in rows if not r["primary"])
        dec = row["decisions"][-1 if final else 0]
        eid = dec.get("entity")
        if len(row["decisions"]) > 1:
            counts["revised_mentions"] += 1
        if not eid:
            continue
        prior = {
            label
            for doc, i, end, label in history[eid]
            if doc != row["doc"] or i != row["sentence"] or end <= row["span"][0]
        }
        a = row["annotation"]
        if dec["action"] == "link":
            scope = (
                "across_sources"
                if origins[eid] and row["doc"] not in origins[eid]
                else "within_or_returning_source"
            )
            counts[scope] += 1
            if eid in mixed:
                counts["accepted_after_detected_conflict"] += 1
            grade = "ungraded"
            if a and prior:
                label = (row["doc"], a["chain"], a["identity"])
                matches = {compare_labels(p, label) for p in prior}
                if False in matches:
                    grade = "conflicting_annotation"
                    mixed.add(eid)
                elif matches == {True}:
                    grade = "matching_annotation"
            counts[grade] += 1
        origins[eid].add(row["doc"])
        for variant in rows:
            a = variant["annotation"]
            if a:
                label = (row["doc"], a["chain"], a["identity"])
                history[eid].append(
                    (row["doc"], row["sentence"], variant["span"][1], label)
                )
                if a["identity"]:
                    fragmented[a["identity"]].add(eid)
    return {
        "counts": counts,
        "mixed_clusters": len(mixed),
        "labelled_identities": len(fragmented),
        "fragmented_identities": sum(len(ids) > 1 for ids in fragmented.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    summary = {}
    for f in args.files:
        r = json.loads(f.read_text())
        summary[f.stem] = {
            s: summarize(r, final=s == "final") for s in ("initial", "final")
        }
    args.output.write_text(json.dumps(summary, indent=2))
