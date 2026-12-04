"""Score identity shortlists and actual graph decisions against the same past origins."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def hit(row, key, depth):
    rank = row[key]
    return rank is not None and rank <= depth


def case_key(row):
    return row["source"], tuple(row["span"]), row["text"]


def score(rows, durable):
    positive = [r for r in rows if r["identity"] is not None]
    controls = [r for r in rows if r["identity"] is None]
    out = {
        "positive": len(positive),
        "insufficient": len(controls),
        "represented_gold": sum(bool(r["target_entities"]) for r in positive),
    }
    for depth in (1, 5, 20):
        for key in (
            "entity_rank",
            "witness_rank",
            "raw_origin_rank",
            "writer_pool_rank",
        ):
            out[f"{key}@{depth}"] = sum(hit(r, key, depth) for r in positive)
    out.update(
        branch_correct_links=sum(r["writer_correct"] for r in rows),
        branch_wrong_links=sum(r["writer_wrong"] for r in rows),
        controls_with_ranked_entities=sum(
            r["ranked_entity_count"] > 0 for r in controls
        ),
        branch_control_deferrals=sum(
            r["writer"]["action"] == "defer" for r in controls
        ),
    )
    if durable is not None:
        actual = [(r, durable[case_key(r)]["writer"]) for r in rows]
        out.update(
            committed_correct_links=sum(
                bool(
                    r["identity"]
                    and d["action"] == "link"
                    and d["entity"] in r["target_entities"]
                )
                for r, d in actual
            ),
            committed_wrong_links=sum(
                d["action"] == "link" and d["entity"] not in r["target_entities"]
                for r, d in actual
            ),
            committed_control_deferrals=sum(
                not r["identity"] and d["action"] == "defer" for r, d in actual
            ),
            positive_actions=dict(
                Counter(d["action"] for r, d in actual if r["identity"])
            ),
            control_actions=dict(
                Counter(d["action"] for r, d in actual if not r["identity"])
            ),
        )
    return out


def summarize(work):
    cohort = load(work / "cohort.json")
    anchors = load(work / "anchors.json")
    names = defaultdict(set)
    for a in anchors:
        if a["entity"]:
            names[a["entity"]].add(a["identity"])
    durable = load(work / "durable.json")
    assert [case_key(r) for r in durable] == [case_key(r) for r in cohort["cases"]]
    assert len({r["delta"] for r in durable}) == len(durable)
    by_case = {case_key(r): r for r in durable}
    assert len(by_case) == len(durable)
    panels = {}
    for gap in cohort["gaps"]:
        panel = load(work / f"gap-{gap}.json")
        assert panel["complete"]
        rows = panel["rows"]
        assert [case_key(r) for r in rows] == [case_key(r) for r in cohort["cases"]]
        actual = by_case if gap == max(cohort["gaps"]) else None
        if actual:
            assert min(r["order"] for r in durable) > panel["order"]
        groups = {
            g: [r for r in rows if r["group"] == g]
            for g in sorted({r["group"] for r in rows})
        }
        groups["all"] = rows
        groups["GUM changed surface"] = [r for r in rows if r.get("alias")]
        panels[str(gap)] = {
            "points": panel["points"],
            "commit_order": panel["order"],
            "groups": {g: score(subset, actual) for g, subset in groups.items()},
        }
    return {
        "naming_collisions_at_introduction": [
            sorted(v) for v in names.values() if len(v) > 1
        ],
        "observed_days_GUM": sorted(
            r["days"] for r in cohort["cases"] if r["group"] == "GUM"
        ),
        "isolated_john": load(work / "one-john.json"),
        "gaps": panels,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(summarize(args.work), indent=2) + "\n")
