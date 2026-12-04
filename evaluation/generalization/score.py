"""Grade the four locked questions on each passage from semantic graph records."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROLES = {
    "subject": {
        "SUBJECT",
        "AGENT",
        "AUTHOR",
        "GIVER",
        "LENDER",
        "SPEAKER",
        "INSTRUMENT",
        "SELLER",
        "SOURCE",
        "WINNER",
        "TRANSLATOR",
        "TESTER",
        "FINDER",
    },
    "object": {
        "OBJECT",
        "ITEM",
        "GOODS",
        "WORK",
        "VALUE",
        "CONTENT",
        "PROPERTY",
        "SIGNAL",
        "ORIGINAL",
    },
}


def contains(quote, answer):
    return (
        re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", quote, re.IGNORECASE)
        is not None
    )


def scope_status(scope):
    if scope.get("polarity") == "negative":
        return "negative"
    if scope.get("speech_act") == "directive":
        return "directive"
    if scope.get("speech_act") == "question":
        return "questioned"
    if scope.get("modal_force") in {"possibility", "permission", "obligation"}:
        return scope["modal_force"]
    if scope.get("condition"):
        return "conditional"
    if scope.get("time_reference"):
        return scope["time_reference"]
    return scope.get("modality", "unknown")


def grade(row, view, full):
    nodes = {n["id"]: n for n in view["nodes"]}
    sources = {s["id"]: s["text"] for s in full["evidence"]}
    original = {n["id"]: n for n in full["nodes"]}
    events = [
        n
        for n in nodes.values()
        if n["kind"] == "event"
        and n["label"] == row["trigger"]
        and original[n["id"]]["evidence"][0] in sources
    ]
    event = events[0] if len(events) == 1 else None
    result = ["correct" if event else "abstained"]
    for k in ("1", "2"):
        role, gold = row["role" + k], row["answer" + k]
        if not event:
            result.append("abstained")
            continue
        groups = []
        if role == "speaker":
            if speaker := nodes.get(event["scope"].get("attributed_to")):
                groups.append([speaker["label"]])
        else:
            for e in view["edges"]:
                if e["source"] == event["id"] and e["predicate"] in ROLES[role]:
                    target = nodes[e["target"]]
                    groups.append(
                        [
                            target["label"],
                            *(sources.get(s, "") for s in e.get("evidence", [])[1:]),
                        ]
                    )
            if not groups:
                for r in view.get("unresolved", []):
                    if (
                        r.get("event") == event["id"]
                        and r.get("role") in ROLES[role]
                        and r["kind"] == "role"
                    ):
                        groups.append([sources[s] for s in r["evidence"]])
        if not groups:
            result.append("withheld" if gold == "-" else "abstained")
        else:
            ok = gold != "-" and all(
                any(contains(q, gold) for q in group) for group in groups
            )
            result.append("correct" if ok else "wrong")
    status = scope_status(event["scope"]) if event else "unknown"
    result.append(
        "abstained"
        if status == "unknown"
        else "correct"
        if status == row["status"]
        else "wrong"
    )
    return result, status == "asserted" and row["status"] != "asserted"


def score_file(path, view):
    gold = {
        r["source"]: r
        for r in csv.DictReader((HERE / "questions.tsv").open(), delimiter="\t")
    }
    scores = []
    for line in Path(path).read_text().splitlines():
        entry = json.loads(line)
        row = gold[entry["source"]]
        counts, asserted = grade(row, entry[view], entry["full"])
        scores.append(
            {
                "source": entry["source"],
                "genre": row["genre"],
                "mode": entry["mode"],
                "decisions": counts,
                "unsupported_assertion": int(asserted),
            }
        )
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--view", default="full")
    args = parser.parse_args()
    scores = score_file(args.path, args.view)
    for mode in ("supplied", "auto"):
        rows = [s for s in scores if s["mode"] == mode]
        print(
            mode,
            dict(Counter(v for s in rows for v in s["decisions"])),
            "unsupported assertions",
            sum(s["unsupported_assertion"] for s in rows),
        )
