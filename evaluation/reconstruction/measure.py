"""Reproduce the deterministic checks on a capture, independently of the reader."""

import argparse
import hashlib
import json
import statistics
import sys
import zlib
from collections import Counter
from pathlib import Path

from blind import blind_view
from extract import BENCH, HERE, rows
from pilot import candidate_view

sys.path.insert(0, str(BENCH))
from score import ROLES, contains, grade, scope_status


def semantic_grade(row, view):
    nodes = {n["id"]: n for n in view["nodes"]}
    events = [
        n
        for n in nodes.values()
        if n["kind"] == "event" and n["label"] == row["trigger"]
    ]
    if len(events) != 1:
        return ["abstained"] * 4
    event = events[0]
    decisions = ["correct"]
    for k in ("1", "2"):
        role, gold = row["role" + k], row["answer" + k]
        if role == "speaker":
            speaker = nodes.get(event["scope"].get("attributed_to"))
            labels = [speaker["label"]] if speaker else []
        else:
            labels = [
                nodes[e["target"]]["label"]
                for e in view["edges"]
                if e["source"] == event["id"] and e["predicate"] in ROLES[role]
            ]
        if labels:
            decisions.append(
                "correct"
                if gold != "-" and all(contains(s, gold) for s in labels)
                else "wrong"
            )
        else:
            decisions.append("withheld" if gold == "-" else "abstained")
    status = scope_status(event["scope"])
    decisions.append(
        "abstained"
        if status == "unknown"
        else "correct"
        if status == row["status"]
        else "wrong"
    )
    return decisions


def from_excerpts(source, evidence):
    # Give the excerpt method the true character count, even for trailing whitespace.
    text = [" "] * len(source)
    for span in evidence:
        left, right = span["start"], span["end"]
        assert source[left:right] == span["text"]
        text[left:right] = span["text"]
    return "".join(text)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("graphs", type=Path)
    args = cli.parse_args()
    with args.graphs.open() as stream:
        records = {(r["id"], r["mode"]): r for r in map(json.loads, stream)}
    questions = [r for r in rows(BENCH / "questions.tsv") if r["lang"] == "en"]
    scores = {}
    for mode in ("supplied", "auto"):
        counts = {k: Counter() for k in ("full", "compact", "grounded_no_excerpts")}
        for row in questions:
            r = records[row["source"], mode]
            for key in ("full", "compact"):
                decisions, _ = grade(row, r[key], r["full"])
                counts[key].update(decisions)
            counts["grounded_no_excerpts"].update(
                semantic_grade(row, blind_view(r["grounded"]))
            )
        scores[mode] = counts

    equal = {}
    for pair in rows(HERE / "pairs.tsv"):
        a, b = [
            records[f"{pair['id']}/{side}", "supplied"] for side in ("left", "right")
        ]
        equal[pair["id"]] = {
            "grounded": blind_view(a["grounded"]) == blind_view(b["grounded"]),
            "pilot": blind_view(candidate_view(a)) == blind_view(candidate_view(b)),
        }
    a, b = (records["focus/" + s, "supplied"]["grounded"] for s in ("left", "right"))
    exact_pair = {k: a[k] == b[k] for k in a}
    roundtrip = Counter()
    sizes = {
        k: [] for k in ("source_utf8", "source_zlib", "grounded_zlib", "pilot_zlib")
    }
    empty = 0
    for row in questions:
        r = records[row["source"], "supplied"]
        text = r["source"]
        empty += int(not r["compact"]["edges"])
        for view in ("full", "grounded"):
            roundtrip[view] += int(from_excerpts(text, r[view]["evidence"]) == text)
        raw = text.encode("utf-8")
        stored = zlib.compress(raw)
        recovered = zlib.decompress(stored)
        assert hashlib.sha256(recovered).hexdigest() == r["full"]["revision"]
        roundtrip["source_zlib"] += int(recovered == raw)
        sizes["source_utf8"].append(len(raw))
        sizes["source_zlib"].append(len(stored))
        for key, graph in (("grounded", r["grounded"]), ("pilot", candidate_view(r))):
            data = json.dumps(
                blind_view(graph), ensure_ascii=False, separators=(",", ":")
            ).encode()
            sizes[key + "_zlib"].append(len(zlib.compress(data)))
    print(
        json.dumps(
            {
                "scores": scores,
                "empty_compact": empty,
                "focus_pair_exact_equality": exact_pair,
                "pair_equality": equal,
                "roundtrips": roundtrip,
                "median_bytes": {k: statistics.median(v) for k, v in sizes.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
