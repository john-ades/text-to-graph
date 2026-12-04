"""Replay the same dated corpus excerpts through the supported historical writers."""

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from copy import copy
from pathlib import Path

import torch
from longitudinal import committed, inspect_mention, segment, write
from longitudinal_cases import INPUTS

from text_to_graph.store import configured_store


def source_order():
    positions = {}
    for path in INPUTS:
        for block in path.read_text().split("\n\n"):
            sid = re.search(r"^# sent_id = (.+)-(\d+)$", block, re.MULTILINE)
            raw = re.search(r"^# text = (.+)$", block, re.MULTILINE)
            if sid and raw:
                positions[sid[1], raw[1]] = int(sid[2])
    return positions


def run(args):
    torch.set_num_threads(3)
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
    store = configured_store()
    corpus = json.loads((args.work / "cohort.json").read_text())
    parses = json.loads((args.work / "parses.json").read_text())["segments"]
    positions = source_order()
    stream = [
        {**r, "phase": field, "sentence_number": positions[r["source"], r["text"]]}
        for field in ("anchors", "cases")
        for r in corpus[field]
        if r.get("group") == "GUM"
    ]
    stream.sort(key=lambda r: (r["date"], r["source"], r["sentence_number"]))
    assert [r["phase"] for r in stream] == sorted(r["phase"] for r in stream)
    out = {}
    for version, policy in (
        (1, "baseline"),
        (4, "baseline"),
        (5, "baseline"),
        (5, "alternatives"),
    ):
        active = copy(store)
        active.resolver_version, active.v5_policy, active.ready = version, policy, False
        variant = f"v{version}-{policy}"
        assert args.collection.startswith("eval-longitudinal-")
        col = args.collection + "-" + variant
        receipts, origins, labels = [], {}, defaultdict(set)
        seq = Counter()
        for r in stream:
            delta = committed(
                active, col, r, seq[r["source"]], segment(parses[r["text"]])
            )
            seq[r["source"]] += 1
            m = inspect_mention(delta, r)
            entity = m["entity"]
            scored = {}
            if r["phase"] == "anchors":
                origins[r["identity"]] = entity
                if entity:
                    labels[entity].add(r["identity"])
            else:
                target = origins[r["identity"]]
                clean = bool(target and labels[target] == {r["identity"]})
                correct = bool(clean and m["action"] == "link" and entity == target)
                scored = {
                    "represented": clean,
                    "correct": correct,
                    "wrong": m["action"] == "link" and not correct,
                    "pool_at_5": bool(clean and target in m["candidates"][:5]),
                }
            receipts.append(
                {
                    **r,
                    "delta": delta["delta_id"],
                    "order": delta["collection_order"],
                    "writer": m,
                    **scored,
                }
            )
        probes = [r for r in receipts if r["phase"] == "cases"]
        metrics = {
            k: sum(r[k] for r in probes)
            for k in ("represented", "pool_at_5", "correct", "wrong")
        }
        out[variant] = {
            "queries": len(probes),
            **metrics,
            "actions": dict(Counter(r["writer"]["action"] for r in probes)),
            "rows": receipts,
            "collection": col,
        }
        print(variant, metrics, flush=True)
        write(args.output, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--collection", required=True)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())
