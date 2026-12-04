"""Chronological identity ablations, paired reranking, and fresh-parser timings."""

import argparse
import json
import logging
import os
import re
import subprocess
import threading
import time
from itertools import product
from math import ceil
from pathlib import Path
from uuid import uuid4

import torch

from text_to_graph.encoders import checkpoint, encoders
from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import configured_store

ROOT = Path(__file__).resolve().parent


class Reranker:
    def __init__(self, python):
        self.proc = subprocess.Popen(
            [python, str(ROOT / "reranker.py"), checkpoint("reranker")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.seconds = []

    def score(self, m, candidates):
        descriptions = [c["description"] for c in candidates]
        raw = m.description[len(f"{m.surface} ({m.kind}). ") :]
        case = {
            "text": raw,
            "start": m.start,
            "end": m.end,
            "candidates": [
                {"id": str(i), "description": v} for i, v in enumerate(descriptions)
            ],
        }
        started = time.perf_counter()
        self.proc.stdin.write(json.dumps(case) + "\n")
        self.proc.stdin.flush()
        data = self.proc.stdout.readline()
        if not data:
            raise RuntimeError("GLiNER worker exited before returning scores")
        result = json.loads(data)
        self.seconds.append(time.perf_counter() - started)
        return sorted(
            [(result[str(i)], c["id"]) for i, c in enumerate(candidates)],
            reverse=True,
        )

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


def winner(scores, minimum, margin):
    if (
        len(scores) > 1
        and scores[0][0] >= minimum
        and scores[0][0] - scores[1][0] >= margin
    ):
        return scores[0][1]
    return None


def replay(store, models, streams, mode, ranker, thresholds, collection=None):
    rows = []
    for stream in streams:
        col = collection or "eval-identity-" + uuid4().hex
        name = stream["person"]

        def parse(_, ident, a, b, display_name=name):
            ops = " ".join(
                f":op{i} {json.dumps(v)}" for i, v in enumerate(display_name.split(), 1)
            )
            return Segment(
                ident,
                a,
                b,
                "ok",
                SemanticGraph.from_penman(
                    f"(p / person :name (n / name {ops}))", ident
                ),
            )

        refs = {}
        introductions = {}
        for index, (raw, gold) in enumerate(
            [(stream["first"], "a"), (stream["second"], "b")] + stream["probes"]
        ):
            shortlist = None
            scores = []

            def rerank(m, allowed):
                nonlocal shortlist, scores
                shortlist = (m, allowed)
                if mode == "rerank":
                    scores = ranker.score(m, allowed)
                    return winner(scores, *thresholds)
                return None

            started = time.perf_counter()
            receipt = ingest_passage(
                store,
                raw,
                f"homonym-{stream['name']}-{index}" if collection else f"doc-{index}",
                0,
                col,
                parser=parse,
                models=models,
                coref=mode != "rules",
                dense=mode in ("dense", "rerank"),
                rerank=rerank if ranker and mode in ("dense", "rerank") else None,
            )
            took = time.perf_counter() - started
            if mode == "dense" and shortlist:
                # Score the exact baseline candidates after the transaction and timer.
                scores = ranker.score(*shortlist)
            with store.session() as session:
                delta = session.execute_read(store.read, receipt["delta_ids"][0])
            target = next(m for m in delta["mentions"] if m["surface"] == name)
            d = target["decisions"][-1]
            if index < 2:
                identifier = re.search(r"\[([^:\]]+):([^\]]+)\]", raw)
                trusted = [target["namespace"], target["identifier"]]
                if (
                    identifier is None
                    or list(identifier.groups()) != trusted
                    or trusted[0] != stream["scope"]
                    or d["action"] != "create"
                    or not d.get("entity")
                    or d["entity"] in refs.values()
                    or any(
                        seed["trusted_id"] == trusted for seed in introductions.values()
                    )
                ):
                    raise AssertionError("Conflicting trusted IDs collapsed")
                refs[gold] = d["entity"]
                introductions[d["entity"]] = {
                    "label": gold,
                    "text": raw,
                    "delta_id": delta["delta_id"],
                    "trusted_id": trusted,
                }
                continue
            expected = refs.get(gold)
            rows.append(
                {
                    "stream": stream["name"],
                    "collection": col,
                    "text": raw,
                    "delta_id": delta["delta_id"],
                    "introductions": introductions,
                    "expected": expected,
                    "actual": d.get("entity"),
                    "action": d["action"],
                    "reason": d["reason"],
                    "profile_evidence": d["profile_evidence"],
                    "candidates": d["candidates"],
                    "in_pool": expected in d["candidates"],
                    "scores": scores,
                    "seconds": took,
                }
            )
    return rows


def metrics(rows):
    links = [r for r in rows if r["action"] == "link"]
    resolvable = [r for r in rows if r["expected"] is not None]
    return {
        "mentions": len(rows),
        "resolvable": len(resolvable),
        "accepted": len(links),
        "correct_links": sum(r["actual"] == r["expected"] for r in links),
        "wrong_links": sum(r["actual"] != r["expected"] for r in links),
        "precision": sum(r["actual"] == r["expected"] for r in links) / len(links)
        if links
        else None,
        "coverage": sum(r["actual"] == r["expected"] for r in resolvable)
        / len(resolvable),
        "recall_at_20": sum(r["in_pool"] for r in resolvable) / len(resolvable),
        "duplicates": sum(r["action"] == "create" for r in resolvable),
        "deferrals": sum(r["actual"] is None for r in rows),
    }


def paired(rows, thresholds):
    results = []
    for row in rows:
        selected = winner(row["scores"], *thresholds)
        results.append(
            dict(row, actual=selected, action="link", reason="experimental reranker")
            if selected
            else row
        )
    return results


def select(dev):
    options = [(p, m) for p in (0.5, 0.8, 0.95, 0.99, 1.0) for m in (0.05, 0.15, 0.3)]

    def grade(params):
        v = metrics(paired(dev, params))
        return (-(v["wrong_links"]), v["coverage"], sum(params))

    return max(options, key=grade)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reranker-python", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(3)
    store = configured_store()
    models = encoders()
    streams = json.loads((ROOT / "streams.json").read_text())
    test = [v for v in streams if v["split"] == "test"]
    ranker = Reranker(args.reranker_python)
    from urllib.parse import urlsplit

    from dotenv import dotenv_values

    uri = (
        os.getenv("NEO4J_URI")
        or dotenv_values(".env").get("NEO4J_URI")
        or "bolt://localhost:7687"
    )
    port = urlsplit(uri).port or 7687
    pids = subprocess.run(
        ["lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    pids += [str(os.getpid()), str(ranker.proc.pid)]
    stop = threading.Event()
    rss = []

    def sample():
        while not stop.is_set():
            v = subprocess.run(
                ["ps", "-o", "rss=", "-p", ",".join(pids)],
                capture_output=True,
                text=True,
                check=False,
            )
            rss.append(sum(map(int, v.stdout.split())) / 1024)
            stop.wait(0.5)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()

    def swap():
        return subprocess.check_output(
            ["sysctl", "-n", "vm.swapusage"], text=True
        ).strip()

    result = {"swap_start": swap()}
    try:
        dev = replay(
            store,
            models,
            [s for s in streams if s["split"] == "dev"],
            "dense",
            ranker,
            None,
        )
        thresholds = select(dev)
        result["dev_thresholds"] = thresholds
        arms = {}
        for mode in ["rules", "coref", "dense", "rerank"]:
            arms[mode] = replay(store, models, test, mode, ranker, thresholds)
        pairs = paired(arms["dense"], thresholds)
        result["scores"] = {k: metrics(v) for k, v in arms.items()}
        result["distinct_trusted_id_pairs"] = {
            k: len({r["collection"] for r in v}) for k, v in arms.items()
        }
        result["paired"] = metrics(pairs)
        result["paired_decisions"] = [
            {
                key: r[key]
                for key in ("stream", "text", "expected", "actual", "action", "reason")
            }
            for r in pairs
        ]
        result["per_stream"] = {
            s["name"]: {
                k: metrics([r for r in v if r["stream"] == s["name"]])
                for k, v in arms.items()
            }
            for s in test
        }
        gains = [
            v["rerank"]["coverage"] - v["dense"]["coverage"]
            for v in result["per_stream"].values()
        ]
        # Equally sized held-out streams, resampled together across arms.
        bootstrap = sorted(
            sum(sample) / len(sample) for sample in product(gains, repeat=len(gains))
        )
        result["coverage_gain_interval"] = [
            bootstrap[int(q * (len(bootstrap) - 1))] for q in (0.025, 0.975)
        ]
        result["rows"] = arms
        result["reranker_uncached_seconds"] = ranker.seconds
    finally:
        ranker.close()
    fresh = []
    col = "eval-fresh-" + uuid4().hex
    aligned = linked = targets = identified = right_role = nonspecific = spurious = 0
    for story in json.loads((ROOT / "local.json").read_text()):
        known = {}
        for i, case in enumerate(story["segments"]):
            text = case["text"]
            start = time.perf_counter()
            rec = ingest_passage(store, text, story["source"], i, col, models=models)
            with store.session() as session:
                delta = session.execute_read(store.read, rec["delta_ids"][0])
            fresh.append(
                {
                    "seconds": time.perf_counter() - start,
                    "text": text,
                    "mentions": delta["mentions"],
                }
            )
            graph = delta["segment"]["graph"]
            for surface, identity, role in case["mentions"]:
                pos = text.index(surface)
                mention = next(
                    (
                        m
                        for m in delta["mentions"]
                        if (m["start"], m["end"]) == (pos, pos + len(surface))
                    ),
                    None,
                )
                decision = mention["decisions"][-1] if mention else {}
                actual = decision.get("entity")
                if identity is None:
                    nonspecific += 1
                    spurious += int(actual is not None)
                    continue
                targets += 1
                aligned += int(mention is not None)
                right_role += int(
                    mention is not None
                    and any(
                        e["target"] == mention["node"] and e["role"] == ":" + role
                        for e in graph["edges"]
                    )
                )
                if identity in known:
                    identified += 1
                    linked += int(
                        actual is not None
                        and known[identity] == actual
                        and decision["action"] == "link"
                    )
                else:
                    known[identity] = (
                        actual if decision.get("action") == "create" else None
                    )
    result["fresh_gold"] = {
        "spans": targets,
        "aligned": aligned,
        "correct_role": right_role,
        "references": identified,
        "correct_links": linked,
        "unidentified": nonspecific,
        "spurious_links": spurious,
    }
    result["fresh"] = fresh
    result["fresh_segments_per_second"] = len(fresh) / sum(r["seconds"] for r in fresh)
    result["fresh_p95_seconds"] = sorted(r["seconds"] for r in fresh)[
        ceil(0.95 * len(fresh)) - 1
    ]
    result["swap_end"] = swap()
    stop.set()
    thread.join()
    result["peak_sampled_combined_rss_MiB"] = max(rss)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["scores"], indent=2))


if __name__ == "__main__":
    main()
