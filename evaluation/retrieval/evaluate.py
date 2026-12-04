"""Measure retrieval against fixed English source families on the configured services."""

import argparse
import json
import math
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, sleep
from uuid import uuid4

from text_to_graph import ingest, search_memory
from text_to_graph.pipeline import device_name
from text_to_graph.retrieval import repository, retrieval_models, search_index
from text_to_graph.retrieval_worker import Worker, watch
from text_to_graph.store import key

CASES = Path(__file__).with_name("cases.json")


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def measure_update():
    """Measure one append behind a running worker in a fresh logical collection."""
    collection = f"eval-update-{uuid4().hex}"
    ingest("Snow fell.", "weather", collection=collection)
    repo = repository()
    Worker(repo, search_index(), retrieval_models()).run_once(collection)
    previous = repo.progress(collection)["revision"]
    stop = Event()
    worker = Thread(target=watch, args=(stop, collection, 1))
    worker.start()
    try:
        text = "The frost melted."
        receipt = ingest(text, "weather", 1, collection)
        start = perf_counter()
        while True:
            status = repo.progress(collection)
            if status["last_error"]:
                raise RuntimeError(status["last_error"])
            if status["revision"] != previous and not status["pending"]:
                break
            if perf_counter() - start > 180:
                raise TimeoutError(
                    "The appended sentence did not reach a published generation"
                )
            sleep(0.1)
        lag = perf_counter() - start
        result = search_memory(text, collection, k=1, kinds=["episode"])
        if (
            result["indexed_revision"] != status["revision"]
            or result["results"][0]["id"] != receipt["delta_ids"][0]
        ):
            raise AssertionError(
                "Published episode did not resolve to the new source sentence"
            )
        return {
            "receipt": receipt,
            "previous": previous,
            "revision": status["revision"],
            "poll_interval_seconds": 1,
            "receipt_to_publication_seconds": lag,
            "receipt_to_verified_query_seconds": perf_counter() - start,
        }
    finally:
        stop.set()
        worker.join()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collection", default=f"eval-retrieval-{uuid4().hex}")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--measure-update",
        action="store_true",
        help="also time a fresh append while a one-second polling worker runs",
    )
    args = cli.parse_args()
    corpus = json.loads(CASES.read_text())
    receipts = {}
    for source, sentences in corpus["sources"].items():
        receipt = ingest(" ".join(sentences), source, collection=args.collection)
        assert len(receipt["delta_ids"]) == len(sentences), source
        receipts[source] = receipt["delta_ids"]
    repo, index, models = repository(), search_index(), retrieval_models()
    start = perf_counter()
    publications = Worker(repo, index, models).run_once(args.collection)
    index_seconds = perf_counter() - start
    revision, records = repo.snapshot(args.collection)
    if revision is None:
        raise RuntimeError(f"No published revision for {args.collection}")
    source_texts = {k: " ".join(v) for k, v in corpus["sources"].items()}
    facts = [r for r in records if r["kind"] == "fact"]
    fact_by_edge = {
        role["edge"]["id"]: fact for fact in facts for role in fact["roles"]
    }
    trials = []
    for case in corpus["cases"]:
        gold = {(receipts[s][i], predicate) for s, i, predicate in case["facts"]}
        target_ids = {r["id"] for r in facts if (r["delta_id"], r["predicate"]) in gold}
        expected_bridge = [
            participant
            for (s, i, predicate), role in zip(
                case["facts"], case.get("bridge_roles", [])
            )
            for fact in facts
            if fact["delta_id"] == receipts[s][i] and fact["predicate"] == predicate
            for participant in fact["roles"]
            if participant["role"] == role
        ]
        target_results = (
            set(target_ids)
            if len(gold) == 1
            else {
                key("path", left, right)
                for left in target_ids
                for right in target_ids
                if left != right
            }
        )
        start = perf_counter()
        result = search_memory(case["query"], args.collection, 5)
        seconds = perf_counter() - start
        supported = []
        paths = 0
        for hit in result["results"]:
            if (
                hit["kind"] not in {"fact", "path", "triple"}
                or hit["match_status"] != "supported"
            ):
                continue
            if hit["kind"] == "path":
                constituents = hit.get("facts", [])
                if hit.get("path_type") == "native":
                    constituents = [
                        fact_by_edge[edge]
                        for edge in hit["triple_ids"]
                        if edge in fact_by_edge
                    ]
                paths += 1
            elif hit["kind"] == "triple":
                constituents = (
                    [fact_by_edge[hit["id"]]] if hit["id"] in fact_by_edge else []
                )
            else:
                constituents = [hit]
            observed = {
                (e["delta_id"], fact.get("predicate"))
                for fact in constituents
                for e in fact["evidence"]
            }
            witnesses = hit["evidence"]
            spans_valid = bool(witnesses) and all(
                e["source_id"] in source_texts
                and source_texts[e["source_id"]][e["start"] : e["end"]] == e["text"]
                for e in witnesses
            )
            bridge_valid = True
            if case.get("bridge_roles"):
                bridge = hit.get("bridge", {})
                identities = {p["entity_id"] for p in expected_bridge}
                bridge_valid = (
                    len(expected_bridge) == 2
                    and None not in identities
                    and identities == {bridge.get("entity_id")}
                    and {p["occurrence_id"] for p in expected_bridge}
                    == set(bridge.get("occurrence_ids", []))
                )
            supported.append(
                {
                    "id": hit["id"],
                    "kind": hit["kind"],
                    "path_type": hit.get("path_type"),
                    "observed": sorted(observed),
                    "evidence_spans_valid": spans_valid,
                    "expected_bridge_verified": bridge_valid
                    if case.get("bridge_roles")
                    else None,
                    "evidence": witnesses,
                    "correct": bool(gold)
                    and observed == gold
                    and spans_valid
                    and bridge_valid,
                }
            )
        diagnostics = result["diagnostics"]
        seed_ids = set().union(*map(set, diagnostics["seeds"].values()))
        gold_in_top_five = bool(
            target_results.intersection(h["id"] for h in result["results"])
        )
        trials.append(
            {
                **case,
                "seconds": seconds,
                "published": result["indexed_revision"],
                "represented": len(target_ids) >= len(gold),
                "gold_fact_ids": sorted(target_ids),
                "query_patterns": result["query"]["patterns"],
                "gold_result_in_top_five_any_status": gold_in_top_five,
                "direct_seed_fact_count": len(target_ids & seed_ids),
                "seed_fact_hits_by_channel": {
                    s: len(target_ids.intersection(ids))
                    for s, ids in diagnostics["seeds"].items()
                },
                "gold_in_candidates": bool(
                    target_results.intersection(diagnostics["candidate_ids"])
                ),
                "gold_in_finalists": bool(
                    target_results.intersection(diagnostics.get("finalist_ids", []))
                ),
                "path_candidates": len(diagnostics["path_candidate_ids"]),
                "supported_path_count": paths,
                "supported_results": supported,
                "hit_at_5": any(h["correct"] for h in supported),
                "false_support": any(not h["correct"] for h in supported),
                "top_five": [
                    (h["kind"], h["match_status"], h["id"]) for h in result["results"]
                ],
            }
        )
        print(case["query"], trials[-1]["hit_at_5"], seconds, flush=True)
    held = [r for r in trials if r["split"] == "held-out"]
    summary = {}
    for name, size in (("fact", 1), ("path", 2)):
        rows = [r for r in held if len(r["facts"]) == size]
        summary[name] = {
            "hit_at_5": sum(r["hit_at_5"] for r in rows),
            "total": len(rows),
        }
    summary["negative_controls"] = {
        "false_support": sum(r["false_support"] for r in held if not r["facts"]),
        "total": sum(not r["facts"] for r in held),
    }
    summary["incorrect_supported_paths"] = sum(
        h["kind"] == "path" and not h["correct"]
        for r in held
        for h in r["supported_results"]
    )
    stress = [r for r in trials if r["split"] == "paraphrase"]
    summary["paraphrase"] = {
        "hit_at_5": sum(r["hit_at_5"] for r in stress),
        "total": len(stress),
    }
    stats = index.client.get_collection(index.name)
    output = {
        "collection": args.collection,
        "revision": revision,
        "records": len(records),
        "publication_count": publications,
        "indexing_seconds": index_seconds,
        "qdrant_physical_collection": index.name,
        "qdrant_points": stats.points_count,
        "parser_device": device_name(),
        "retrieval_device": "cpu",
        "summary": summary,
        "query_seconds": {
            q: percentile([r["seconds"] for r in held], v)
            for q, v in (("p50", 0.5), ("p95", 0.95))
        },
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    if args.measure_update:
        output["append_probe"] = measure_update()
        args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
