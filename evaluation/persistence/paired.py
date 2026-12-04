"""Time the two public Python entry points on identical raw text in fresh processes (macOS)."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def replay_resolution(path):
    """Time resolution and commit on the exact native graphs from a measured persistent pass."""
    import torch

    from text_to_graph import get_delta
    from text_to_graph.encoders import encoders
    from text_to_graph.graph import Attribute, Edge, Node, Segment, SemanticGraph
    from text_to_graph.ingestion import ingest_passage
    from text_to_graph.store import configured_store

    torch.set_num_threads(3)
    arm = next(
        r for r in json.loads(path.read_text())["runs"] if r["arm"] == "persistent"
    )
    store, models = configured_store(), encoders()
    inputs = []
    for row in arm["rows"]:
        delta = get_delta(row["delta_id"])
        stored = delta["segment"]
        g = stored["graph"]
        graph = (
            SemanticGraph(
                g["root"],
                [Node(**n) for n in g["nodes"]],
                [Edge(**e) for e in g["edges"]],
                [Attribute(**a) for a in g["attributes"]],
            )
            if g
            else None
        )
        inputs.append((row, delta, graph))

    def ingest_frozen(item, collection):
        row, delta, graph = item
        stored = delta["segment"]

        def frozen(text, ident, start, end):
            if (text, ident) != (delta["text"], stored["id"]):
                raise ValueError("Input and frozen segment differ")
            return Segment(ident, start, end, stored["status"], graph, stored["detail"])

        return ingest_passage(
            store,
            row["text"],
            row["source"],
            row["sequence"],
            collection,
            models=models,
            parser=frozen,
        )

    collection = "eval-resolution-" + uuid4().hex
    ingest_frozen(inputs[0], collection + "-warmup")
    times, receipts = [], []
    start = time.perf_counter()
    for item in inputs:
        before = time.perf_counter()
        receipts.append(ingest_frozen(item, collection))
        times.append(time.perf_counter() - before)
    wall = time.perf_counter() - start
    ids = [r["delta_ids"][0] for r in receipts]
    equal = sum(
        get_delta(did)["segment"] == delta["segment"]
        for did, (_, delta, _) in zip(ids, inputs)
    )
    return {
        "collection": collection,
        "frozen_from": arm["collection"],
        "segments": len(times),
        "identical_native_segments": equal,
        "seconds": wall,
        "mean_seconds": wall / len(times),
        "p50_seconds": median(times),
        "p95_seconds": p95(times),
        "segments_per_second": len(times) / wall,
        "per_input_seconds": times,
        "delta_ids": ids,
    }


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def worker(arm, count, launched):
    from text_to_graph import extract_graph, get_delta, ingest

    persistent = arm == "persistent"
    collection = "eval-paired-" + uuid4().hex if persistent else None
    warmup = "Mira bought a book."
    start_call = time.perf_counter()
    if persistent:
        ingest(warmup, "warmup", 0, collection + "-warmup")
    else:
        extract_graph(warmup)
    first = time.perf_counter()

    from scale import fresh_examples

    examples = fresh_examples(count)
    counts = Counter()
    inputs = []
    for source, text in examples:
        inputs.append((source, counts[source], text))
        counts[source] += 1
    outputs = []
    latencies = []
    start_warm = time.perf_counter()
    for source, sequence, text in inputs:
        before = time.perf_counter()
        result = (
            ingest(text, source, sequence, collection)
            if persistent
            else extract_graph(text)
        )
        latencies.append(time.perf_counter() - before)
        outputs.append(result)
    wall = time.perf_counter() - start_warm

    rows = []
    offsets = Counter()
    read_times = []
    for (source, sequence, text), output, duration in zip(inputs, outputs, latencies):
        if persistent:
            (delta_id,) = output["delta_ids"]
            before = time.perf_counter()
            delta = get_delta(delta_id)
            read_times.append(time.perf_counter() - before)
            segment = dict(delta["segment"])
            start = segment["start"] - offsets[source]
            end = segment["end"] - offsets[source]
            if delta["text"] != text[start:end] or (
                delta["source_id"],
                delta["sequence"],
            ) != (source, sequence):
                raise AssertionError("Delta source does not match input")
            segment.update(start=start, end=end)
        else:
            (native,) = output.segments
            segment = asdict(native)
            delta_id = None
            if output.source.text() != text:
                raise AssertionError("Parser source does not match input")
        offsets[source] += len(text)
        rows.append(
            {
                "source": source,
                "sequence": sequence,
                "text": text,
                "seconds": duration,
                "delta_id": delta_id,
                "status": segment["status"],
                "segment_sha256": digest(segment),
            }
        )
    return {
        "arm": arm,
        "collection": collection,
        "process_to_first_seconds": first - launched,
        "first_call_seconds": first - start_call,
        "warm_seconds": wall,
        "segments_per_second": count / wall,
        "p50_seconds": median(latencies),
        "p95_seconds": p95(latencies),
        "readback_seconds": read_times,
        "rows": rows,
    }


def run_arm(arm, count, listener_pids, directory):
    output = directory / "worker.json"
    swap_before = subprocess.check_output(
        ["sysctl", "-n", "vm.swapusage"], text=True
    ).strip()
    launched = time.perf_counter()
    command = [
        sys.executable,
        __file__,
        "--arm",
        arm,
        "--count",
        str(count),
        "--launched",
        str(launched),
        "--output",
        str(output),
    ]
    peak = {"client": 0, "neo4j": 0, "simultaneous": 0}
    with subprocess.Popen(command) as proc:
        pids = [str(proc.pid), *listener_pids]
        while proc.poll() is None:
            sample = subprocess.run(
                ["ps", "-o", "pid=,rss=", "-p", ",".join(pids)],
                capture_output=True,
                text=True,
                check=False,
            )
            rss = {
                pid: int(kib) / 1024
                for pid, kib in (line.split() for line in sample.stdout.splitlines())
            }
            client = rss.get(str(proc.pid), 0)
            neo4j = sum(rss.get(pid, 0) for pid in listener_pids)
            peak["client"] = max(peak["client"], client)
            peak["neo4j"] = max(peak["neo4j"], neo4j)
            peak["simultaneous"] = max(peak["simultaneous"], client + neo4j)
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
    result = json.loads(output.read_text())
    result.update(
        peak_sampled_rss_MiB=peak,
        system_swap_start=swap_before,
        system_swap_end=subprocess.check_output(
            ["sysctl", "-n", "vm.swapusage"], text=True
        ).strip(),
    )
    return result


def summarize(runs):
    reference = runs[0]["rows"]
    for run in runs:
        if [(r["source"], r["sequence"], r["text"]) for r in run["rows"]] != [
            (r["source"], r["sequence"], r["text"]) for r in reference
        ]:
            raise ValueError("Workloads differ across arms")
    scores = {}
    for arm in ("parser", "persistent"):
        group = [r for r in runs if r["arm"] == arm]
        times = [row["seconds"] for run in group for row in run["rows"]]
        wall = sum(r["warm_seconds"] for r in group)
        scores[arm] = {
            "observations": len(times),
            "warm_seconds": wall,
            "segments_per_second": len(times) / wall,
            "mean_seconds": sum(times) / len(times),
            "p50_seconds": median(times),
            "p95_seconds": p95(times),
        }
    paired_means = []
    for i in range(len(reference)):
        per_arm = {
            arm: sum(r["rows"][i]["seconds"] for r in runs if r["arm"] == arm) / 2
            for arm in scores
        }
        paired_means.append(per_arm["persistent"] - per_arm["parser"])
    reads = [s for r in runs for s in r["readback_seconds"]]
    order_pairs = []
    for indices in ((0, 1), (2, 3)):
        pair = {runs[i]["arm"]: runs[i]["warm_seconds"] for i in indices}
        order_pairs.append(
            {
                "run_numbers": [i + 1 for i in indices],
                "added_seconds_per_input": (pair["persistent"] - pair["parser"])
                / len(reference),
            }
        )
    return {
        "arms": scores,
        "distinct_inputs": len(reference),
        "sources": len({r["source"] for r in reference}),
        "identical_native_segments": sum(
            len({r["rows"][i]["segment_sha256"] for r in runs}) == 1
            for i in range(len(reference))
        ),
        "mean_added_seconds": sum(paired_means) / len(paired_means),
        "median_paired_added_seconds": median(paired_means),
        "throughput_change": scores["persistent"]["segments_per_second"]
        / scores["parser"]["segments_per_second"]
        - 1,
        "order_pairs": order_pairs,
        "readback_p50_seconds": median(reads),
        "readback_p95_seconds": p95(reads),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=32)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument(
        "--replay-from",
        type=Path,
        help="time the resolver and writer using graphs from a previous paired run",
    )
    cli.add_argument("--arm", choices=["parser", "persistent"], help=argparse.SUPPRESS)
    cli.add_argument("--launched", type=float, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.count < 1:
        cli.error("--count must be positive")
    if args.replay_from:
        result = replay_resolution(args.replay_from)
    elif args.arm:
        result = worker(args.arm, args.count, args.launched)
    else:
        from dotenv import dotenv_values

        uri = (
            os.environ.get("NEO4J_URI")
            or dotenv_values(".env").get("NEO4J_URI")
            or "bolt://localhost:7687"
        )
        port = urlsplit(uri).port or 7687
        pids = sorted(
            set(
                subprocess.check_output(
                    ["lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], text=True
                ).split()
            )
        )
        runs = []
        with TemporaryDirectory() as tmp:
            for arm in ("parser", "persistent", "persistent", "parser"):
                print(f"Starting {arm} ({len(runs) + 1}/4)", flush=True)
                run = run_arm(arm, args.count, pids, Path(tmp))
                runs.append(run)
                print(
                    f"Finished {arm} in {run['warm_seconds']:.2f} warmed seconds",
                    flush=True,
                )
        result = {"summary": summarize(runs), "runs": runs}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
