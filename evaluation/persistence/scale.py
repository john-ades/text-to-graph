"""Replay cached AMRs through the production writer with growing, distinct distractor profiles."""

import argparse
import json
import time
from collections import Counter
from math import ceil
from pathlib import Path
from uuid import uuid4

import torch

from text_to_graph.encoders import encoders
from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.identity import aligned_mentions, choose, prepare
from text_to_graph.ingestion import ingest_passage
from text_to_graph.pipeline import sentence_spans
from text_to_graph.store import configured_store


def fresh_examples(count):
    """Return the ordered workload shared by the historical and paired benchmarks."""
    root = Path(__file__).resolve().parents[1] / "specialists"
    examples = []
    seen = set()
    for doc in json.loads((root / "corpus.json").read_text()):
        if doc["lang"] != "en":
            continue
        for sentence in doc["segments"]:
            if (
                sentence in seen
                or len(sentence.split()) > 40
                or len(list(sentence_spans(sentence))) != 1
            ):
                continue
            seen.add(sentence)
            examples.append((doc["id"], sentence))
    if count > len(examples):
        raise ValueError(f"Available distinct one-segment inputs: {len(examples)}")
    return examples[:count]


def fresh_stream(count):
    """Measure normal text ingestion on distinct archived English sentences."""
    examples = fresh_examples(count)
    store = configured_store()
    col = "eval-throughput-" + uuid4().hex
    ingest_passage(store, "Mira bought a book.", "warmup", 0, col + "-warmup")
    sequences = Counter()
    timings = []
    ids = []
    started = time.perf_counter()
    for source, text in examples:
        before = time.perf_counter()
        receipt = ingest_passage(store, text, source, sequences[source], col)
        timings.append(time.perf_counter() - before)
        ids.extend(receipt["delta_ids"])
        sequences[source] += 1
    wall = time.perf_counter() - started
    with store.session() as session:
        statuses = Counter(
            session.execute_read(store.read, did)["segment"]["status"] for did in ids
        )
    return {
        "segments": len(ids),
        "seconds": wall,
        "segments_per_second": len(ids) / wall,
        "p95_seconds": sorted(timings)[ceil(0.95 * len(timings)) - 1],
        "statuses": dict(statuses),
        "collection": col,
    }


class CachedProfiles:
    def __init__(self, vectors):
        self.profiles = vectors

    def vectors(self, texts):
        return [
            self.profiles[
                t.removeprefix(
                    "Represent this sentence for searching relevant passages: "
                )
            ]
            for t in texts
        ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gaps", type=int, nargs="+", default=[1, 100, 10000])
    p.add_argument(
        "--fresh",
        type=int,
        help="measure this many distinct fresh sentences after model warm-up",
    )
    args = p.parse_args()
    if args.fresh is not None:
        if args.fresh < 1:
            p.error("--fresh must be positive")
        print(json.dumps(fresh_stream(args.fresh)), flush=True)
        return
    if min(args.gaps) < 1:
        p.error("gaps must be positive")
    torch.set_num_threads(3)
    c = "eval-scale-" + uuid4().hex
    store = configured_store()
    models = encoders()
    elapsed = []

    def parse(text, ident, a, b):
        if "registered" in text:
            name = text.split(" [")[0]
            notation = f'(v / vessel :name (n / name :op1 "{name}"))'
        elif "Oriole" in text:
            notation = '(v / vessel :name (n / name :op1 "Oriole"))'
        else:
            notation = "(v / vessel)"
        return Segment(ident, a, b, "ok", SemanticGraph.from_penman(notation, ident))

    def commit(text, source, seq, encoder):
        start = time.perf_counter()
        r = ingest_passage(
            store, text, source, seq, c, parser=parse, models=encoder, coref=False
        )
        return r["delta_ids"][0], time.perf_counter() - start

    did, _ = commit(
        "Oriole charted the brackish Kestrel estuary.", "registry", 0, models
    )
    with store.session() as s:
        original = s.execute_read(store.read, did)
    expected = original["mentions"][0]["decisions"][0]["entity"]
    total = 0
    probes = []
    # Use a read-only probe at each distance so earlier probes cannot teach the graph the answer.
    for gap in sorted(set(args.gaps)):
        while total < gap:
            batch = [
                f"Skiff {i} [fleet:V{i}] registered a river crossing."
                for i in range(total, min(gap, total + 64))
            ]
            desc = [
                aligned_mentions(parse(t, "s1", 0, len(t)), t)[0].description
                for t in batch
            ]
            cached = CachedProfiles(dict(zip(desc, models.vectors(desc))))
            for t in batch:
                # Scoped registrations use only the profile vector in the writer.
                _, cost = commit(t, "traffic", total, cached)
                elapsed.append(cost)
                total += 1
        t = "The vessel that charted the brackish Kestrel estuary returned."
        m = prepare(parse(t, "s1", 0, len(t)), t, [], models, coref=False)[0]
        with store.session() as s:
            pool = s.execute_read(store.candidates, c, m, set(), set())
            selected = choose(m, pool, set())
            chosen = next(
                (candidate for candidate in pool if candidate["id"] == selected[1]), {}
            )
            source_delta = chosen.get("first_delta")
            verified = (
                s.execute_read(store.read, source_delta) if source_delta else None
            )
        ids = [x["id"] for x in pool]
        probes.append(
            {
                "gap": gap,
                "rank": ids.index(expected) + 1 if expected in ids else None,
                "action": selected[0],
                "reason": selected[2],
                "selected_entity": selected[1],
                "correct": selected[0] == "link" and selected[1] == expected,
                "source_delta": source_delta,
                "source_text": verified["text"] if verified else None,
                "evidence": source_delta == did
                and verified is not None
                and verified["text"] == original["text"],
            }
        )
        print(json.dumps(probes[-1]), flush=True)
    with store.session() as s:
        registrations = (
            s.run(
                "MATCH (e:TTGEntity {collection:$col, namespace:'fleet'}) "
                "RETURN count(e) AS entities, count(DISTINCT e.identifier) AS identifiers",
                col=c,
            )
            .single()
            .data()
        )
    print(
        json.dumps(
            {
                "segments": total,
                "registrations": registrations,
                "expected_entity": expected,
                "probe_text": t,
                "cached_segments_per_second": total / sum(elapsed),
                "p95_cached_seconds": sorted(elapsed)[int(0.95 * (total - 1))],
                "probes": probes,
                "collection": c,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
