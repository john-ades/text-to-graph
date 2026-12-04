"""Exercise the production revision index with thousands of same-source, same-event competitors."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from pruning import frozen_segments
from revisions import timing

from text_to_graph.encoders import encoders
from text_to_graph.graph import Segment, SemanticGraph
from text_to_graph.identity import Mention, prepare
from text_to_graph.ingestion import ingest_passage
from text_to_graph.references import OPTION_LOOKUP, SPAN_OPTION_LOOKUP
from text_to_graph.store import Store, configured_store, key


def run(cache, version=3):
    cfg = configured_store()
    store = Store(cfg.driver, cfg.database)
    store.resolver_version = version
    raw = [
        "A cup hit a bowl.",
        "It cracked.",
        "Only the cup cracked in that collision.",
    ]
    segments = frozen_segments([{"context": t, "probe": t} for t in raw], cache)

    def parser(t, ident, a, b):
        return replace(segments[t], start=a, end=b)

    col = "eval-reference-scale-" + uuid4().hex
    models = encoders()
    source = "story"
    for seq, t in enumerate(raw[:2]):
        original = ingest_passage(
            store, t, source, seq, col, models=models, parser=parser
        )["delta_ids"][0]
    seed = "A brick struck a tile."

    def seed_parser(t, ident, a, b):
        return Segment(
            ident,
            a,
            b,
            "ok",
            SemanticGraph.from_penman(
                "(s / strike-01 :ARG0 (b / brick) :ARG1 (t / tile))", ident
            ),
        )

    seed_id = ingest_passage(
        store, seed, source, 2, col, models=models, parser=seed_parser
    )["delta_ids"][0]
    with store.session() as s:
        evidence = s.execute_read(store.read, seed_id)
        distractors = [m["id"] for m in evidence["mentions"]]
        assert len({m["decisions"][0]["entity"] for m in evidence["mentions"]}) == 2
        initial = s.execute_read(store.read, original)
        wanted = s.run(
            """MATCH (e:TTGEntity {collection:$c,kind:'cup'}) RETURN e.id""", c=col
        ).single()[0]
    word = raw[1]
    clue = raw[2]
    seq = 3
    gap = 1
    probes = []

    # Precomputed native graphs and candidate mentions isolate storage/index cost.
    def fill(tx, seq, count):
        text = " ".join([word] * count)
        pid, sid, base, _, _ = store.begin(tx, col, source, seq, text)
        for i in range(count):
            offset = base + i * (len(word) + 1)
            ident = f"s{i + 1}"
            segment = Segment(
                ident,
                offset,
                offset + len(word),
                "ok",
                SemanticGraph.from_penman("(c / crack-02 :ARG1 (i / it))", ident),
            )
            mention = Mention(
                ident + ".i", 0, 2, "It", "it", False, False, word, recent=distractors
            )
            if version == 4:
                mention.anchor = ident + ".span-0-2"
                mention.head = mention.primary = (0, 2)
                mention.proposals = ["pronoun"]
                mention.roles = [0]
                mention.unary = "crack/subject/VBD"
            store.append(
                tx,
                col,
                sid,
                pid,
                seq,
                i,
                segment,
                [mention],
                coref=True,
                dense=False,
                raw=word,
            )
        store.finish(tx, col, sid, pid, seq, count)

    with store.session() as s:
        for target in (1, 8, 100, 10000):
            while gap < target:
                n = min(100, target - gap)
                s.execute_write(fill, seq, n)
                seq += 1
                gap += n
            times = []
            for i in range(6):
                with s.begin_transaction() as tx:
                    start = perf_counter()
                    pid, sid, base, _, _ = store.begin(tx, col, source, seq, clue)
                    seg = parser(clue, "s1", base, base + len(clue))
                    history = store.history(tx, sid, seq, 0)
                    prepared = prepare(
                        seg,
                        clue,
                        history,
                        models,
                        revisable=True,
                        span_grounded=version == 4,
                    )
                    did = store.append(
                        tx, col, sid, pid, seq, 0, seg, prepared, raw=clue
                    )
                    store.finish(tx, col, sid, pid, seq, 1)
                    elapsed = perf_counter() - start
                    read = store.read(tx, original)["mentions"][0]["resolution"]
                    examined = tx.run(
                        "MATCH (d:TTGDelta {id:$id}) RETURN d.references_examined",
                        id=did,
                    ).single()[0]
                    assert read["entity"] == wanted and read["revision"] == 1, (
                        target,
                        read,
                    )
                    tx.rollback()
                    if i:
                        times.append(elapsed)
            assert initial == s.execute_read(store.read, original)
            profile = (
                s.run(
                    "PROFILE "
                    + (SPAN_OPTION_LOOKUP if version == 4 else OPTION_LOOKUP),
                    unary="crack/subject/VBD",
                    alias=key(col, "cup"),
                    identifier="",
                    ns="",
                    event="crack:ARG1",
                    frame="crack-02",
                    verb="cracked",
                    sid=key(col, source),
                    did="observer",
                )
                .consume()
                .profile
            )

            def hits(plan):
                return plan.get("dbHits", 0) + sum(
                    hits(child) for child in plan.get("children", [])
                )

            row = dict(
                gap=gap,
                other_pending=gap - 1,
                references_returned=examined,
                lookup_db_hits=hits(profile),
                **timing(times),
            )
            probes.append(row)
            print(row, flush=True)
    return {
        "collection": col,
        "probes": probes,
        "scope": "Five warm rolled-back production transactions per checkpoint, including resolution, excluding parsing and durable commit.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--version", type=int, choices=(3, 4), default=3)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.cache, a.version), indent=2) + "\n")
