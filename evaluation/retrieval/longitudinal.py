"""Compare graph search and the writer's entity decisions on past-only memory snapshots."""

import argparse
import json
import logging
import re
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from text_to_graph.graph import Attribute, Edge, Node, Segment, SemanticGraph
from text_to_graph.pipeline import parse_sentence
from text_to_graph.setup import MODEL, REVISION


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def parse(manifest, path):
    existing = (
        json.loads(path.read_text())
        if path.exists()
        else {"model": MODEL, "revision": REVISION, "segments": {}}
    )
    assert (existing["model"], existing["revision"]) == (MODEL, REVISION)
    texts = list(
        dict.fromkeys(r["text"] for r in manifest["anchors"] + manifest["cases"])
    )
    known = existing["segments"]
    for cache in [
        *sorted(Path("build/v5-alternatives").glob("pair-*/parses.json")),
        *sorted(Path("build/identity-v5").glob("*/parses.json")),
        Path("build/grounding-v4/parses.json"),
    ]:
        if not cache.exists():
            continue
        data = json.loads(cache.read_text())
        if (data.get("model"), data.get("revision")) != (MODEL, REVISION):
            continue
        for text in texts:
            if text in data["segments"] and text not in known:
                saved = data["segments"][text]
                if (
                    saved["id"] == "s1"
                    and saved["start"] == 0
                    and saved["end"] == len(text)
                ):
                    known[text] = saved
    write(path, existing)
    for i, text in enumerate(texts):
        if text not in known:
            known[text] = asdict(parse_sentence(text, "s1", 0, len(text)))
            write(path, existing)
        print("parsed", i + 1, len(texts), known[text]["status"], flush=True)


def segment(data):
    raw = data.copy()
    g = raw.pop("graph")
    graph = (
        None
        if g is None
        else SemanticGraph(
            g["root"],
            [Node(**n) for n in g["nodes"]],
            [Edge(**e) for e in g["edges"]],
            [Attribute(**a) for a in g["attributes"]],
        )
    )
    return Segment(**raw, graph=graph)


def args_parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["parse", "evaluate"])
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--collection", required=True)
    return cli


def read_delta(store, did):
    with store.session() as session:
        return session.execute_read(store.read, did)


def find_mention(delta, case):
    """Match the annotated target span, allowing a unique name inside a larger phrase."""
    a, b = case["span"]
    assert delta["text"][a:b] == case["surface"]
    exact = [m for m in delta["mentions"] if (m["start"], m["end"]) == (a, b)]
    if len(exact) == 1:
        return exact[0], "exact"

    def normalize(s):
        return re.sub(
            r"^(?:the|a|an)\s+", "", re.sub(r"['’]s?$", "", s.strip().casefold())
        )

    overlap = [m for m in delta["mentions"] if m["start"] < b and m["end"] > a]
    equivalent = [
        m for m in overlap if normalize(m["surface"]) == normalize(case["surface"])
    ]
    if len(equivalent) == 1:
        return equivalent[0], "boundary"
    inside = [m for m in overlap if a <= m["start"] < m["end"] <= b]
    if len(inside) == 1 and len(overlap) == 1:
        return inside[0], "unique contained"
    return None, "unmatched"


def inspect_mention(delta, case):
    m, method = find_mention(delta, case)
    if m is None:
        return {
            "alignment": method,
            "action": "unobserved",
            "entity": None,
            "candidates": [],
            "node": None,
            "surface": None,
        }
    d = m["decisions"][-1]
    return {
        "alignment": method,
        "action": d["action"],
        "entity": d.get("entity"),
        "candidates": d.get("candidates", []),
        "node": m.get("node"),
        "surface": m["surface"],
        "reason": d["reason"],
    }


def committed(store, col, row, seq, native):
    from text_to_graph.ingestion import ingest_passage

    raw = row["text"]

    def parser(_, ident, a, b):
        assert native.id == ident
        return replace(native, start=a, end=b)

    receipt = ingest_passage(
        store, raw, row["source"], seq, col, parser=parser, spans=[(0, len(raw))]
    )
    return read_delta(store, receipt["delta_ids"][0])


def isolated_decision(store, col, row, native, mentions):
    """Use the real update transaction on this exact prefix. Each probe starts in a new source."""
    source = (
        "branch-"
        + sha256((row["source"] + str(row["span"]) + row["text"]).encode()).hexdigest()
    )
    text = row["text"]
    with store.session() as session, session.begin_transaction() as tx:
        try:
            pid, sid, base, _, complete = store.begin(tx, col, source, 0, text)
            assert not complete and base == 0
            did = store.append(tx, col, sid, pid, 0, 0, native, mentions, raw=text)
            store.finish(tx, col, sid, pid, 0, 1)
            return inspect_mention(store.read(tx, did), row)
        finally:
            tx.rollback()


class FixedSnapshot:
    def __init__(self, collection, revision, records):
        self.collection = collection
        self.value = revision, records

    def snapshot(self, collection):
        assert self.collection == collection
        return self.value


class BatchedVectors:
    def __init__(self, indexed):
        self.indexed = indexed

    def vectors(self, texts):
        return [self.indexed[t] for t in texts]


def registrations(start, end, store, models, col):
    from text_to_graph.identity import aligned_mentions
    from text_to_graph.ingestion import ingest_passage

    roots = [
        "Alder",
        "Birch",
        "Cedar",
        "Dover",
        "Elm",
        "Fern",
        "Glen",
        "Hazel",
        "Ivy",
        "Juniper",
        "Kent",
        "Linden",
        "Maple",
        "North",
        "Oak",
        "Pine",
        "Quartz",
        "Reed",
        "Silver",
        "Thorn",
        "Vale",
        "West",
        "Yew",
    ]
    tails = [
        "bank",
        "brook",
        "cliff",
        "dale",
        "field",
        "ford",
        "gate",
        "grove",
        "hall",
        "hill",
        "lake",
        "land",
        "ley",
        "march",
        "mere",
        "mill",
        "ridge",
        "shore",
        "spring",
        "stead",
        "stone",
        "vale",
        "view",
        "ward",
        "wood",
    ]
    roles = [
        "catalogued paper samples",
        "sorted dispatch envelopes",
        "checked hallway signs",
        "logged receipt numbers",
    ]
    for base in range(start, end, 32):
        batch = []
        for i in range(base, min(base + 32, end)):
            n = i // 2
            surname = roots[(n // len(tails)) % len(roots)] + tails[n % len(tails)]
            tag = "person" if i % 2 == 0 else "vessel"
            label = ("John " if tag == "person" else "Skiff ") + surname
            text = f"{label} [registry:R{i}] {roles[n % 4]}."
            ops = " ".join(
                f":op{j} {json.dumps(w)}" for j, w in enumerate(label.split(), 1)
            )
            g = SemanticGraph.from_penman(f"(v / {tag} :name (n / name {ops}))", "s1")
            seg = Segment("s1", 0, len(text), "ok", g)
            batch.append((i, text, seg))
        descriptions = list(
            dict.fromkeys(
                m.description
                for _, text, seg in batch
                for m in aligned_mentions(seg, text)
            )
        )
        all_text = descriptions + [
            "Represent this sentence for searching relevant passages: " + t
            for t in descriptions
        ]
        cached = BatchedVectors(
            dict(zip(all_text, models.vectors(all_text), strict=True))
        )
        for i, text, seg in batch:

            def parser(_, ident, a, b, seg=seg):
                assert ident == seg.id
                return replace(seg, start=a, end=b)

            ingest_passage(
                store,
                text,
                "registry-" + str(i // 50),
                i % 50,
                col,
                parser=parser,
                spans=[(0, len(text))],
                models=cached,
                coref=False,
            )
        if (base - start) // 32 % 4 == 0:
            print("registrations", base + len(batch), flush=True)


def query_row(
    case, native, prepared, store, col, snapshot, index, models, anchor_rows, k
):
    from text_to_graph.retrieval_search import search_memory_impl
    from text_to_graph.store import key

    tic = perf_counter()
    result = search_memory_impl(
        case["text"],
        col,
        k,
        repository=snapshot,
        index=index,
        models=models,
        parser=lambda _: {"segments": [asdict(native)]},
        kinds=["concept"],
    )
    elapsed = perf_counter() - tic
    assert result["indexed_revision"] == snapshot.value[0]
    outcome = isolated_decision(store, col, case, native, prepared)
    by_eid = defaultdict(set)
    for a in anchor_rows:
        if a["entity"]:
            by_eid[a["entity"]].add(a["identity"])
    gold = case["identity"]
    target_ids = {eid for eid, labels in by_eid.items() if labels == {gold}}
    target_occ = {
        key(a["delta"], a["node"])
        for a in anchor_rows
        if a["identity"] == gold and a["node"]
    }
    all_eids, ranked = [], []
    for h in result["results"]:
        n = h["node"]
        assert h["source_id"] == h["evidence"][0]["source_id"]
        eid = n["entity_id"]
        if eid and eid not in all_eids:
            all_eids.append(eid)
        ranked.append(
            {
                "source": h["source_id"],
                "delta": h["delta_id"],
                "record": h["id"],
                "entity": eid,
                "labels": sorted(by_eid.get(eid, [])),
                "status": h["match_status"],
            }
        )
    seeds = result["diagnostics"]["seeds"]

    def rank(values, allowed):
        return next((i for i, x in enumerate(values, 1) if x in allowed), None)

    return {
        **case,
        "revision": snapshot.value[0],
        "seconds": elapsed,
        "writer": outcome,
        "writer_correct": bool(
            gold and outcome["action"] == "link" and outcome["entity"] in target_ids
        ),
        "writer_wrong": outcome["action"] == "link"
        and outcome["entity"] not in target_ids,
        "writer_pool_rank": rank(outcome["candidates"], target_ids),
        "target_entities": sorted(target_ids),
        "target_occurrences": sorted(target_occ),
        "entity_rank": rank(all_eids, target_ids),
        "witness_rank": next(
            (
                i
                for i, h in enumerate(ranked, 1)
                if h["entity"] in target_ids and h["record"] in target_occ
            ),
            None,
        ),
        "raw_origin_rank": rank([h["record"] for h in ranked], target_occ),
        "first_entity_labels": sorted(by_eid.get(all_eids[0], [])) if all_eids else [],
        "ranked_entity_count": len(all_eids),
        "seed_witness_by_lane": {
            s: bool(target_occ.intersection(ids)) for s, ids in seeds.items()
        },
        "hits": ranked,
    }


def evaluate(args, manifest, cache):
    import torch

    from text_to_graph.encoders import encoders
    from text_to_graph.identity import prepare
    from text_to_graph.retrieval import repository, retrieval_models, search_index
    from text_to_graph.retrieval_worker import Worker

    torch.set_num_threads(3)
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
    col = args.collection
    assert col.startswith("eval-longitudinal-"), "Use a fresh evaluation collection"
    repo, ix, rm = repository(), search_index(), retrieval_models()
    store = repo.store
    store.setup()
    assert store.resolver_version == 1
    wm = encoders()
    worker = Worker(repo, ix, rm)
    native = {raw: segment(g) for raw, g in cache["segments"].items()}

    def decisions(row):
        return prepare(native[row["text"]], row["text"], [], wm, coref=True, dense=True)

    unique_john = next(a for a in manifest["anchors"] if a["identity"] == "john-sail")
    bare = next(c for c in manifest["cases"] if c["text"] == "John")
    single = col + "-one"
    intro = committed(store, single, unique_john, 0, native[unique_john["text"]])
    initial = inspect_mention(intro, unique_john)
    truly = committed(
        store, single, {**bare, "source": "independent-source"}, 0, native["John"]
    )
    actual = inspect_mention(truly, bare)
    write(
        args.work / "one-john.json",
        {
            "introduced": initial,
            "committed_return": actual,
            "intro_delta": intro["delta_id"],
            "probe_delta": truly["delta_id"],
        },
    )
    anchors = []
    sequence = defaultdict(int)
    receipts = {}
    for row in manifest["anchors"]:
        tag = (row["source"], row["text"])
        if tag not in receipts:
            seq = sequence[row["source"]]
            sequence[row["source"]] += 1
            receipts[tag] = committed(store, col, row, seq, native[row["text"]])
        delta = receipts[tag]
        a = {
            **row,
            **inspect_mention(delta, row),
            "delta": delta["delta_id"],
            "order": delta["collection_order"],
        }
        anchors.append(a)
    write(args.work / "anchors.json", anchors)
    print(
        "anchors",
        len(anchors),
        "represented",
        sum(bool(a["entity"]) for a in anchors),
        flush=True,
    )
    prepared = {row["text"]: decisions(row) for row in manifest["cases"]}
    prior_gap = 0
    for gap in manifest["gaps"]:
        path = args.work / f"gap-{gap}.json"
        if path.exists() and json.loads(path.read_text()).get("complete"):
            prior_gap = gap
            continue
        if gap > prior_gap:
            registrations(prior_gap, gap, store, wm, col)
        worker.run_once(col)
        revision, records = repo.snapshot(col)
        progress = repo.progress(col)
        assert (
            not progress["pending"] and progress["indexed_order"] == len(receipts) + gap
        )
        snap = FixedSnapshot(col, revision, records)
        panel = (
            json.loads(path.read_text())
            if path.exists()
            else {
                "gap": gap,
                "revision": revision,
                "order": progress["indexed_order"],
                "points": len(records),
                "rows": [],
            }
        )
        assert panel["revision"] == revision
        for idx, case in enumerate(manifest["cases"]):
            if idx < len(panel["rows"]):
                continue
            row = query_row(
                case,
                native[case["text"]],
                prepared[case["text"]],
                store,
                col,
                snap,
                ix,
                rm,
                anchors,
                manifest["k"],
            )
            panel["rows"].append(row)
            write(path, panel)
            print(
                "probe",
                gap,
                idx + 1,
                len(manifest["cases"]),
                case["surface"],
                row["entity_rank"],
                row["writer"]["action"],
                flush=True,
            )
        assert repo.progress(col)["latest_order"] == progress["indexed_order"], (
            "A query leaked into history"
        )
        panel["complete"] = True
        write(path, panel)
        prior_gap = gap
    # After the controlled prefix comparisons, commit all incoming probes in the specified
    # order. Report whether the writer preserves earlier identities as its own decisions accumulate.
    stream_path = args.work / "durable.json"
    durable = []
    for i, row in enumerate(manifest["cases"]):
        fresh = {**row, "source": "durable-probe-" + str(i)}
        delta = committed(store, col, fresh, 0, native[row["text"]])
        m = inspect_mention(delta, row)
        durable.append(
            {
                **row,
                "delta": delta["delta_id"],
                "order": delta["collection_order"],
                "writer": m,
            }
        )
        write(stream_path, durable)
    print("finished durable stream", len(durable), flush=True)


if __name__ == "__main__":
    args = args_parser().parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    cache = args.work / "parses.json"
    if args.phase == "parse":
        parse(manifest, cache)
    else:
        parses = json.loads(cache.read_text())
        assert (parses["model"], parses["revision"]) == (MODEL, REVISION)
        evaluate(args, manifest, parses)
