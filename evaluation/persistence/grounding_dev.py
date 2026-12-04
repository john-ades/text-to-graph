"""Paired span and causal identity evaluation on a frozen corpus manifest."""

import argparse
import json
import logging
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from pruning import frozen_segments

from text_to_graph.encoders import encoders
from text_to_graph.ingestion import ingest_passage
from text_to_graph.pipeline import parse_sentence
from text_to_graph.setup import MODEL, REVISION
from text_to_graph.store import Store, configured_store, key


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False) + "\n")
    temp.replace(path)


def parse(documents, path):
    saved = (
        json.loads(path.read_text())
        if path.exists()
        else {"model": MODEL, "revision": REVISION, "segments": {}}
    )
    assert (saved["model"], saved["revision"]) == (MODEL, REVISION)
    for doc in documents:
        for sent in doc["sentences"]:
            text = sent["text"]
            if text not in saved["segments"]:
                saved["segments"][text] = asdict(
                    parse_sentence(text, "s1", 0, len(text))
                )
                write(path, saved)
        print(doc["doc"], len(saved["segments"]), flush=True)


def evaluate(documents, cache, output, manifest_hash, versions=("3", "4")):
    import torch

    torch.set_num_threads(3)
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
    segments = frozen_segments(
        [
            {"context": s["text"], "probe": s["text"]}
            for d in documents
            for s in d["sentences"]
        ],
        cache,
    )
    models = encoders()
    cfg = configured_store()
    from identity_oracle import CandidateOracle

    stores = {
        v: (CandidateOracle if v == "oracle" else Store)(cfg.driver, cfg.database)
        for v in versions
    }
    result = {"manifest_sha256": manifest_hash, "streams": {}}
    for doc in documents:
        arms = {}
        for version in versions:
            store = stores[version]
            store.resolver_version = (
                5
                if version in ("phrase", "verifier", "oracle", "local", "alternatives")
                else int(version)
            )
            store.v5_policy = (
                "alternatives" if version in {"local", "alternatives"} else "baseline"
            )
            store.cross_source_readings = version != "local"
            store.phrase_ablation = version != "verifier"
            store.verifier_ablation = version != "phrase"
            collection = "eval-v4-dev-" + uuid4().hex
            past = defaultdict(set)
            counts = Counter()
            links = []
            timing = []
            evidence = []
            opportunities = []
            for i, sent in enumerate(doc["sentences"]):
                if version == "oracle":
                    store.set_prefix(collection, doc, i)
                text = sent["text"]
                gold = {(a, b): c for a, b, c in sent.get("mentions", ())}

                def parser(t, ident, a, b):
                    return replace(segments[t], start=a, end=b)

                start = perf_counter()
                receipt = ingest_passage(
                    store,
                    text,
                    doc["doc"],
                    i,
                    collection,
                    parser=parser,
                    models=models,
                    spans=[(0, len(text))],
                )
                timing.append(perf_counter() - start)
                with store.session() as sess:
                    saved = sess.execute_read(store.read, receipt["delta_ids"][0])
                preds = {(m["start"], m["end"]): m for m in saved["mentions"]}
                counts.update(
                    gold=len(gold),
                    predicted=len(preds),
                    exact=len(gold.keys() & preds.keys()),
                )
                evidence.append(
                    {
                        "delta": receipt["delta_ids"][0],
                        "missed": sorted(gold.keys() - preds.keys()),
                        "spans": [
                            {
                                "start": a,
                                "end": b,
                                "exact": (a, b) in gold,
                                "proposals": m.get("proposals", ["amr"]),
                                "node": m["node"],
                                "alignments": m.get("alignments", []),
                                "primary": m.get("primary_id"),
                                "head": m.get("head"),
                                "reason": m["decisions"][0]["reason"],
                                "quotation": m.get("quotation"),
                                "verification": m["decisions"][0].get("verification"),
                            }
                            for (a, b), m in preds.items()
                        ],
                    }
                )

                # Score against earlier *grounded* mentions. Spans sharing a head
                # cannot provide independent antecedent evidence for each other.
                observed = []
                for span, m in sorted(
                    preds.items(), key=lambda kv: (kv[0][1], kv[0][0])
                ):
                    decision = m["decisions"][0]
                    eid = decision.get("entity")
                    if span in gold and m.get("primary_id") is None:
                        source_chains = {
                            e for e, cids in past.items() if cids == {gold[span]}
                        }
                        source_chains.update(
                            entity
                            for end, cid, entity in observed
                            if end <= span[0] and cid == gold[span]
                        )
                        if source_chains:
                            opportunities.append(
                                {
                                    "sentence": i,
                                    "span": span,
                                    "retrieved": bool(
                                        source_chains.intersection(
                                            decision.get("candidates", [])
                                        )
                                    ),
                                    "selected": eid in source_chains,
                                }
                            )
                    if (
                        eid
                        and m.get("primary_id") is None
                        and decision["action"] == "link"
                    ):
                        antecedents = past.get(eid, set()) | {
                            cid
                            for end, cid, entity in observed
                            if end <= span[0] and entity == eid
                        }
                        correct = span in gold and antecedents == {gold[span]}
                        links.append(
                            {
                                "sentence": i,
                                "span": span,
                                "correct": correct,
                                "quotation_correct": tuple(
                                    x - saved["segment"]["start"]
                                    for x in m["quotation"]
                                )
                                in gold
                                if m.get("quotation")
                                else span in gold,
                                "entity": eid,
                            }
                        )
                        if len(doc["sentences"]) > 2:
                            # Earlier mentions may already have been reassigned. Read
                            # the published identity before this commit, plus initial
                            # decisions on preceding mentions within this sentence.
                            with store.session() as session:
                                links[-1]["witnesses"] = session.run(
                                    """MATCH (d:TTGDelta {source:$sid})-[:TTG_MENTION]->(m:TTGMention)
                                    WHERE m.primary_id IS NULL AND
                                      (d.sequence<$i OR (d.sequence=$i AND m.end<=$start))
                                    MATCH (m)-[:TTG_DECISION]->(r)
                                    WHERE r.commit_order<$ord OR (d.sequence=$i AND r.revision=0)
                                    WITH d,m,r ORDER BY r.revision DESC
                                    WITH d,m,head(collect(r)) AS active WHERE active.entity=$eid
                                    RETURN [d.sequence,m.start,m.end] AS loc ORDER BY d.sequence,m.end,m.start""",
                                    sid=key(collection, doc["doc"]),
                                    i=i,
                                    start=span[0],
                                    ord=saved["collection_order"],
                                    eid=eid,
                                ).value()
                        counts.update(accepted=1, correct=int(correct))
                    if eid and span in gold:
                        observed.append((span[1], gold[span], eid))
                for _, cid, eid in observed:
                    past[eid].add(cid)
            arms[str(version)] = {
                "counts": dict(counts),
                "links": links,
                "seconds": timing,
                "candidate_opportunities": opportunities,
                "evidence": evidence,
            }
        result["streams"][doc["doc"]] = {"genre": doc["genre"], "arms": arms}
        write(output, result)
        print("paired", len(result["streams"]), doc["doc"], flush=True)
    cfg.driver.close()
    configured_store.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("parse", "evaluate"))
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument(
        "--split", choices=("dev", "locked", "fresh", "precision"), default="dev"
    )
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--arms",
        nargs="+",
        choices=(
            "3",
            "4",
            "phrase",
            "verifier",
            "5",
            "oracle",
            "local",
            "alternatives",
        ),
        default=("3", "4"),
    )
    args = p.parse_args()
    documents = json.loads(args.manifest.read_text())["splits"][args.split]
    if args.mode == "parse":
        parse(documents, args.cache)
    elif args.output:
        evaluate(
            documents,
            args.cache,
            args.output,
            sha256(args.manifest.read_bytes()).hexdigest(),
            args.arms,
        )
    else:
        p.error("evaluate requires --output")
