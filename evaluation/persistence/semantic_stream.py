"""Replay complete GUM documents in order through a single growing graph per arm."""

import argparse
import itertools
import json
import re
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from grounding_corpus import gum_sentence
from grounding_dev import parse, write
from pruning import frozen_segments

from text_to_graph.encoders import encoders
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import Store, configured_store


def corpus(manifest):
    frozen = json.loads(manifest.read_text())
    origins = {d["doc"]: d["source"] for d in frozen["splits"]["locked"]}
    docs = {}
    for filename, digest in frozen["inputs"].items():
        raw = Path(filename).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Corpus changed: {filename}")
        for doc in re.split(r"(?=^# newdoc id = )", raw.decode(), flags=re.MULTILINE):
            name = doc.splitlines()[0].removeprefix("# newdoc id = ") if doc else ""
            if name not in origins:
                continue
            sentences = []
            for block in doc.split("\n\n"):
                line = re.search(r"^# text = (.+)$", block, re.MULTILINE)
                if line:
                    sentences.append(
                        gum_sentence(block)
                        or {"text": line[1], "mentions": [], "annotations": []}
                    )
            docs[name] = {"doc": name, "source": origins[name], "sentences": sentences}
    return docs


def choose_pair(documents):
    # A pre-outcome cost-bounded first replay with an opportunity for cross-source linking.
    titles = {
        k: {
            a["identity"]
            for s in doc["sentences"]
            for a in s["annotations"]
            if a["identity"]
        }
        for k, doc in documents.items()
    }
    pairs = [
        (a, b)
        for a, b in itertools.combinations(sorted(titles), 2)
        if titles[a] & titles[b]
    ]
    return min(
        pairs,
        key=lambda pair: (sum(len(documents[n]["sentences"]) for n in pair), pair),
    )


def replay(docs, segments, version, cfg, models, *, store=None, controls=True):
    store = store or Store(cfg.driver, cfg.database)
    store.resolver_version = (
        5 if version in {"profile", "local", "alternatives"} else int(version)
    )
    store.v5_policy = (
        "alternatives" if version in {"local", "alternatives"} else "baseline"
    )
    store.cross_source_readings = version != "local"
    store.verify_profiles_only = version == "profile"
    col = f"semantic-stream-{version}-{uuid4().hex}"
    receipts = []
    for i in range(max(len(d["sentences"]) for d in docs)):
        for doc in docs:
            if i >= len(doc["sentences"]):
                continue
            sent = doc["sentences"][i]
            raw = sent["text"]

            def parser(t, _ident, a, b):
                return replace(segments[t], start=a, end=b)

            rid = ingest_passage(
                store,
                raw,
                doc["doc"],
                i,
                col,
                parser=parser,
                models=models,
                spans=[(0, len(raw))],
            )
            receipts.append((rid["delta_ids"][0], doc["doc"], i, sent))
        print(version, i + 1, flush=True)
    with store.session() as session:
        observations = []
        for did, name, i, sent in receipts:
            saved = session.execute_read(store.read, did)
            annotations = {tuple(a["span"]): a for a in sent["annotations"]}
            for m in saved["mentions"]:
                a = annotations.get((m["start"], m["end"]))
                observations.append(
                    {
                        "doc": name,
                        "sentence": i,
                        "mention": m["id"],
                        "delta": did,
                        "primary": m.get("primary_id"),
                        "span": [m["start"], m["end"]],
                        "surface": m["surface"],
                        "annotation": a,
                        "quotation": m.get("quotation"),
                        "source_start": m["source_start"],
                        "decisions": m["decisions"],
                    }
                )
    # Inject unrelated namesakes only after the authentic documents are committed.
    from compare import metrics
    from compare import replay as homonyms

    streams = json.loads(Path(__file__).with_name("streams.json").read_text())
    control_results = {}
    for split in ("dev", "test") if controls else ():
        rows = homonyms(
            store,
            models,
            [s for s in streams if s["split"] == split],
            "dense",
            None,
            None,
            collection=col,
        )
        control_results[split] = {"metrics": metrics(rows), "rows": rows}
    return {
        "collection": col,
        "observations": observations,
        "homonym_controls": control_results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "parse", "evaluate"))
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--all-sources", action="store_true")
    p.add_argument(
        "--arms",
        nargs="+",
        choices=("4", "profile", "5", "local", "alternatives"),
        default=["4", "profile", "5"],
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cohort = args.out / "cohort.json"
    cache = args.out / "parses.json"
    if args.mode == "prepare":
        docs = corpus(args.manifest)
        selected = sorted(docs) if args.all_sources else choose_pair(docs)
        write(cohort, [docs[name] for name in selected])
        print([(n, len(docs[n]["sentences"])) for n in selected])
    else:
        import torch

        torch.set_num_threads(3)
        docs = json.loads(cohort.read_text())
        if args.mode == "parse":
            parse(docs, cache)
        else:
            seg = frozen_segments(
                [
                    {"context": s["text"], "probe": s["text"]}
                    for d in docs
                    for s in d["sentences"]
                ],
                cache,
            )
            cfg = configured_store()
            try:
                models = encoders()
                for v in args.arms:
                    write(args.out / f"v{v}.json", replay(docs, seg, v, cfg, models))
            finally:
                cfg.driver.close()
