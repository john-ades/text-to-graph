"""Freeze unsampled source windows for paired evaluation before reading any predictions."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize

from grounding_corpus import STRATA, digest, gum, litbank


def freeze(manifest, lit, count):
    base = json.loads(manifest.read_text())
    previous = {d["source"] for docs in base["splits"].values() for d in docs}
    paths = [Path(n) for n in base["inputs"]]
    for p in paths:
        if sha256(p.read_bytes()).hexdigest() != base["inputs"][str(p)]:
            raise ValueError(f"Source digest mismatch: {p}")
    pool = sorted(
        (d for d in [*litbank(lit), *gum(paths)] if d),
        key=lambda d: digest("semantic-v5/" + d["doc"]),
    )
    selected = []
    for genre in STRATA:
        group = []
        for d in pool:
            if d["genre"] == genre and d["source"] not in previous:
                group.append(d)
                previous.add(d["source"])
                if len(group) == count:
                    break
        if len(group) != count:
            raise ValueError(f"Insufficient independent {genre} sources")
        selected.extend(group)
    return {
        **base,
        "parent_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "splits": {"fresh": selected},
    }


def freeze_precision(path, priors):
    from text_to_graph.pipeline import sentence_spans

    previous = [json.loads(p.read_text()) for p in priors]
    seen = {
        d["source"] for old in previous for docs in old["splits"].values() for d in docs
    }
    names = {
        d["doc"] for old in previous for docs in old["splits"].values() for d in docs
    }
    documents = []

    def fingerprint(sentences):
        text = " ".join(s["text"] for s in sentences)
        return digest(" ".join(normalize("NFKC", text).casefold().split()))

    fingerprints = {
        fingerprint(d["sentences"])
        for old in previous
        for docs in old["splits"].values()
        for d in docs
    }
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        origin, name, genre = (d[k] for k in ("source", "doc", "genre"))
        if (
            not origin
            or not name
            or origin in seen
            or name in names
            or genre not in STRATA
        ):
            raise ValueError(f"Duplicate or invalid source record {name}")
        spans = [{"text": d["text"][a:b]} for a, b in sentence_spans(d["text"])]
        text_id = fingerprint(spans)
        if not spans or text_id in fingerprints:
            raise ValueError(f"Empty or duplicate text in {name}")
        seen.add(origin)
        names.add(name)
        fingerprints.add(text_id)
        documents.append(
            {"source": origin, "doc": name, "genre": genre, "sentences": spans}
        )
    if {d["genre"] for d in documents} != set(STRATA):
        raise ValueError("All four source genres are required")
    return {
        "splits": {"precision": documents},
        "release": previous[0]["release"],
        "inputs": {str(p): sha256(p.read_bytes()).hexdigest() for p in [path, *priors]},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", type=Path, nargs="+", required=True)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--litbank", type=Path)
    choice.add_argument("--precision-sources", type=Path)
    p.add_argument("--per-genre", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.litbank and len(args.prior) != 1:
        p.error("Paired holdout sampling expects the original GUM/LitBank manifest")
    manifest = (
        freeze_precision(args.precision_sources, args.prior)
        if args.precision_sources
        else freeze(args.prior[0], args.litbank, args.per_genre)
    )
    with args.out.open("x") as f:
        json.dump(manifest, f, ensure_ascii=False)
