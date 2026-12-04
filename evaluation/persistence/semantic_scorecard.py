"""Score reviewed identities. Freeze item payloads before reviewers see the decisions."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from grounding_scorecard import source_precision

VERDICTS = {"same", "different", "insufficient"}


def load(path):
    return json.loads(Path(path).read_text())


def decisions(items, a, b, adjudicated=None):
    adjudicated = adjudicated or {}
    if set(a) != set(items) or set(b) != set(items):
        raise ValueError("Each reviewer must label every blind item exactly once")
    result = {}
    for k in items:
        votes = [record[k]["verdict"] for record in (a, b)]
        if any(v not in VERDICTS for v in votes):
            raise ValueError(f"Invalid review label for {k}")
        if votes[0] == votes[1]:
            result[k] = votes[0]
        else:
            if k not in adjudicated:
                raise ValueError(
                    f"Independent adjudication required for disagreement on {k}"
                )
            result[k] = adjudicated[k]["verdict"]
            if result[k] not in VERDICTS:
                raise ValueError(f"Invalid adjudication for {k}")
    return result


def score(index, verdicts, documents):
    by_doc = defaultdict(list)
    all_docs = {d["doc"]: d for d in documents}
    for r in index:
        by_doc[r["doc"]].append(r)
    if not set(by_doc) <= set(all_docs):
        raise ValueError("Unknown document in review")
    correct = sum(verdicts[r["item"]] == "same" for r in index)
    return {
        "sources": len(documents),
        "accepting_sources": len(by_doc),
        "correct": correct,
        "accepted": len(index),
        "supported_per_100_sources": 100 * correct / len(documents),
        "precision": correct / len(index) if index else None,
        "exact": sum(r["exact_correct"] is True for r in index),
        "exact_graded": sum(r["exact_correct"] is not None for r in index),
    }


def paired_yield(old, new, labels):
    """A quote may move. Compare supported decisions by grammatical head in the source."""

    def supported(rows):
        return {
            (r["doc"], r["sentence"], *r["head"])
            for r in rows
            if labels[r["item"]] == "same"
        }

    before, after = supported(old), supported(new)
    missing = sorted(before - after)
    return {
        "preserved": not missing and len(after) >= len(before),
        "lost": missing,
        "gained": sorted(after - before),
        "baseline": len(before),
        "candidate": len(after),
    }


def certify(index, labels, documents, protocol, prior_sources):
    grouped = defaultdict(list)
    seen = set()
    origins = {d["doc"]: d for d in documents}
    if len(origins) != len(documents):
        raise ValueError("Repeated document")
    for d in documents:
        source = d["source"]
        if not source or source in seen or source in prior_sources:
            raise ValueError("Certification must use disjoint independent sources")
        seen.add(source)
    for r in index:
        grouped[r["doc"]].append(r)
    strata = defaultdict(list)
    for name, rows in grouped.items():
        d = origins[name]

        def order(r, name=name):
            return sha256(
                json.dumps([name, r["sentence"], r["span"]]).encode()
            ).hexdigest()

        row = min(rows, key=order)
        strata[d["genre"]].append(
            {
                "source": d["source"],
                "genre": d["genre"],
                "correct": labels[row["item"]] == "same",
            }
        )
    if {d["genre"] for d in documents} != {
        "literary",
        "dialogue",
        "technical",
        "factual",
    }:
        raise ValueError("Missing or unexpected certification genre")
    for rows in strata.values():
        rows.sort(key=lambda r: sha256(r["source"].encode()).hexdigest())
    balanced = [
        r
        for quartet in zip(
            *(strata[g] for g in ("literary", "dialogue", "factual", "technical"))
        )
        for r in quartet
    ]
    summary = score(index, labels, documents)
    looks = source_precision(balanced, protocol)
    return dict(
        **summary,
        evaluation_scope="isolated source collections",
        looks=looks,
        passed=bool(
            summary["precision"]
            and summary["precision"] >= protocol["minimum_pooled_precision"]
            and any(r["passed"] for r in looks)
        ),
    )


if __name__ == "__main__":
    from semantic_review import packet

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "replay", "review-a", "review-b", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--adjudicated", type=Path)
    p.add_argument("--split", default="precision")
    p.add_argument("--arm", default="5")
    p.add_argument("--prior", type=Path, nargs="+")
    args = p.parse_args()
    if args.review_a.samefile(args.review_b):
        p.error("Two independent review files are required")
    manifest = load(args.manifest)
    result = load(args.replay)
    docs = manifest["splits"][args.split]
    if result["manifest_sha256"] != sha256(
        args.manifest.read_bytes()
    ).hexdigest() or set(result["streams"]) != {d["doc"] for d in docs}:
        raise ValueError("Frozen manifest and complete replay required")
    items, index = packet(docs, result, args.arm)
    labels = decisions(
        items,
        load(args.review_a),
        load(args.review_b),
        load(args.adjudicated) if args.adjudicated else None,
    )
    if args.split == "precision":
        if not args.prior:
            p.error("Certification requires prior development and diagnostic manifests")
        prior = {
            d["source"]
            for f in args.prior
            for split in load(f)["splits"].values()
            for d in split
        }
        summary = certify(index, labels, docs, manifest["release"], prior)
    else:
        summary = score(index, labels, docs)
    args.output.write_text(json.dumps(summary, indent=2))
