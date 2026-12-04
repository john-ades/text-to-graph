"""Prepare, evaluate and score a separately frozen, source-balanced precision cohort."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from grounding_dev import evaluate, parse
from grounding_scorecard import sample_acceptances, source_precision


def load(cohort, prior):
    docs = json.loads(cohort.read_text())["splits"]["precision"]
    study = json.loads(prior.read_text())
    previous = {d["source"] for split in study["splits"].values() for d in split}
    sources = [d["source"] for d in docs]
    if previous.intersection(sources) or len(sources) != len(set(sources)):
        raise ValueError(
            "Precision cohort overlaps earlier sources or contains duplicates"
        )
    if {d["genre"] for d in docs} != {"literary", "dialogue", "factual", "technical"}:
        raise ValueError("All four genres must be represented")
    return docs, study["release"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("parse", "evaluate", "score"))
    for name in ("cohort", "prior", "cache", "predictions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    docs, protocol = load(args.cohort, args.prior)
    fingerprint = sha256(args.cohort.read_bytes()).hexdigest()
    if args.mode == "parse":
        parse(docs, args.cache)
    elif args.mode == "evaluate":
        evaluate(docs, args.cache, args.predictions, fingerprint)
    else:
        result = json.loads(args.predictions.read_text())
        if result["manifest_sha256"] != fingerprint or set(result["streams"]) != {
            d["doc"] for d in docs
        }:
            raise ValueError("Predictions do not cover the frozen cohort")
        samples = sample_acceptances(result, docs)
        looks = source_precision(samples, protocol)
        accepted = [
            link for s in result["streams"].values() for link in s["arms"]["4"]["links"]
        ]
        pooled = (
            sum(link["correct"] for link in accepted) / len(accepted) if accepted else 0
        )
        args.output.write_text(
            json.dumps(
                {
                    "manifest_sha256": fingerprint,
                    "prior_manifest_sha256": sha256(
                        args.prior.read_bytes()
                    ).hexdigest(),
                    "source_count": len(docs),
                    "accepted": len(accepted),
                    "pooled_precision": pooled,
                    "balanced_acceptances": len(samples),
                    "looks": looks,
                    "eligible": pooled >= protocol["minimum_pooled_precision"]
                    and any(x["passed"] for x in looks),
                    "samples": samples,
                },
                indent=2,
            )
            + "\n"
        )
