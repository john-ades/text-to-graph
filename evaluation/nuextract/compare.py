"""Run a fresh-process arm against the frozen original-language answers."""

import argparse
import hashlib
import json
import resource
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from shared import KINDS, evaluate

from text_to_graph import pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from held_out import CASES


def cases():
    shared = json.loads((HERE / "shared-cases.json").read_text())
    loans = json.loads((HERE.parents[1] / "tests/loans.json").read_text())
    for lang, specs in shared.items():
        for kind, spec in zip(KINDS, specs, strict=True):
            for hint in (None, lang):
                yield "shared", kind, lang, hint, spec
    for lang, specs in loans.items():
        for i, spec in enumerate(specs):
            yield "loan", str(i), lang, lang, spec
    for name, text, roles, triples in CASES:
        yield (
            "held",
            name,
            {"museum-fr": "fr", "museum-es": "es"}.get(name, "en"),
            None,
            [text, roles, triples],
        )


def grade(suite, kind, spec, g):
    nodes = {n["id"]: n for n in g["nodes"]}
    roles, triples = Counter(), Counter()
    for e in g["edges"]:
        source, target = nodes[e["source"]], nodes[e["target"]]
        if "rule" in e:
            scope = e["scope"]
            triples[
                (
                    source["label"],
                    e["predicate"],
                    target["label"],
                    scope["polarity"],
                    scope["modality"],
                    "reported_by" in scope,
                )
            ] += 1
        elif source["kind"] == "event" and source["canonical_id"]:
            roles[source["canonical_id"], e["predicate"], target["label"]] += 1
    if suite == "held":
        expected_roles, expected_triples = map(Counter, spec[1:])
        return {
            "missing_roles": list((expected_roles - roles).elements()),
            "extra_roles": list((roles - expected_roles).elements()),
            "missing_triples": list((expected_triples - triples).elements()),
            "extra_triples": list((triples - expected_triples).elements()),
        }
    if suite == "shared":
        return {
            "issues": evaluate(kind, spec, g),
            "reversed": kind not in {"visit", "appointment"}
            and ("LOAN", "LENDER", spec[2]) in roles
            and ("LOAN", "BORROWER", spec[1]) in roles,
            "event_triggers": [
                n["label"] for n in nodes.values() if n["kind"] == "event"
            ],
            "predicted_loan": any(n["canonical_id"] == "LOAN" for n in nodes.values()),
        }
    _, lender, borrower, item, polarity = spec
    expected = Counter(
        [
            (lender, "LENT", item, polarity, "asserted", False),
            (borrower, "BORROWED", item, polarity, "asserted", False),
        ]
    )
    return {
        "issues": [] if expected == triples else ["incorrect loan"],
        "reversed": any(t[:3] == (borrower, "LENT", item) for t in triples),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=["gliner", "rules", "nuextract"])
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if (args.arm == "nuextract") != hasattr(pipeline.models, "NUEXTRACT"):
        cli.error("Run this arm with its matching production source and environment")
    if args.arm == "rules":
        pipeline.models.predict_many = lambda items: [{} for _ in items]
    original = pipeline.parse_group
    signature = []

    def observe(lang, group):
        original(lang, group)
        for p in group:
            d = p.doc
            if hasattr(d, "to_json"):
                read = d.to_json()
            else:
                read = (
                    [(s.text, [vars(w) for w in s.words]) for s in d.sents]
                    if d
                    else None
                )
            data = json.dumps(
                [lang, read, p.clusters], sort_keys=True, ensure_ascii=False
            )
            signature.append(hashlib.sha256(data.encode()).hexdigest())

    pipeline.parse_group = observe
    with args.output.open("w", buffering=1) as out:
        for suite, kind, lang, hint, spec in cases():
            signature.clear()
            start = perf_counter()
            g = pipeline.extract_graph(spec[0], language_code=hint).to_dict()
            seconds = perf_counter() - start
            assert all(
                spec[0][s["start"] : s["end"]] == s["text"] for s in g["evidence"]
            )
            stages = [r["stages"] for r in g["profile"]["routes"]]
            row = dict(
                suite=suite,
                kind=kind,
                language=lang,
                mode="explicit" if hint else "auto",
                seconds=round(seconds, 4),
                parse=list(signature),
                route=g["profile"]["language"]["lang"],
                calls=sum(s.get("nuextract", {}).get("calls", 0) for s in stages),
                accepted=sum(s.get("nuextract", {}).get("accepted", 0) for s in stages),
                errors=[
                    (k, v["reason"])
                    for s in stages
                    for k, v in s.items()
                    if v["status"] == "unavailable"
                ],
                rss_mib=round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
                ),
                **grade(suite, kind, spec, g),
            )
            print(json.dumps(row, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
