"""Score production graphs. Run from the repository root with one suite per invocation."""

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from text_to_graph import extract_graph

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nuextract"))
from shared import KINDS, evaluate


def cases(suite):
    if suite in {"shared", "auto"}:
        for lang, entries in json.loads(
            (HERE.parent / "nuextract/shared-cases.json").read_text()
        ).items():
            for kind, spec in zip(KINDS, entries, strict=True):
                yield {"lang": lang, "text": spec[0], "kind": kind, "spec": spec}
    elif suite == "contrasts":
        with (HERE / "contrasts.tsv").open() as f:
            yield from csv.DictReader(f, delimiter="\t")
    elif suite == "coverage":
        for lang, text in json.loads(
            (HERE.parent / "language_samples.json").read_text()
        ).items():
            yield {"lang": lang, "text": text}
    else:
        yield from json.loads((HERE / (suite + ".json")).read_text())


def run(suite):
    totals = Counter()
    by_lang = {}
    times = []
    for r in cases(suite):
        text = r["text"]
        start = perf_counter()
        graph = extract_graph(
            text, language_code=None if suite == "auto" else r["lang"]
        )
        times.append(perf_counter() - start)
        nodes = {n["id"]: n for n in graph.nodes}
        spans = {s["id"]: s for s in graph.evidence}
        token_ids = {t["id"] for t in graph.tokens}
        assert len(token_ids) == len(graph.tokens)
        word_mentions = {
            n["tokens"][0]
            for n in nodes.values()
            if n["kind"] == "mention" and n["form"] == "word"
        }
        for node in nodes.values():
            if node["kind"] == "mention":
                assert node["tokens"] and set(node["tokens"]) <= token_ids
        covered = set()
        for token in graph.tokens:
            if token["pos"] in {
                "NOUN",
                "PROPN",
                "VERB",
                "ADJ",
                "ADV",
                "PRON",
                "NUM",
                "X",
            }:
                assert token["id"] in word_mentions
            span = spans[token["evidence"]]
            covered.update(range(span["start"], span["end"]))
        assert all(c.isspace() or i in covered for i, c in enumerate(text))
        assert all(text[s["start"] : s["end"]] == s["text"] for s in spans.values())
        assert all(
            e["source"] in nodes
            and e["target"] in nodes
            and all(i in spans for i in e["evidence"])
            for e in graph.edges
        )
        c = Counter(cases=1)

        def extent(n, evidence=spans):
            s = evidence[n["evidence"][0]]
            return s["start"], s["end"]

        diagnostics = {}
        if suite in {"shared", "auto"}:
            issues = evaluate(r["kind"], r["spec"], graph.to_dict())
            diagnostics["issues"] = issues
            c["complete"] = int(not issues)
            if r["kind"] not in {"statement", "visit", "appointment"}:
                c["focus_complete"] = int(not issues)
                c["unsupported"] = int("unsupported assertion" in issues)
        elif suite == "contrasts":
            expected = (
                Counter(r["content_links"].casefold().split("|"))
                if r["content_links"]
                else Counter()
            )
            actual = Counter(
                (
                    nodes[e["source"]]["label"] + ">" + nodes[e["target"]]["label"]
                ).casefold()
                for e in graph.edges
                if e["predicate"] == "CONTENT" and nodes[e["target"]]["kind"] == "event"
            )
            c.update(
                link_hits=(actual & expected).total(),
                extra_links=(actual - expected).total(),
                expected_links=expected.total(),
            )
            loans = [n for n in nodes.values() if n["canonical_id"] == "LOAN"]
            c["loan_correct"] = int(bool(loans) == bool(r["loans"]))
            if r["case"] == "nominal":
                c["nominal_hits"] = int(
                    any(
                        n.get("reader") == "nuextract"
                        and n["label"].casefold()
                        == r["predicates"].split("|")[-1].casefold()
                        for n in nodes.values()
                    )
                )
        elif suite == "news":
            pairs = [
                (extent(nodes[e["source"]]), extent(nodes[e["target"]]))
                for e in graph.edges
                if e["predicate"] in {"ACTIVITY", "CONTENT"}
                and nodes[e["target"]]["kind"] == "event"
            ]
            for endpoints in r["gold"]:
                c["expected_links"] += 1
                c["link_hits"] += any(
                    all(
                        any(a < y and x < b for x, y in gold)
                        for (a, b), gold in zip(pair, endpoints, strict=True)
                    )
                    for pair in pairs
                )
        elif suite in {"blind-nouns", "nominal-contrasts"}:
            got = {
                extent(n)
                for n in nodes.values()
                if n.get("reader") == "nuextract" and n["kind"] == "event"
            }
            gold = [set(map(tuple, spans)) for spans in r["gold"]]
            diagnostics["nominal_predictions"] = [text[a:z] for a, z in sorted(got)]
            c.update(
                predicted=len(got),
                expected=len(gold),
                hits=sum(bool(g & got) for g in gold),
            )
        elif suite == "transfers":
            actual = [
                n["canonical_id"]
                for n in nodes.values()
                if n["canonical_id"] in {"LOAN", "SALE", "GIFT"}
            ]
            roles = Counter(
                (e["predicate"], nodes[e["target"]]["label"])
                for e in graph.edges
                if nodes[e["source"]]["canonical_id"] in {"SALE", "GIFT", "LOAN"}
                and e["predicate"]
                in {
                    "BUYER",
                    "SELLER",
                    "GOODS",
                    "GIVER",
                    "ITEM",
                    "RECIPIENT",
                    "LENDER",
                    "BORROWER",
                }
            )
            wanted = Counter(r["roles"].items())
            c.update(
                expected_roles=wanted.total(),
                role_hits=(wanted & roles).total(),
                extra_roles=(roles - wanted).total(),
            )
            diagnostics["missing_roles"] = list((wanted - roles).elements())
            diagnostics["extra_role_values"] = list((roles - wanted).elements())
            diagnostics["predicted"] = actual
            c["correct"] = int(actual == ([r["frame"]] if r["frame"] else []))
        elif suite == "coverage":
            c["parsed"] = int(
                all(
                    p["stages"]["parser"]["status"] == "complete"
                    for p in graph.profile["routes"]
                )
            )
        details = dict(
            seconds=round(times[-1], 3),
            bytes=len(json.dumps(graph.to_dict(), ensure_ascii=False).encode()),
            **c,
            **diagnostics,
        )
        for name in ("nuextract", "nominal_events", "transfer_sense"):
            details[name] = sum(
                p["stages"].get(name, {}).get("calls", 0)
                for p in graph.profile["routes"]
            )
        totals.update(c)
        by_lang.setdefault(r["lang"], Counter()).update(c)
        print(
            json.dumps(dict(lang=r["lang"], text=text, **details), ensure_ascii=False),
            flush=True,
        )
    print(
        json.dumps(
            {
                "summary": totals,
                "by_language": by_lang,
                "p50": median(times),
                "p95": quantiles(times, n=20, method="inclusive")[-1],
            }
        )
    )


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "suite",
        choices=[
            "auto",
            "shared",
            "contrasts",
            "news",
            "blind-nouns",
            "nominal-contrasts",
            "coverage",
            "transfers",
        ],
    )
    run(cli.parse_args().suite)
