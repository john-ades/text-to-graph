"""Pair saved graphs and report new passes, regressions and remaining failures."""

import argparse
import gzip
import io
import json
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from run import HERE, check

from text_to_graph.graph import DocumentGraph


def named_graph(graph):
    return {n["id"]: n for n in graph["nodes"]}, {s["id"]: s for s in graph["evidence"]}


def chain_scores(case, graph):
    nodes, spans = named_graph(graph)
    edges = defaultdict(set)
    for edge in graph["edges"]:
        if (
            edge["predicate"] in {"ACTIVITY", "CONTENT"}
            and nodes[edge["target"]]["kind"] == "event"
        ):
            edges[edge["source"]].add(edge["target"])

    def overlaps(node, group):
        span = spans[node["evidence"][0]]
        return any(a < span["end"] and span["start"] < b for a, b in group)

    direct = paths = scoped = 0
    for start, end in case.get("links", case.get("gold", [])):
        sources = [
            k for k, n in nodes.items() if n["kind"] == "event" and overlaps(n, start)
        ]
        targets = {
            k for k, n in nodes.items() if n["kind"] == "event" and overlaps(n, end)
        }
        heads = {k for source in sources for k in edges[source]}
        direct += bool(heads & targets)
        seen = set()
        while heads:
            seen.update(heads)
            heads = {v for k in heads for v in edges[k]} - seen
        paths += bool(seen & targets)
        verified = set()
        frontier = set(sources)
        while frontier:
            parents = frontier
            frontier = set()
            for parent in parents:
                for target in edges[parent] - verified:
                    scope = nodes[target]["scope"]
                    outer = nodes[parent]
                    if (
                        scope.get("reported_by") != parent
                        and scope.get("governed_by") != parent
                    ):
                        continue
                    if outer["canonical_id"] == "REFUSE" and scope["modality"] not in {
                        "embedded",
                        "prospective",
                    }:
                        continue
                    if (
                        outer["canonical_id"] in {"ASK", "DENY"}
                        and scope["modality"] == "asserted"
                    ):
                        continue
                    verified.add(target)
                    frontier.add(target)
        scoped += bool(verified & targets)
    return {
        "expected_links": len(case.get("links", case.get("gold", []))),
        "direct": direct,
        "reachable": paths,
        "scoped_reachable": scoped,
    }


def annotated_roles(graph, annotations):
    """Compare only aligned events with a corpus polarity or annotated Arg0."""
    nodes, spans = named_graph(graph)
    result = Counter()

    def overlaps(n, group):
        return any(
            s["start"] < b and a < s["end"]
            for s in (spans[k] for k in n["evidence"][:1])
            for a, b in group
        )

    for gold in annotations["events"]:
        events = [
            n
            for n in nodes.values()
            if n["kind"] == "event" and overlaps(n, gold["spans"])
        ]
        for event in events:
            scope = event["scope"]
            if scope["polarity"] in {"positive", "negative"} and gold["polarity"] in {
                "POS",
                "NEG",
            }:
                result["polarity_checked"] += 1
                result["wrong_polarity"] += int(
                    (scope["polarity"] == "positive") != (gold["polarity"] == "POS")
                )
            for e in graph["edges"]:
                if e["source"] != event["id"] or not gold["agents"]:
                    continue
                if e["predicate"] not in {
                    "SPEAKER",
                    "BELIEVER",
                    "GIVER",
                    "MEMBER",
                    "SUBJECT",
                }:
                    continue
                result["agents_checked"] += 1
                wrong = not any(
                    overlaps(nodes[e["target"]], spans_) for spans_ in gold["agents"]
                )
                result["agent_mismatch"] += wrong
                if e["predicate"] == "SPEAKER":
                    result["speakers_checked"] += 1
                    result["speaker_mismatch"] += wrong
    return result


def fresh(case, g):
    nodes, _ = named_graph(g)
    kind = case["type"]
    frames = {n["canonical_id"] for n in nodes.values() if n["kind"] == "event"}

    def roles(node):
        return {
            e["predicate"]: nodes[e["target"]]["label"]
            for e in g["edges"]
            if e["source"] == node["id"]
        }

    def event(frame):
        return next((n for n in nodes.values() if n["canonical_id"] == frame), {})

    if kind == "literal":
        sale = event("SALE")
        return bool(
            sale
            and sale["scope"]["polarity"] == case["polarity"]
            and roles(sale).get("GOODS") == case["item"]
            and "BELIEVE" not in frames
        )
    if kind == "ambiguous":
        return not frames.intersection({"SALE", "BELIEVE"}) and any(
            n["kind"] == "event" and n["label"] == "kauft" for n in nodes.values()
        )
    if kind == "quoted":
        return not frames.intersection({"LOAN", "SALE", "GIFT", "BELIEVE"})
    if kind == "belief":
        belief = event("BELIEVE")
        return bool(
            belief
            and belief["scope"]["polarity"] == "negative"
            and "CONTENT" in roles(belief)
            and (
                case["lang"] != "de"
                or roles(belief).get("BELIEVER") == case["text"].split()[0]
            )
            and "SALE" not in frames
        )
    if kind == "refusal":
        refusal = event("REFUSE")
        sale = event("SALE")
        report = event("REPORT")
        return bool(
            refusal
            and sale
            and report
            and roles(report).get("CONTENT") == refusal["label"]
            and roles(refusal).get("ACTIVITY") == sale["label"]
            and sale["scope"]["modality"] in {"embedded", "prospective"}
        )
    if kind == "direct":
        sale = event("SALE")
        return bool(
            sale
            and nodes.get(sale["scope"].get("attributed_to"), {}).get("label") == "Mira"
        )
    if kind == "visit":
        return "JOIN_ORGANIZATION" not in frames and any(
            n["kind"] == "event" and n["label"] == "melawat" for n in nodes.values()
        )
    if kind in {"ask", "question"}:
        loan = event("LOAN")
        return bool(
            loan
            and loan["scope"]["modality"] == "questioned"
            and nodes.get(loan["scope"].get("attributed_to"), {}).get("label")
            in {"Léa", "Мария"}
            and set(roles(loan)) >= {"LENDER", "ITEM", "BORROWER"}
        )
    frame, required = {
        "sale": ("SALE", {"BUYER": "Lea", "GOODS": "Uhr"}),
        "join": (
            "JOIN_ORGANIZATION",
            {"MEMBER": "Sari", "ORGANIZATION": "koperasi", "POSITION": "bendahara"},
        ),
        "gift": (
            "GIFT",
            {"GIVER": "Eva", "RECIPIENT": "Jens", "ITEM": "bog"}
            if case["lang"] == "da"
            else {"GIVER": "سارة", "RECIPIENT": "خالدًا", "ITEM": "كتابًا"},
        ),
    }[kind]
    n = event(frame)
    return bool(n and roles(n).items() >= required.items())


def measure(suite, rows):
    audit = (
        json.loads((HERE / "story-audit.json").read_text())
        if suite == "stories"
        else {}
    )
    legacy = []
    if suite not in {"fresh", "fresh-auto", "literal-controls", "stories"}:
        graphs = iter(DocumentGraph(**r["graph"]) for r in rows)
        output = io.StringIO()
        with (
            patch.object(
                check, "extract_graph", side_effect=lambda *a, **k: next(graphs)
            ),
            redirect_stdout(output),
        ):
            check.run(suite)
        legacy = [json.loads(line) for line in output.getvalue().splitlines()[:-1]]
    for i, row in enumerate(rows):
        c, g = row["case"], row["graph"]
        if suite in {"fresh", "fresh-auto", "literal-controls"}:
            metrics = {"complete": int(fresh(c, g))}
        elif suite == "stories":
            nodes, spans = named_graph(g)
            got = {
                (spans[n["evidence"][0]]["start"], spans[n["evidence"][0]]["end"])
                for n in nodes.values()
                if n.get("reader") == "nuextract" and n["kind"] == "event"
            }
            metrics = chain_scores(c, g)
            labels = audit[c["text"]]
            metrics.update(annotated_roles(g, labels))
            audited = [v for v in c["nouns"] if v not in labels["excluded_nouns"]]
            metrics["audited_expected"] = len(audited)
            metrics["audited_hits"] = sum(
                bool(set(map(tuple, v)) & got) for v in audited
            )
            metrics.update(
                expected_nouns=len(c["nouns"]),
                noun_predictions=len(got),
                noun_hits=sum(bool(set(map(tuple, v)) & got) for v in c["nouns"]),
            )
        else:
            metrics = {
                k: v
                for k, v in legacy[i].items()
                if isinstance(v, int)
                and k
                not in {
                    "cases",
                    "bytes",
                    "nuextract",
                    "nominal_events",
                    "transfer_sense",
                }
            }
            if suite == "news":
                metrics.update(chain_scores(c, g))
            if suite == "blind-nouns":
                metrics["audited_expected"] = sum(
                    c["text"][v[0][0] : v[0][1]]
                    not in {"posted", "publicado", "presentato"}
                    for v in c["gold"]
                )
        metrics["unavailable_stages"] = sum(
            stage.get("status") == "unavailable"
            for route in g["profile"]["routes"]
            for stage in route["stages"].values()
        )
        yield metrics


def passed(suite, m):
    if "complete" in m:
        return bool(m["complete"])
    if suite == "contrasts":
        return (
            m["link_hits"] == m["expected_links"]
            and not m["extra_links"]
            and m["loan_correct"]
            and m.get("nominal_hits", 1)
        )
    if suite == "transfers":
        return (
            m["correct"]
            and m["role_hits"] == m["expected_roles"]
            and not m["extra_roles"]
        )
    if suite == "news":
        return m["direct"] == m["expected_links"]
    if suite == "stories":
        return (
            m["direct"] == m["expected_links"]
            and m["noun_hits"] == m["expected_nouns"] == m["noun_predictions"]
            and not m.get("wrong_polarity")
            and not m.get("agent_mismatch")
        )
    return m["hits"] == m["predicted"] == m["expected"]


def diagnoses(suite, case, graph):
    if suite in {"shared", "auto"}:
        return check.evaluate(case["kind"], case["spec"], graph)
    if suite in {"blind-nouns", "nominal-contrasts", "stories"}:
        return [
            n["label"]
            for n in graph["nodes"]
            if n.get("reader") == "nuextract" and n["kind"] == "event"
        ]
    return None


def summarize(root, suites):
    rows = []
    totals = {}
    by_language = {}
    for suite in suites:
        arms = {}
        for arm in ("before", "after"):
            with gzip.open(root / arm / (suite + ".jsonl.gz"), "rt") as f:
                data = [json.loads(line) for line in f]
            arms[arm] = [
                (
                    r["case"],
                    m,
                    r["graph"]["profile"]["routes"][0]["language"],
                    diagnoses(suite, r["case"], r["graph"]),
                    round(r["seconds"], 4),
                )
                for r, m in zip(data, measure(suite, data), strict=True)
            ]
        totals[suite] = {}
        by_language[suite] = {}
        for arm, data in arms.items():
            total = Counter()
            languages = defaultdict(Counter)
            for case, metrics, route, _, _seconds in data:
                total.update(metrics)
                languages[case["lang"]].update(metrics)
                total["cases"] += 1
                languages[case["lang"]]["cases"] += 1
                if suite in {"auto", "fresh-auto"}:
                    total["correct_routes"] += int(route == case["lang"])
            totals[suite][arm] = total
            by_language[suite][arm] = languages
        for (case, b, br, bd, bt), (other, a, ar, ad, at) in zip(
            arms["before"], arms["after"], strict=True
        ):
            assert case == other
            rows.append(
                {
                    "suite": suite,
                    "lang": case["lang"],
                    "text": case["text"],
                    "before": b,
                    "after": a,
                    "routes": [br, ar],
                    "seconds": [bt, at],
                    **(
                        {
                            "issues"
                            if suite in {"shared", "auto"}
                            else "noun_predictions": [bd, ad]
                        }
                        if bd is not None
                        else {}
                    ),
                    "result": ("still_correct" if passed(suite, b) else "newly_correct")
                    if passed(suite, a)
                    else ("newly_incorrect" if passed(suite, b) else "still_failing"),
                }
            )
    return {"totals": totals, "by_language": by_language, "cases": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("suites", nargs="+")
    args = p.parse_args()
    report = summarize(args.root, args.suites)
    (HERE / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report["totals"], indent=2))
