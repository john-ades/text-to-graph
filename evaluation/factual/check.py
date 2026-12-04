"""Grade prewritten factual queries against grounded graph answers."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from text_to_graph import extract_graph

ROLES = {
    "actor": {"SUBJECT", "AGENT", "SPEAKER", "BUYER", "GIVER", "LENDER", "SELLER"},
    "object": {"OBJECT", "GOODS", "ITEM"},
    "content": {"CONTENT"},
    "buyer": {"BUYER"},
    "seller": {"SELLER"},
}


def grade(graph, query, text):
    trigger, family, answer = query
    nodes = {n["id"]: n for n in graph.nodes}
    spans = {s["id"]: s for s in graph.evidence}
    values = []

    def supported(ids):
        return bool(ids) and all(
            i in spans and text[spans[i]["start"] : spans[i]["end"]] == spans[i]["text"]
            for i in ids
        )

    def grounded(edge):
        source, target = nodes[edge["source"]], nodes[edge["target"]]
        return (
            supported(edge["evidence"])
            and supported(target["evidence"])
            and source["evidence"][0] in edge["evidence"]
            and bool(set(edge["evidence"]) & set(target["evidence"]))
        )

    for n in nodes.values():
        if n["label"].casefold() != trigger.casefold():
            continue
        if family == "nominal":
            if n.get("form") == "word" and n.get("nominal_reading") in {
                "event",
                "non_event",
            }:
                values.append(
                    n["nominal_reading"]
                    if supported(n["evidence"])
                    else "<unsupported>"
                )
            continue
        if n["kind"] != "event" or not supported(n["evidence"]):
            continue
        if family == "commitment":
            if n["scope"]["modality"] != "unknown":
                values.append(n["scope"]["modality"])
        elif family == "sense":
            if n.get("sense_id"):
                values.append(n["sense_id"])
        elif family == "speaker":
            speaker = n["scope"].get("attributed_to")
            parent = n["scope"].get("reported_by")
            if speaker:
                proof = any(
                    e["source"] == parent
                    and e["target"] == speaker
                    and e["predicate"] in {"SPEAKER", "SOURCE"}
                    and grounded(e)
                    for e in graph.edges
                )
                values.append(nodes[speaker]["label"] if proof else "<unsupported>")
        else:
            for edge in graph.edges:
                if edge["source"] == n["id"] and edge["predicate"] in ROLES[family]:
                    target = nodes[edge["target"]]
                    if grounded(edge):
                        values.append(target["label"])
                    else:
                        values.append("<unsupported>")

    def normalize(value):
        return " ".join(value.casefold().split())

    # Annotations may enumerate accepted spans for one referent with '~'.
    expected = [
        {normalize(option) for option in part.split("~")} for part in answer.split("|")
    ]
    got = {normalize(value) for value in values}
    if answer == "<none>":
        outcome = "wrong" if got else "correct_withhold"
    elif not got:
        outcome = "abstain"
    else:
        correct = all(group & got for group in expected) and all(
            any(v in group for group in expected) for v in got
        )
        outcome = "correct" if correct else "wrong"
    return [*query, values, outcome]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", nargs="+")
    parser.add_argument("--word-senses", action="store_true")
    args = parser.parse_args()
    options = {"word_senses": True} if args.word_senses else {}
    for split, doc, lang, text, queries in json.loads(
        Path(__file__).with_name("queries.json").read_text()
    ):
        if split in args.split:
            start = perf_counter()
            g = extract_graph(text, language_code=lang, **options)
            results = [grade(g, q, text) for q in queries]
            print(
                json.dumps(
                    {
                        "split": split,
                        "doc": doc,
                        "lang": lang,
                        "seconds": perf_counter() - start,
                        "results": results,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
