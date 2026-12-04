"""Score standalone and mixed-language routing against accepted source intervals."""

import json
from pathlib import Path

from text_to_graph import pipeline
from text_to_graph.graph import Builder


def run():
    cases = json.loads(Path(__file__).with_name("routing-cases.json").read_text())
    examples = [
        ("single", text, [(0, len(text), lang.split("|"))])
        for lang, texts in cases["single"].items()
        for text in texts
    ]
    for parts in cases["mixed"]:
        text = "\n".join(s for _, s in parts)
        start = 0
        spans = []
        for lang, s in parts:
            spans.append((start, start + len(s), [lang]))
            start += len(s) + 1
        examples.append(("mixed", text, spans))
    for kind, text, spans in examples:
        passages = list(pipeline.prepare(Builder(text), 0, None))
        for p in passages:
            if p.route.get("alternate"):
                pipeline.parse_group(p.route["language"], [p], coreference=False)
                pipeline.resolve_alternate(p)
        for a, z, accepted in spans:
            routes = [
                p.route["language"]
                for p in passages
                if a < p.route["end"] and p.route["start"] < z
            ]
            print(
                json.dumps(
                    {
                        "kind": kind,
                        "text": text[a:z],
                        "accepted": accepted,
                        "routes": routes,
                        "correct": bool(routes) and all(l in accepted for l in routes),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    run()
