"""Measure cold startup, then five warm single/batch requests per workload."""

import argparse
import json
import logging
from statistics import median, quantiles
from time import perf_counter

from text_to_graph.pipeline import extract_many

WORKLOADS = {
    "short": ["Who lent the camera to Inez?"],
    "noun_heavy": [
        "The committee discussed the cancellation, postponement, inspection, renovation, reopening, and sale of the gallery after the review of the permit.",
        "The council discussed the closure, inspection, and reopening of the bridge after the review of the engineer's report.",
        "The association announced the postponement of the election following a debate about the audit and the cancellation of the agreement.",
    ],
}


def timed(text, count, word_senses):
    document = (text, "en", True) if word_senses else (text, "en")
    start = perf_counter()
    graphs = extract_many([document] * count)
    elapsed = perf_counter() - start
    return elapsed, [g.to_dict() for g in graphs]


def run(word_senses=False):
    for kind, texts in WORKLOADS.items():
        references = {}
        for text in texts:
            cold, graphs = timed(text, 1, word_senses)
            references[text] = graphs[0]
            print(
                json.dumps({"workload": kind, "text": text, "first_seconds": cold}),
                flush=True,
            )
        for count in (1, 2):
            times = []
            for i in range(5):
                text = texts[i % len(texts)]
                seconds, graphs = timed(text, count, word_senses)
                assert all(g == references[text] for g in graphs)
                times.append(seconds)
            print(
                json.dumps(
                    {
                        "workload": kind,
                        "batch": count,
                        "median": median(times),
                        "p95": quantiles(times, n=20, method="inclusive")[-1],
                        "calls": [
                            {
                                k: s["calls"]
                                for k, s in g["profile"]["routes"][0]["stages"].items()
                                if "calls" in s
                            }
                            for g in references.values()
                        ],
                        "bytes": [
                            len(json.dumps(g, ensure_ascii=False).encode())
                            for g in references.values()
                        ],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--word-senses", action="store_true")
    run(parser.parse_args().word_senses)
