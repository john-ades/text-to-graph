"""Measure warm single/batch graph latency, JSON size and per-stage inference calls."""

import json
import logging
from statistics import median, quantiles
from time import perf_counter

from text_to_graph import extract_graph
from text_to_graph.pipeline import extract_many

CASES = {
    "short": "Who lent the camera to Inez?",
    "noun_dense": "The committee discussed the cancellation, postponement, inspection, renovation, reopening, and sale of the gallery after the review of the permit.",
}


def run():
    for label, text in CASES.items():
        reference = extract_graph(text, language_code="en").to_dict()
        for count in (1, 2):
            elapsed = []
            for _ in range(5):
                start = perf_counter()
                graphs = extract_many([(text, "en")] * count)
                elapsed.append(perf_counter() - start)
                assert all(g.to_dict() == reference for g in graphs)
            print(
                json.dumps(
                    {
                        "workload": label,
                        "batch": count,
                        "requests": len(elapsed),
                        "p50": median(elapsed),
                        "p95": quantiles(elapsed, n=20, method="inclusive")[-1],
                        "bytes_per_graph": len(
                            json.dumps(reference, ensure_ascii=False).encode()
                        ),
                        "calls_per_graph": {
                            k: v["calls"]
                            for k, v in reference["profile"]["routes"][0][
                                "stages"
                            ].items()
                            if "calls" in v
                        },
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    run()
