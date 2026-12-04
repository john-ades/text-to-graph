"""Time the public Python endpoint in an isolated process for each arm."""

import argparse
import json
import math
import resource
from statistics import median
from time import perf_counter

from text_to_graph import extract_graph, models


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("gliner", "rules", "nuextract"))
    arm = cli.parse_args().arm
    if (arm == "nuextract") != hasattr(models, "NUEXTRACT"):
        cli.error("Select the matching source environment")
    if arm == "rules":
        models.predict_many = lambda items: [{} for _ in items]
    sentences = {
        "role_gap": "Nora bought a map off Zoë.",
        "complete": "Nora lent a map to Hugo.",
    }

    def request(key):
        start = perf_counter()
        graph = extract_graph(sentences[key], language_code="en")
        elapsed = perf_counter() - start
        assert graph.profile["status"] == "complete", graph.profile
        return elapsed, graph

    cold, graph = request("role_gap")
    nodes = {n["id"]: n for n in graph.nodes}
    sellers = [
        nodes[e["target"]]["label"] for e in graph.edges if e["predicate"] == "SELLER"
    ]
    request("complete")
    samples = {k: [] for k in sentences}
    for _ in range(10):
        for k in sentences:
            elapsed, _graph = request(k)
            samples[k].append(elapsed)
    result = {
        "arm": arm,
        "cold_gap_s": cold,
        "sellers": sellers,
        "warm": {
            k: {
                "median_s": median(v),
                "p95_s": sorted(v)[math.ceil(0.95 * len(v)) - 1],
                "seconds": v,
            }
            for k, v in samples.items()
        },
        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 2**20,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
