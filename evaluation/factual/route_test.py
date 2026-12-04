"""Compare production automatic route choices on a fixed subset of UD test texts."""

import json
from collections import Counter
from pathlib import Path

from calibrate import bin_for

from text_to_graph import pipeline
from text_to_graph.graph import Builder


def run():
    rows = json.loads(Path("build/factual/routing-data.json").read_text())
    development = {r["text"].casefold() for r in rows if r["split"] == "dev"}
    counts = Counter()
    for r in rows:
        if r["split"] != "test" or r["text"].casefold() in development:
            continue
        bucket = (r["lang"], bin_for(r["text"]))
        if counts[bucket] == 3:
            continue
        counts[bucket] += 1
        passages = list(pipeline.prepare(Builder(r["text"]), 0, None))
        for p in passages:
            if p.route.get("alternate"):
                pipeline.parse_group(p.route["language"], [p], coreference=False)
                pipeline.resolve_alternate(p)
        print(
            json.dumps(
                {
                    "language": r["lang"],
                    "length": bucket[1],
                    "id": r["id"],
                    "selected": [p.route["language"] for p in passages],
                    "tentative": any(
                        p.route["routing_status"] == "tentative" for p in passages
                    ),
                    "correct": all(p.route["language"] == r["lang"] for p in passages),
                    "alternate": any(p.route.get("alternate") for p in passages),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    run()
