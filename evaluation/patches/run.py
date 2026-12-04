"""Capture paired production graphs for independent, offline grading."""

import argparse
import csv
import gzip
import json
import logging
import sys
from pathlib import Path
from time import perf_counter

from text_to_graph import extract_graph

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clauses"))
import check


def inputs(suite):
    if suite == "literal-controls":
        return json.loads((HERE / "literal-controls.json").read_text())
    if suite == "stories":
        return json.loads((HERE / "stories.json").read_text())
    if suite in {"fresh", "fresh-auto"}:
        with (HERE / "contrasts.tsv").open() as f:
            return list(csv.DictReader(f, delimiter="\t"))
    return check.cases(suite)


def run(output, suites):
    output.mkdir(parents=True, exist_ok=True)
    for suite in suites:
        with gzip.open(output / (suite + ".jsonl.gz"), "wt") as dest:
            for row in inputs(suite):
                start = perf_counter()
                graph = extract_graph(
                    row["text"],
                    language_code=None
                    if suite in {"auto", "fresh-auto"}
                    else row["lang"],
                )
                dest.write(
                    json.dumps(
                        {
                            "case": row,
                            "graph": graph.to_dict(),
                            "seconds": perf_counter() - start,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                dest.flush()
        print(suite, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("suites", nargs="+")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    run(args.output, args.suites)
