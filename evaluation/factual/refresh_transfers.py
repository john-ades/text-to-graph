"""Replay explicit inputs that previously selected lexical purchase or sale senses."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

from regression import SUITES

from text_to_graph import extract_graph


def run(root):
    for suite in SUITES:
        if suite in {"auto", "fresh-auto"}:
            # Every automatic input is replayed by the route comparison.
            continue
        target = root / (suite + ".jsonl.gz")
        with gzip.open(target, "rt") as stream:
            rows = [json.loads(line) for line in stream]
        updated = 0
        for row in rows:
            if not any(
                n.get("sense_id") in {"ili:i32788", "ili:i32953"}
                for n in row["graph"]["nodes"]
            ):
                continue
            started = perf_counter()
            case = row["case"]
            graph = extract_graph(
                case["text"], language_code=case["lang"], word_senses=True
            )
            row.update(graph=graph.to_dict(), seconds=perf_counter() - started)
            updated += 1
        if updated:
            tmp = target.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            tmp.replace(target)
        print(suite, updated, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate_graphs", type=Path)
    run(parser.parse_args().candidate_graphs)
