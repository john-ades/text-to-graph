"""Print a saved passage, rubric, graphs, blind paraphrases and audit evidence."""

import argparse
import csv
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def show(case, arms):
    packed = HERE / "responses.json.gz"
    records = (
        json.loads(gzip.decompress(packed.read_bytes())) if packed.exists() else {}
    )

    def answer(key):
        if key in records:
            return records[key]
        file = Path("build/specialists/responses") / (key + ".json")
        if not file.exists():
            file = HERE / "responses" / (key + ".json")
        return json.loads(file.read_text())

    def lookup(filename):
        path = HERE / filename
        if path.exists():
            return next(
                (
                    r
                    for r in map(json.loads, path.read_text().splitlines())
                    if r["id"] == case
                ),
                None,
            )
        return None

    doc = next(
        d for d in json.loads((HERE / "corpus.json").read_text()) if d["id"] == case
    )
    print(doc["text"], "\n\nRubric", *enumerate(doc["units"], 1), sep="\n")
    for arm in arms:
        print("\n", arm.upper())
        parsed = lookup(arm + ".jsonl")
        if parsed:
            print(
                parsed["status"],
                parsed.get("reason", ""),
                parsed.get("graph", parsed.get("raw", "")),
                sep="\n",
            )
        review = lookup(arm + "-review.jsonl")
        if not review:
            continue
        for reader, row in review["readers"].items():
            print(reader, answer(row["reading"]).get("answer", row.get("error")))
        with (HERE / "unseen-review.tsv").open() as file:
            decision = next(
                (
                    r
                    for r in csv.DictReader(file, delimiter="\t")
                    if r["arm"] == arm and r["id"] == case
                ),
                None,
            )
        if decision:
            print("Reviewed scores", decision)
        elif "graph_grade" in review:
            print("Automated graph audit", answer(review["graph_grade"]).get("answer"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
    cli.add_argument("arms", nargs="*", default=["drs", "ibm", "amr", "source"])
    args = cli.parse_args()
    show(args.case, args.arms)
