"""Show graphs or paraphrases beside their sources with shuffled condition labels for rating."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def masks(doc, stage):
    arms = ["source", "inventory", "hinted"]
    if stage == "reading":
        arms.append("source_control")
    random.Random("graph-writer-39/" + stage + "/" + doc).shuffle(arms)
    return arms


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("stage", choices=("graph", "reading"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int)
    ap.add_argument("--inputs", type=Path, required=True)
    args = ap.parse_args()
    docs = [json.loads(line) for line in args.inputs.read_text().splitlines()]
    records = defaultdict(dict)
    for row in map(json.loads, args.file.read_text().splitlines()):
        records[row["id"]][row["arm"]] = row
    for i, doc in enumerate(docs):
        if i < args.start or args.end is not None and i >= args.end:
            continue
        arms = masks(doc["id"], args.stage)
        if set(records[doc["id"]]) != set(arms):
            continue
        print(i, doc["id"], doc["inputs"]["source"])
        for letter, arm in zip("ABCD", arms, strict=False):
            r = records[doc["id"]][arm]
            if args.stage == "reading":
                print(letter, r["reading"])
            else:
                print(letter, " / ".join(" > ".join(e[:3]) for e in r["links"]))


if __name__ == "__main__":
    main()
