"""Replay the frozen regression corpus without writing to the previous evaluation."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "patches"))
from score import summarize

SUITES = [
    "fresh",
    "fresh-auto",
    "literal-controls",
    "shared",
    "auto",
    "news",
    "transfers",
    "contrasts",
    "nominal-contrasts",
    "blind-nouns",
    "stories",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    results = summarize(args.root, SUITES)
    print(json.dumps(results, indent=2, ensure_ascii=False))
