"""Capture the public extractor and both presenters for the reconstruction audit."""

import argparse
import csv
import json
import re
from dataclasses import asdict
from pathlib import Path

from text_to_graph import extract_graph
from text_to_graph.output import present

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "generalization"


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def inputs():
    for row in rows(BENCH / "questions.tsv"):
        if row["lang"] == "en":
            for mode in ("supplied", "auto"):
                yield row["source"], row["text"].replace("\\n", "\n"), mode, "en"
    for pair in rows(HERE / "pairs.tsv"):
        for side in ("left", "right"):
            yield (
                f"{pair['id']}/{side}",
                pair[side].replace("\\n", "\n"),
                "supplied",
                pair["language"],
            )
    yield "Macbeth 1.1", (BENCH / "scenes/macbeth.txt").read_text(), "supplied", "en"


def transfer_inputs(corpus):
    samples = {}
    for block in corpus.read_text(encoding="utf-8").split("\n\n"):
        key = re.search(r"^# sent_id = (.+)$", block, re.MULTILINE)
        text = re.search(r"^# text = (.+)$", block, re.MULTILINE)
        if key and text:
            samples[key[1]] = text[1]
    for row in rows(HERE / "transfer.tsv"):
        source = row.get("text") or samples[row["id"]]
        yield row["id"], source.replace("\\n", "\n"), "supplied", "en"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--transfer", type=Path, metavar="GUM_CONLLU")
    args = parser.parse_args()
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    with args.destination.open("w", encoding="utf-8") as out:
        cases = transfer_inputs(args.transfer) if args.transfer else inputs()
        for name, text, mode, language in cases:
            code = language if mode == "supplied" else None
            if (text, code) not in cached:
                graph = extract_graph(text, language_code=code)
                cached[text, code] = {
                    "full": graph.to_dict(),
                    "grounded": asdict(present(graph, grounded=True)),
                    "compact": asdict(present(graph)),
                }
            record = {"id": name, "source": text, "mode": mode, **cached[text, code]}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
