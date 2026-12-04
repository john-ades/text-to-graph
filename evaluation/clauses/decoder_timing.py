"""Compare both noun decoders in one warm process. Run as a module from the root."""

import argparse
import csv
import json
import logging
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from unittest.mock import patch

from evaluation.patches.timing import WORKLOADS
from text_to_graph.nominal_decode import NominalDecoder
from text_to_graph.pipeline import extract_many


def workloads():
    short = [
        (f"Who lent the camera to {name}?", "en")
        for name in ("Maya", "Inez", "Jo", "Nora", "Ada", "Lara", "Eva", "Anna")
    ]
    heavy = [
        (text, "en")
        for text in (
            *WORKLOADS["noun_heavy"],
            "After the inspection of the hall, the trustees approved the renovation and postponed the reopening.",
            "The board discussed the audit, the investigation, and the withdrawal of the proposal.",
            "The hearing on the closure ended before the publication of the committee's report.",
            "The port delayed the unloading of the cargo until the inspection of the crane was complete.",
            "An extension of the deadline allowed a review of the budget before the signing of the contract.",
        )
    ]
    questions = Path(__file__).resolve().parents[1] / "generalization/questions.tsv"
    with questions.open() as source:
        mixed = [
            (row["text"].replace("\\n", "\n"), row["lang"])
            for row in csv.DictReader(source, delimiter="\t")
        ]
    for name, documents in (("short", short), ("noun-heavy", heavy), ("mixed", mixed)):
        for doc in documents:
            yield name, [doc]
    for left, right in zip(heavy, heavy[1:] + heavy[:1], strict=True):
        yield "batch", [left, right]


def measure(documents, reference):
    mode = (
        patch.object(NominalDecoder, "classify", lambda *args: None)
        if reference
        else nullcontext()
    )
    with mode:
        start = perf_counter()
        graphs = extract_many(documents)
        seconds = perf_counter() - start
    return seconds, [g.to_dict() for g in graphs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workload",
        choices=("short", "noun-heavy", "mixed", "batch"),
    )
    selected = parser.parse_args().workload
    logging.disable(logging.WARNING)
    warmup = [("The librarian kept the envelope.", "en")]
    if selected == "mixed":
        warmup.extend(
            [
                ("El músico abrió la ventana.", "es"),
                ("Der Musiker öffnete das Fenster.", "de"),
            ]
        )
    for reference in (True, False):
        measure(warmup, reference)

    times = defaultdict(list)
    for i, (name, docs) in enumerate(workloads()):
        if name != selected:
            continue
        graphs = []
        row = {"workload": name, "documents": [text for text, _ in docs]}
        # Alternate which decoder gets the first request for each text.
        for reference in (True, False) if i % 2 == 0 else (False, True):
            label = "original" if reference else "verified"
            seconds, full = measure(docs, reference)
            times[name, label].append(seconds)
            graphs.append(full)
            row[label] = seconds
        row["identical"] = graphs[0] == graphs[1]
        print(json.dumps(row, ensure_ascii=False), flush=True)
    for (name, label), samples in times.items():
        print(
            json.dumps(
                {
                    "workload": name,
                    "decoder": label,
                    "requests": len(samples),
                    "median": median(samples),
                    "p95": quantiles(samples, n=20, method="inclusive")[-1],
                }
            )
        )


if __name__ == "__main__":
    main()
