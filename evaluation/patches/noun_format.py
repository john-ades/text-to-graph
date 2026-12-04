"""Evaluate schema compaction on source noun batches from development cases."""

import json
import logging
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from text_to_graph import extract_graph, mentions, models

HERE = Path(__file__).resolve().parent


def run():
    rows = json.loads((HERE.parent / "clauses/nominal-contrasts.json").read_text())
    rows.extend(json.loads((HERE.parent / "clauses/blind-nouns.json").read_text()))
    prompts = []

    def collect(text, candidates, choices, instructions):
        if "event" in choices:
            prompts.append((text, candidates, choices, instructions))
        return dict.fromkeys(candidates, choices[-1])

    # Retain the development candidate set used for format selection before
    # counted duration units were resolved directly.
    with (
        patch.object(mentions, "DURATIONS", {}),
        patch.object(models, "classify_occurrences", side_effect=collect),
    ):
        for r in rows:
            extract_graph(r["text"], language_code=r["lang"])
    models.classify_occurrences(
        "A hearing began.",
        {"warm": (2, 9)},
        ("event", "non_event", "unclear"),
        "Classify the marked noun.",
        compact_nominals=False,
    )
    for index, (text, candidates, choices, instructions) in enumerate(prompts):
        gold = next(r["gold"] for r in rows if r["text"] == text)
        for variant in ("full", "compact") if index % 2 == 0 else ("compact", "full"):
            start = perf_counter()
            values = models.classify_occurrences(
                text,
                candidates,
                choices,
                instructions,
                compact_nominals=variant == "compact",
            )
            elapsed = perf_counter() - start
            got = {candidates[k] for k, v in values.items() if v == "event"}
            print(
                json.dumps(
                    {
                        "variant": variant,
                        "text": text,
                        "seconds": elapsed,
                        "predicted": len(got),
                        "hits": sum(bool(set(map(tuple, g)) & got) for g in gold),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    run()
