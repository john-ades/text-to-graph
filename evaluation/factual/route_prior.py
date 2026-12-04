"""Calibrate the detector prior for a two-parser decision on development texts."""

import gc
import json
from collections import defaultdict
from math import log2
from pathlib import Path

from text_to_graph import models, routing
from text_to_graph.clause_rules import ClauseSyntax
from text_to_graph.lexicon import LANGUAGES
from text_to_graph.pipeline import language


def run():
    rows, needed = [], defaultdict(list)
    for r in json.loads(Path("build/factual/routing-data.json").read_text()):
        if r["split"] != "dev":
            continue
        lead = language(r["text"])
        alternate = routing.alternate(lead["choices"], r["text"])
        if not alternate or not {lead["lang"], alternate["lang"]} <= LANGUAGES:
            continue
        i = len(rows)
        row = {
            "gold": r["lang"],
            "lead": lead["lang"],
            "alt": alternate["lang"],
            "odds": log2(lead["score"] / max(1.0e-12, alternate["score"])),
        }
        rows.append(row)
        for code, field, other in (
            (lead["lang"], "left", alternate["lang"]),
            (alternate["lang"], "right", lead["lang"]),
        ):
            needed[code].append((i, field, r["text"], other))
    for code, items in needed.items():
        parser = models.parser(code)
        for i, field, text, other in items:
            doc = parser(text)
            score = routing.evidence(doc, code, text, other=other)
            rows[i][field] = score
            unpaired = set()
            if routing.NEIGHBORS.get(code) != other:
                for sentence in doc.sents:
                    syntax = (
                        ClauseSyntax(sentence.words, text, code)
                        if hasattr(sentence, "words")
                        else ClauseSyntax.from_spacy(sentence, text, code)
                    )
                    unpaired.update(syntax.tokens.values())
            rows[i][field + "_initial"] = score + 3 * len(
                unpaired & routing.CUES.get(code, set())
            )
        del parser
        gc.collect()
    results = []
    for weight in (0, 0.5, 1, 2, 4, 8):
        choices = [
            r["alt"] if r["right"] - r["left"] - weight * r["odds"] >= 2 else r["lead"]
            for r in rows
        ]
        results.append(
            {
                "weight": weight,
                "correct": sum(
                    c == r["gold"] for c, r in zip(choices, rows, strict=True)
                ),
                "switches": sum(
                    c != r["lead"] for c, r in zip(choices, rows, strict=True)
                ),
            }
        )
    best = max(results, key=lambda r: (r["correct"], -r["switches"], -r["weight"]))
    initial = sum(
        r["gold"]
        == (r["alt"] if r["right_initial"] >= r["left_initial"] + 2 else r["lead"])
        for r in rows
    )
    print(
        json.dumps(
            {
                "total": len(rows),
                "initial_unrestricted_cues_correct": initial,
                "grid": results,
                "selected": best,
                "detector_correct": sum(r["lead"] == r["gold"] for r in rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
