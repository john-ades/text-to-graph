"""Paired development-only span ablation with the BookNLP-small entity tagger."""

import argparse
import json
from collections import Counter
from pathlib import Path

import spacy
import torch


def run(manifest, baseline, checkout, weights):
    from booknlp.common.pipelines import SpacyPipeline
    from booknlp.english.entity_tagger import LitBankEntityTagger

    torch.set_num_threads(2)
    syntax = SpacyPipeline(spacy.load("en_core_web_sm", disable=["ner"]))
    model = LitBankEntityTagger(
        str(weights), str(checkout / "booknlp/english/data/entity_cat.tagset")
    )
    frozen = json.loads(baseline.read_text())["streams"]
    counts = {arm: Counter() for arm in ("v4", "booknlp", "union")}
    streams = {}
    with torch.inference_mode():
        for doc in json.loads(manifest.read_text())["splits"]["dev"]:
            rows = []
            for sentence, evidence in zip(
                doc["sentences"],
                frozen[doc["doc"]]["arms"]["4"]["evidence"],
                strict=True,
            ):
                text = sentence["text"]
                tokens = syntax.tag(text)
                for token in tokens:
                    assert text[token.startByte : token.endByte] == token.text
                proposals = model.tag(
                    tokens, doEvent=False, doEntities=True, doSS=False
                )["entities"]
                book = {
                    (tokens[a].startByte, tokens[b].endByte) for a, b, _, _ in proposals
                }
                v4 = {(m["start"], m["end"]) for m in evidence["spans"]}
                gold = {(a, b) for a, b, _ in sentence["mentions"]}
                for arm, spans in (("v4", v4), ("booknlp", book), ("union", v4 | book)):
                    counts[arm].update(
                        predicted=len(spans), gold=len(gold), exact=len(gold & spans)
                    )
                rows.append(
                    {"added": [[a, b, (a, b) in gold] for a, b in sorted(book - v4)]}
                )
            streams[doc["doc"]] = rows
    return {"counts": counts, "streams": streams}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "baseline", "checkout", "weights", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(
            run(args.manifest, args.baseline, args.checkout, args.weights), indent=2
        )
        + "\n"
    )
