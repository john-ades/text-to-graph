"""Construct three model inputs from a source and its parser, without semantic extraction."""

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

from evaluation.reconstruction.extract import BENCH, rows, transfer_inputs
from text_to_graph.clause_rules import ClauseSyntax
from text_to_graph.discourse import passages
from text_to_graph.models import parser

HERE = Path(__file__).resolve().parent
get_parser = lru_cache(maxsize=1)(parser)
CONTENT = {"NOUN", "PROPN", "PRON", "NUM", "VERB", "ADJ", "ADV", "SYM", "X"}
NOMINAL_PART = {
    "amod",
    "compound",
    "flat",
    "nummod",
    "det",
    "poss",
    "fixed",
    "nmod:poss",
}


def cases(corpus):
    for row in rows(BENCH / "questions.tsv"):
        if row["lang"] == "en":
            yield row["source"], "benchmark", "en", row["text"].replace("\\n", "\n")
    for key, source, _, lang in transfer_inputs(corpus):
        yield key, "gum" if key.startswith("GUM_") else "controls", lang, source
    for row in rows(HERE / "extra.tsv"):
        yield row["id"], "extra", row["language"], row["text"].replace("\\n", "\n")
    yield "Macbeth 1.1", "scene", "en", (BENCH / "scenes/macbeth.txt").read_text()


def representations(source, lang):
    """Decoding each sentence independently preserves each parser's token namespace."""
    inventory, sparse, syntax = [], [], []
    for left, right, speaker, direction in passages(source):
        block = source[left:right]
        if not block.strip():
            continue
        prefix = (
            ("speaker " + source[slice(*speaker)])
            if speaker
            else "stage direction"
            if direction
            else ""
        )
        doc = get_parser(lang)(block)
        for sentence in doc.sents:
            syn = (
                ClauseSyntax(sentence.words, block, lang)
                if hasattr(sentence, "words")
                else ClauseSyntax.from_spacy(sentence, block, lang)
            )
            words = list(syn.words.values())
            order = {w.id: i for i, w in enumerate(words)}
            spans = []
            for w in words:
                if w.pos not in {"NOUN", "PROPN", "PRON", "NUM"}:
                    continue
                included = {w.id}
                pending = [w.id]
                while pending:
                    for c in syn.children[pending.pop()]:
                        if c.dep in NOMINAL_PART and c.id not in included:
                            included.add(c.id)
                            pending.append(c.id)
                positions = sorted(order[i] for i in included)
                if positions[-1] - positions[0] + 1 == len(positions):
                    spans.append(
                        (
                            positions[0],
                            positions[-1],
                            "value" if w.pos == "NUM" else "np",
                        )
                    )
            # spaCy also identifies contiguous names and value expressions such as measures.
            for ent in getattr(sentence, "ents", ()):
                indexes = [order[t.i + 1] for t in ent if t.i + 1 in order]
                if indexes:
                    spans.append((min(indexes), max(indexes), ent.label_.lower()))
            starts = {}
            for start, end, kind in sorted(spans, key=lambda v: v[1] - v[0]):
                starts[start] = end, kind
            rich, thin, arcs = [], [], []
            i = 0
            while i < len(words):
                end, kind = starts.get(i, (i, words[i].pos.lower()))
                t = words[i]
                form = block[t.start : words[end].end]
                item = f"{kind}={form}"
                if form.strip() and (
                    t.pos not in {"PUNCT", "SPACE"} or form in "?!？！"
                ):
                    rich.append(item)
                    if i in starts or t.pos in CONTENT:
                        thin.append(item)
                i = end + 1
            for w in words:
                if w.pos not in {"PUNCT", "SPACE"} and (head := syn.words.get(w.head)):
                    a, b = block[w.start : w.end], block[head.start : head.end]
                    arcs.append(f"{a}@{w.id} {w.dep} {b}@{head.id}")
            inventory.append([prefix, rich])
            sparse.append([prefix, thin])
            syntax.append([prefix, rich, arcs])
    return {
        "source": source,
        "inventory": inventory,
        "hinted": {
            "passage": source,
            "ordered_candidates_and_dependency_hints": syntax,
        },
        "sparse": sparse,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gum", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for key, group, lang, source in cases(args.gum):
            start = time.monotonic()
            entry = representations(source, lang)
            record = {
                "id": key,
                "group": group,
                "lang": lang,
                "parse_seconds": time.monotonic() - start,
                "inputs": entry,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
