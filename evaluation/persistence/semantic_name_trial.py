"""Post-freeze local replay of complete names and distinguishing context lemmas."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

from grounding_dev import evaluate, write
from pruning import frozen_segments
from semantic_stream import replay

from text_to_graph import verification
from text_to_graph.encoders import encoders
from text_to_graph.grounding import english
from text_to_graph.store import configured_store

base_verify = verification.verify
base_witnesses = verification.witnesses


@lru_cache(maxsize=256)
def parse(text):
    return english()(text)


def witnessed_spans(tx, *args):
    rows = base_witnesses(tx, *args)
    offsets = {
        r["id"]: (r["start"], r["end"])
        for r in tx.run(
            "UNWIND $ids AS id MATCH (m:TTGMention {id:id}) "
            "RETURN m.id AS id, m.start AS start, m.end AS end",
            ids=[r["mention"] for r in rows],
        )
    }
    for row in rows:
        row["extent"] = offsets[row["mention"]]
    return rows


def embedded(span):
    # A name can remain a full referent when it has an article or possessive suffix.
    for ent in span.doc.ents:
        if ent.label_ not in {
            "ORG",
            "PRODUCT",
            "WORK_OF_ART",
            "FAC",
            "PERSON",
            "EVENT",
        }:
            continue
        if (
            ent.start <= span.start
            and span.end <= ent.end
            and any(
                t.pos_ in {"NOUN", "PROPN"} and not span.start <= t.i < span.end
                for t in ent
            )
        ):
            return True
    return any(
        t.pos_ == "PROPN"
        and c.pos_ == "PROPN"
        and c.dep_ == "compound"
        and not span.start <= c.i < span.end
        for t in span
        for c in t.children
    ) or any(
        t.dep_ == "compound"
        and t.head.pos_ == "PROPN"
        and not span.start <= t.head.i < span.end
        for t in span
    )


def agency_role_name(target, source, check):
    """Recognize a repeated organization acting through an explicitly titled person."""
    if (
        check.get("scope") != "within_source"
        or check.get("margin", 0) <= 0
        or len(target) < 2
        or target.text.casefold() != source.text.casefold()
    ):
        return False
    if not any(
        e.label_ == "ORG" and len(e) == len(target) for e in parse(target.text).ents
    ):
        return False
    titles = {
        "spokesperson",
        "representative",
        "president",
        "chair",
        "director",
        "secretary",
        "minister",
        "commissioner",
        "chief",
        "officer",
    }
    if (
        target.end == len(target.doc)
        or target.doc[target.end].lemma_.casefold() not in titles
    ):
        return False
    for ent in source.doc.ents:
        if ent.label_ == "ORG" and ent.start <= source.start and ent.end == source.end:
            prefix = " ".join(
                t.text for t in source.doc[ent.start : source.start] if t.pos_ != "DET"
            )
            return not prefix or any(
                e.label_ in {"GPE", "NORP"} and e.text == prefix
                for e in parse(prefix).ents
            )
    return False


def geographic_anchor(span):
    root = span.root
    for prep in root.children:
        if prep.dep_ == "prep" and prep.lower_ == "of":
            for obj in prep.children:
                if obj.dep_ == "pobj" and obj.ent_type_ in {"GPE", "LOC"}:
                    return (root.lemma_.lower(), obj.lower_)
    if root.dep_ == "attr" and root.head.lemma_ == "be":
        for subject in root.head.children:
            if subject.dep_ == "nsubj" and subject.ent_type_ in {"GPE", "LOC"}:
                return (root.lemma_.lower(), subject.lower_)
    if any(
        ent.start == span.start and ent.end == span.end and ent.label_ in {"GPE", "LOC"}
        for ent in span.doc.ents
    ):
        return (span.text.casefold(),)
    return None


def context(row, surface):
    return {
        t.lemma_.casefold()
        for t in parse(row)
        if t.is_alpha and not t.is_stop and t.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}
    } - {t.lemma_.casefold() for t in parse(surface)}


def name_trial(
    m, eid, reason, candidates, rows, refs, scores, sid, did, sequence, text
):
    check = base_verify(
        m, eid, reason, candidates, rows, refs, scores, sid, did, sequence, text
    )
    proof = check.get("witness")
    if not proof or reason == "scoped identifier":
        return check
    row = next(r for r in rows if r["mention"] == proof["mention"])
    target = parse(text).char_span(m.start, m.end)
    source = parse(row["sentence"]).char_span(*row["extent"])
    if target is None or source is None:
        return check
    if embedded(target) or embedded(source):
        if check["verdict"] == "supported" and agency_role_name(target, source, check):
            check["name_use"] = "organization in a representative title"
            return check
        check.update(
            verdict="insufficient",
            reason="proper name extends beyond the identity evidence",
        )
        return check
    if check["verdict"] == "supported":
        return check
    if row["surface"].casefold() != m.key:
        return check
    aliases = {c["id"] for c in candidates if m.key in c["keys"]}
    if row["source"] == sid and aliases == {eid}:
        anchor = geographic_anchor(target)
        if anchor and geographic_anchor(source) == anchor:
            check.update(
                verdict="supported",
                reason="same complete geographic name or explicit named place",
                geographic_anchor=list(anchor),
            )
    elif row["source"] != sid and m.named and row["sentence"] != text:
        rival = set().union(
            *(
                context(r["sentence"], r["surface"])
                for r in rows
                if r["entity"] in aliases - {eid}
            )
        )
        terms = (
            context(text, m.surface) & context(row["sentence"], row["surface"])
        ) - rival
        if len(terms) >= 2 and eid in aliases:
            check.update(
                verdict="supported",
                reason="same complete name with distinguishing content lemmas",
                distinguishing_lemmas=sorted(terms),
            )
    return check


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("shared", "paired", "regression"))
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--split")
    args = p.parse_args()
    torch.set_num_threads(3)
    with (
        patch.object(verification, "verify", name_trial),
        patch.object(verification, "witnesses", witnessed_spans),
    ):
        if args.mode == "regression":
            from grounding_regression import run

            run(args.folder, args.output, extended=True, version=5)
        elif args.mode == "paired":
            from hashlib import sha256

            docs = json.loads(args.manifest.read_text())["splits"][args.split]
            evaluate(
                docs,
                args.folder,
                args.output,
                sha256(args.manifest.read_bytes()).hexdigest(),
                ("5",),
            )
        else:
            docs = json.loads((args.folder / "cohort.json").read_text())
            segments = frozen_segments(
                [
                    {"context": s["text"], "probe": s["text"]}
                    for d in docs
                    for s in d["sentences"]
                ],
                args.folder / "parses.json",
            )
            cfg = configured_store()
            try:
                write(args.output, replay(docs, segments, 5, cfg, encoders()))
            finally:
                cfg.driver.close()
