"""Diagnostic only: supply development gold offsets while keeping predicted attachments and identities."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from grounding_dev import evaluate

from text_to_graph.grounding import FORMS, analyse, english
from text_to_graph.identity import Mention


def oracle(documents):
    gold = {}
    for doc in documents:
        for sent in doc["sentences"]:
            spans = sorted({(a, b) for a, b, _ in sent["mentions"]})
            if sent["text"] in gold and gold[sent["text"]] != spans:
                raise ValueError("Conflicting annotations for repeated sentence")
            gold[sent["text"]] = spans

    def propose(segment, text, cluster_spans=()):
        predicted = analyse(segment, text, cluster_spans)
        exact = {(m.start, m.end): m for m in predicted}
        by_head = defaultdict(list)
        for m in predicted:
            if not m.variant:
                by_head[m.head].append(m)
        doc = english()(text)
        mentions = []
        for a, b in gold[text]:
            surface = text[a:b]
            span = doc.char_span(a, b)
            head = (
                (span.root.idx, span.root.idx + len(span.root))
                if span is not None
                else None
            )
            proposal = exact.get((a, b))
            if proposal:
                proposal = exact[proposal.primary]
            elif head and len(by_head[head]) == 1:
                proposal = by_head[head][0]
            if proposal:
                m = replace(
                    proposal,
                    start=a,
                    end=b,
                    surface=surface,
                    primary=(a, b),
                    head=head,
                    proposals=["oracle_span"],
                    description=f"{surface} ({proposal.kind}). {text}",
                )
            else:
                root = span.root if span is not None else None
                named = bool(root and root.pos_ == "PROPN")
                kind = FORMS.get(surface.casefold()) or (
                    root.ent_type_.lower() or root.lemma_ if root else "thing"
                )
                intro = named or bool(
                    root and any(t.lower_ in {"a", "an"} for t in root.children)
                )
                m = Mention(
                    None,
                    a,
                    b,
                    surface,
                    kind,
                    named,
                    intro,
                    f"{surface} ({kind}). {text}",
                    primary=(a, b),
                    head=head,
                    proposals=["oracle_span"],
                )
            m.anchor = f"{segment.id}.span-{a}-{b}"
            mentions.append(m)
        return mentions

    return propose


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cache", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    docs = json.loads(args.manifest.read_text())["splits"]["dev"]
    with patch("text_to_graph.grounding.analyse", oracle(docs)):
        evaluate(
            docs,
            args.cache,
            args.output,
            sha256(args.manifest.read_bytes()).hexdigest(),
        )
