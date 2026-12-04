"""LEAMR participant-node proposals on the frozen unary conflict clauses.

Supply the author's leamr and amr-utils checkouts on PYTHONPATH. Use the same
spaCy tokens and POS as v4, with singleton token spans on these short clauses.
"""

import argparse
import json
import re
from pathlib import Path

from pruning import frozen_segments

from text_to_graph.grounding import analyse, english

HERE = Path(__file__).parent


def run(cache, params, relation=None, reentrancy=None):
    from amr_utils.amr_readers import PENMAN_Wrapper
    from models.subgraph_model import Subgraph_Model

    expected = {}
    for case in json.loads((HERE / "revision-audit.json").read_text()):
        for text in case["texts"][1:]:
            # In these controlled clauses the subject is explicit, and the AMR
            # root has exactly one core participant. No gold inputs go to LEAMR.
            subject = next(
                (n for n in case["candidates"] if n in text.split()), case["target"]
            )
            expected[text] = subject
    segs = frozen_segments([{"context": t, "probe": t} for t in expected], cache)
    amrs = []
    checks = {}
    for i, (text, subject) in enumerate(expected.items()):
        seg = segs[text]
        tokens = list(english()(text))
        amr, maps = PENMAN_Wrapper().parse_amr(
            [t.text for t in tokens], seg.graph.to_penman()
        )
        amr.id = str(i)
        amr.pos = [t.tag_ for t in tokens]
        amr.lemmas = [t.lemma_ for t in tokens]
        amr.spans = [[j] for j in range(len(tokens))]
        amr.coref = []
        amrs.append(amr)
        native = [
            (j, e.target)
            for j, e in enumerate(seg.graph.edges)
            if e.source == seg.graph.root and re.fullmatch(r":ARG\d", e.role)
        ]
        assert len(native) == 1, (text, native)
        ordinal, node = native[0]
        token = next(t for t in tokens if t.text == subject)
        present = next(
            (
                m
                for m in analyse(seg, text)
                if m.start == token.idx and m.end == token.idx + len(token)
            ),
            None,
        )
        checks[amr.id] = {
            "text": text,
            "span": [token.idx, token.idx + len(token)],
            "token": token.i,
            "expected": maps[0][node.split(".", 1)[1]],
            "expected_native": node,
            "ordinal": ordinal,
            "v4_attached": bool(
                present and present.node == node and ordinal in present.roles
            ),
        }
    model = Subgraph_Model.load_model(params)
    predicted = model.align_all(amrs)
    del model
    relations = {}
    reentries = {}
    if relation:
        from models.relation_model import Relation_Model

        model = Relation_Model.load_model(relation)
        model.subgraph_alignments = predicted
        relations = model.align_all(amrs)
        del model
    if reentrancy:
        if not relation:
            raise ValueError("Reentrancy proposals require relation alignments")
        from models.reentrancy_model import Reentrancy_Model

        model = Reentrancy_Model.load_model(reentrancy)
        model.subgraph_alignments = predicted
        model.relation_alignments = relations
        reentries = model.align_all(amrs)
        del model
    for amr in amrs:
        row = checks[amr.id]
        spans = [a for a in predicted[amr.id] if row["token"] in a.tokens]
        nodes = sorted({n for a in spans for n in a.nodes})
        row["relation_proposals"] = [
            {"tokens": a.tokens, "edges": a.edges}
            for a in relations.get(amr.id, [])
            if a.edges
        ]
        row["reentrancy_proposals"] = [
            {"tokens": a.tokens, "edges": a.edges}
            for a in reentries.get(amr.id, [])
            if a.edges
        ]
        row.update(
            leamr_nodes=nodes, leamr_proposes_participant=row["expected"] in nodes
        )
    return list(checks.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "params", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--relation", type=Path)
    p.add_argument("--reentrancy", type=Path)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(
            run(args.cache, args.params, args.relation, args.reentrancy), indent=2
        )
        + "\n"
    )
