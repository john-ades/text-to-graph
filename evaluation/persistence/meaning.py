"""Compare native AMR, source-grounded roles, and cross-passage identity on the same text."""

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

from text_to_graph import extract_graph, get_delta, ingest
from text_to_graph.encoders import encoders
from text_to_graph.identity import aligned_mentions
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import configured_store

ROOT = Path(__file__).resolve().parent


def cases():
    local = json.loads((ROOT / "local.json").read_text())
    result = [
        dict(case, source=story["source"], sequence=i)
        for story in local
        for i, case in enumerate(story["segments"])
    ]
    contrasts = {
        "also": "We also discuss aspects of the contact situation of the Eegimaa language.",
        "only": "We only discuss aspects of the contact situation of the Eegimaa language.",
        "when": "The glaze cracked when the kiln cooled.",
        "because": "The glaze cracked because the kiln cooled.",
        "negation": "You never get tired of watching them.",
    }
    return result + [
        {"source": key, "sequence": 0, "text": text, "contrast": key}
        for key, text in contrasts.items()
    ]


def span_of(text, surface):
    # Whole tokens distinguish the pronoun "it" from letters inside a longer word.
    matches = list(re.finditer(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", text))
    if len(matches) != 1:
        raise ValueError(f"Ambiguous gold span {surface!r} in {text!r}")
    return matches[0].span()


def gold_nodes(surface, graph, concepts):
    """Match the annotated participant directly to AMR concepts, names or an occupational role."""
    if surface in {"Mira", "Nora"}:
        names = {
            a["source"]
            for a in graph["attributes"]
            if a["role"] == ":op1" and a["value"] == json.dumps(surface)
        }
        return {
            e["source"]
            for e in graph["edges"]
            if e["role"] == ":name"
            and e["target"] in names
            and concepts[e["source"]] == "person"
        }
    nodes = {
        node for node, word in concepts.items() if word.casefold() == surface.casefold()
    }
    if surface in {"report", "pump"}:
        # AMR can represent the nominal argument with a predicate sense.
        nodes.update(
            node
            for node, word in concepts.items()
            if re.fullmatch(surface + r"-\d\d", word)
        )
    if surface == "engineer":
        nodes.update(
            e["target"]
            for e in graph["edges"]
            if e["role"] == ":ARG0"
            and concepts[e["target"]] == "person"
            and re.fullmatch(r"engineer-\d\d", concepts[e["source"]])
        )
    return nodes


def grade_native(case, graph, mentions):
    if not graph:
        count = sum(identity is not None for _, identity, _ in case.get("mentions", []))
        return {
            "checks": {"decoded": False},
            "labeled_roles": count,
            "correct_roles": 0,
            "aligned_roles": 0,
        }
    root = graph["root"]
    concepts = {n["id"]: n["concept"] for n in graph["nodes"]}
    roles = {
        (concepts[e["source"]], e["role"], concepts[e["target"]])
        for e in graph["edges"]
    }
    attrs = {(a["source"], a["role"], a["value"]) for a in graph["attributes"]}
    checks = {}
    labeled = correct = aligned = 0
    contrast = case.get("contrast")
    if contrast in ("also", "only"):
        opposite = "only" if contrast == "also" else "also"
        checks["discuss with the specified focus"] = (
            concepts[root] == "discuss-01"
            and ("discuss-01", ":mod", contrast) in roles
            and ("discuss-01", ":mod", opposite) not in roles
        )
        checks["aspects of the contact situation"] = {
            ("discuss-01", ":ARG1", "aspect"),
            ("aspect", ":topic", "situation"),
            ("situation", ":mod", "contact-01"),
            ("situation", ":mod", "language"),
            ("language", ":name", "name"),
        } <= roles
        checks["language named Eegimaa"] = any(
            (e["target"], ":op1", '"Eegimaa"') in attrs
            for e in graph["edges"]
            if e["role"] == ":name" and concepts[e["source"]] == "language"
        )
    elif contrast in ("when", "because"):
        temporal = ("crack-02", ":time", "cool-01") in roles
        causal = {
            ("cause-01", ":ARG0", "cool-01"),
            ("cause-01", ":ARG1", "crack-02"),
        } <= roles
        checks["time versus cause"] = (
            temporal and not causal if contrast == "when" else causal and not temporal
        )
    elif contrast == "negation":
        checks["negated tiredness"] = (
            concepts[root] == "tire-03" and (root, ":polarity", "-") in attrs
        )
        checks["same person tired and watching"] = any(
            {"watch-01", "tire-03"}
            <= {
                concepts[e["source"]]
                for e in graph["edges"]
                if e["target"] == node and e["role"] == ":ARG0"
            }
            for node, word in concepts.items()
            if word == "you"
        )
    else:
        checks["predicate"] = re.sub(r"-\d\d$", "", concepts[root]) == case["predicate"]
        if modifier := case.get("modifier"):
            allowed = (
                {":time"}
                if modifier == "yesterday"
                else {":mod", ":frequency", ":time"}
            )
            checks[modifier] = any(
                e["source"] == root
                and e["role"] in allowed
                and concepts[e["target"]] == modifier
                for e in graph["edges"]
            )
        for surface, identity, role in case["mentions"]:
            if role is None:
                checks["impersonal weather"] = all(c != "it" for c in concepts.values())
                continue
            nodes = gold_nodes(surface, graph, concepts)
            targets = nodes & {
                e["target"]
                for e in graph["edges"]
                if checks["predicate"]
                and e["source"] == root
                and e["role"] == ":" + role
            }
            checks[f"{role} {surface}"] = bool(targets)
            if identity is not None:
                labeled += 1
                correct += bool(targets)
                span = span_of(case["text"], surface)
                aligned += int(
                    any(
                        (m["start"], m["end"]) == span and m["node"] in targets
                        for m in mentions
                    )
                )
    return {
        "checks": checks,
        "labeled_roles": labeled,
        "correct_roles": correct,
        "aligned_roles": aligned,
    }


def parity(native, delta, offset, text):
    a = asdict(native)
    b = delta["segment"]
    graph = a.pop("graph")
    result = (
        {k: graph[k] == b["graph"][k] for k in ("root", "nodes", "edges", "attributes")}
        if (graph and b["graph"])
        else {"graph": graph == b["graph"]}
    )
    result["status_and_id"] = all(a[k] == b[k] for k in ("status", "detail", "id"))
    result["source_and_offsets"] = (
        a["start"] + offset,
        a["end"] + offset,
        text[a["start"] : a["end"]],
    ) == (b["start"], b["end"], delta["text"])
    return result


def trace_references(items):
    anchors = {}
    created = {}
    references, ungrounded = [], []
    for case, delta in items:
        for surface, identity, _ in case.get("mentions", []):
            span = span_of(case["text"], surface)
            mention = next(
                (m for m in delta["mentions"] if (m["start"], m["end"]) == span), {}
            )
            decision = (mention.get("decisions") or [{}])[-1]
            entity = decision.get("entity")
            key = (case["source"], identity)
            if identity is None:
                ungrounded.append(
                    {
                        "text": case["text"],
                        "surface": surface,
                        "action": decision.get("action"),
                        "reason": decision.get("reason"),
                        "entity": entity,
                    }
                )
            elif key not in anchors:
                anchor = {
                    "text": case["text"],
                    "surface": surface,
                    "delta_id": delta["delta_id"],
                    "source": case["source"],
                    "sequence": case["sequence"],
                    "source_span": [
                        mention.get("source_start"),
                        mention.get("source_end"),
                    ],
                    "mention_id": mention.get("id"),
                    "entity": entity if decision.get("action") == "create" else None,
                }
                anchors[key] = anchor
                if anchor["entity"] is not None:
                    created[entity] = anchor
            else:
                expected = anchors[key]
                actual = created.get(entity)
                antecedents = decision.get("antecedents", [])
                evidence = decision.get("profile_evidence", [])
                supported = False
                if actual and (
                    actual["mention_id"] in antecedents
                    or actual["delta_id"] in evidence
                ):
                    source = get_delta(actual["delta_id"])
                    supported = bool(
                        source
                        and source["text"] == actual["text"]
                        and any(
                            m["id"] == actual["mention_id"]
                            and m["surface"] == actual["surface"]
                            and m["decisions"][0].get("entity") == entity
                            for m in source["mentions"]
                        )
                    )
                references.append(
                    {
                        "source": case["source"],
                        "text": case["text"],
                        "surface": surface,
                        "expected": expected,
                        "actual": actual,
                        "chosen_entity": entity,
                        "delta_id": delta["delta_id"],
                        "action": decision.get("action"),
                        "reason": decision.get("reason"),
                        "antecedent_ids": antecedents,
                        "profile_delta_ids": evidence,
                        "prior_evidence_verified": supported,
                        "correct": decision.get("action") == "link"
                        and entity is not None
                        and entity == expected["entity"],
                    }
                )
    return {
        "references": references,
        "ungrounded": ungrounded,
        "correct": sum(r["correct"] for r in references),
        "wrong": sum(r["action"] == "link" and not r["correct"] for r in references),
        "deferred": sum(r["action"] == "defer" for r in references),
        "spurious": sum(r["entity"] is not None for r in ungrounded),
    }


def evaluate():
    inputs = cases()
    native = []
    native_grades = []
    for case in inputs:
        doc = extract_graph(case["text"])
        (seg,) = doc.segments
        if doc.source.text() != case["text"]:
            raise ValueError("Parser source mismatch")
        native.append(seg)
        # AMRBART emits a graph. The span adapter is used only for scoring its roles.
        mentions = [vars(m) for m in aligned_mentions(seg, case["text"])]
        native_grades.append(grade_native(case, asdict(seg)["graph"], mentions))

    store = configured_store()
    models = encoders()

    class WithoutClusters:
        """Keep vectors and the same-role fallback while withholding model predictions."""

        vectors = models.vectors

        def clusters(self, text):
            return []

    arms = {}
    for mode in (
        "production",
        "dense_only",
        "dense_with_fallback",
        "dense_with_local_coref",
    ):
        collection = "eval-meaning-" + uuid4().hex
        offsets = Counter()
        items, grades = [], []
        for case, segment, native_grade in zip(inputs, native, native_grades):
            if mode != "production" and "contrast" in case:
                continue
            text, src, seq = case["text"], case["source"], case["sequence"]
            if mode == "production":
                receipt = ingest(text, src, seq, collection)
            else:

                def frozen(raw, ident, start, end, expected=text, saved=segment):
                    if raw != expected or ident != saved.id:
                        raise ValueError(
                            "Frozen parse does not correspond to incoming segment"
                        )
                    return replace(saved, start=start, end=end)

                receipt = ingest_passage(
                    store,
                    text,
                    src,
                    seq,
                    collection,
                    parser=frozen,
                    coref=mode != "dense_only",
                    dense=True,
                    models=WithoutClusters()
                    if mode == "dense_with_fallback"
                    else models,
                )
            (did,) = receipt["delta_ids"]
            delta = get_delta(did)
            items.append((case, delta))
            grade = grade_native(case, delta["segment"]["graph"], delta["mentions"])
            comparisons = parity(segment, delta, offsets[src], text)
            comparisons["source_record"] = (
                delta["collection"],
                delta["source_id"],
                delta["sequence"],
            ) == (collection, src, seq)
            offsets[src] += len(text)
            grades.append(
                {
                    "text": text,
                    "source": src,
                    "sequence": seq,
                    "contrast": case.get("contrast"),
                    "delta_id": did,
                    "parser": native_grade,
                    "stored": grade,
                    "parity": comparisons,
                    "penman": segment.graph.to_penman() if segment.graph else None,
                }
            )
        arms[mode] = {
            "collection": collection,
            "identity": trace_references(items),
            "exact_native_segments": sum(all(c["parity"].values()) for c in grades),
            "segments": len(grades),
        }
        if mode == "production":
            arms[mode]["cases"] = grades
            arms[mode]["native_scores"] = {
                arm: {
                    "local_cases_passed": sum(
                        all(c[arm]["checks"].values())
                        for c in grades
                        if not c["contrast"]
                    ),
                    "contrasts_passed": sum(
                        all(c[arm]["checks"].values()) for c in grades if c["contrast"]
                    ),
                    **{
                        k: sum(c[arm][k] for c in grades)
                        for k in ("labeled_roles", "correct_roles", "aligned_roles")
                    },
                }
                for arm in ("parser", "stored")
            }
    return arms


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = evaluate()
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                k: {
                    field: arm["identity"][field]
                    for field in ("correct", "wrong", "deferred", "spurious")
                }
                for k, arm in result.items()
            }
        )
    )
