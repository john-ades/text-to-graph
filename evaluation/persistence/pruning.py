"""Compare identity decisions on frozen short passages using the live Neo4j writer."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from meaning import parity, span_of, trace_references
from paired import p95

from text_to_graph import extract_graph, get_delta, ingest
from text_to_graph.encoders import Encoders, encoders
from text_to_graph.graph import Attribute, Edge, Node, Segment, SemanticGraph
from text_to_graph.ingestion import ingest_passage
from text_to_graph.setup import MODEL, REVISION, model_dir, verified
from text_to_graph.store import Store, configured_store

FIXTURE = Path(__file__).with_name("short-pronouns.json")
KNOWN_AMBIGUITY = {
    "kind": "known",
    "context": "Nora met Ava.",
    "probe": "She smiled.",
    "targets": {"She": None},
}
WARMUP = {
    "context": "Mira filed a report.",
    "probe": "She amended it.",
    "targets": {"She": "Mira"},
}
NORA = {
    "context": "Nora borrowed a book.",
    "probe": "She returned it.",
    "targets": {"She": "Nora", "it": "book"},
}
LINGMESS_REVISION = "fa5d8a827a09388d03adbe9e800c7d8c509c3935"
LINGMESS_SHA256 = "d11d20532e7363dd1f2d13f2fc2deb5e89839dfd47733eda017f7a317a5b21af"


def frozen_segments(cases, cache):
    texts = dict.fromkeys(
        text for case in cases for text in (case["context"], case["probe"])
    )
    if cache is None or not cache.exists():
        result = {}
        for text in texts:
            (result[text],) = extract_graph(text).segments
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            saved = {
                "model": MODEL,
                "revision": REVISION,
                "segments": {s: asdict(seg) for s, seg in result.items()},
            }
            temporary = cache.with_name(f"{cache.name}.{uuid4().hex}.tmp")
            temporary.write_text(json.dumps(saved, ensure_ascii=False) + "\n")
            temporary.replace(cache)
        return result
    data = json.loads(cache.read_text())
    if (data["model"], data["revision"]) != (MODEL, REVISION):
        raise ValueError("Frozen AMRs are from a different model")
    result = {}
    for text in texts:
        stored = data["segments"][text].copy()
        g = stored.pop("graph")
        graph = (
            None
            if g is None
            else SemanticGraph(
                g["root"],
                [Node(**n) for n in g["nodes"]],
                [Edge(**e) for e in g["edges"]],
                [Attribute(**a) for a in g["attributes"]],
            )
        )
        result[text] = Segment(graph=graph, **stored)
    return result


def parse_digest(segments):
    raw = json.dumps(
        {s: asdict(seg) for s, seg in segments.items()},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


class StockEncoders:
    """Run the pinned library's public inference directly using the same loaded weights."""

    def __init__(self, models):
        self.models = models
        self.vectors = models.vectors

    def clusters(self, text):
        with self.models.lock:
            pred = self.models.coref.predict(texts=[text])[0]
        return [
            [s for s in cluster if s is not None]
            for cluster in pred.get_clusters(as_strings=False)
        ]


class FourMentionEncoders(StockEncoders):
    def clusters(self, text):
        return self.models.clusters(text, keep_four=True)


def score_target(context, probe, surface, expected):
    span = span_of(probe["text"], surface)
    mention = next((m for m in probe["mentions"] if (m["start"], m["end"]) == span), {})
    decision = (mention.get("decisions") or [{}])[0]
    eid = decision.get("entity")
    prior = [
        m for m in context["mentions"] if eid and m["decisions"][0].get("entity") == eid
    ]
    evidence = decision.get("antecedents", [])
    expected_span = span_of(context["text"], expected) if expected is not None else None
    supported = any(
        (p["start"], p["end"]) == expected_span
        and (
            p["id"] in evidence
            or context["delta_id"] in decision.get("profile_evidence", [])
        )
        for p in prior
    )
    if eid:
        outcome = (
            "correct_link"
            if expected is not None and supported and decision["action"] == "link"
            else "wrong_link"
        )
    else:
        outcome = "missed_link" if expected is not None else "no_link"
    return {
        "surface": surface,
        "expected": expected,
        "actual_prior_mentions": [m["surface"] for m in prior],
        "outcome": outcome,
        "action": decision.get("action"),
        "reason": decision.get("reason"),
        "entity": eid,
        "antecedents": evidence,
    }


def nora_layouts():
    """Verify both public ingestion layouts, including canonical provenance and replay."""
    results = {}
    first, second = NORA["context"], NORA["probe"]
    for label, passages in (
        ("single", [first + " " + second]),
        ("split", [first, second]),
    ):
        collection = "eval-short-nora-" + uuid4().hex
        receipts = [
            ingest(text, "library", i, collection) for i, text in enumerate(passages)
        ]
        context, probe = [
            get_delta(did) for receipt in receipts for did in receipt["delta_ids"]
        ]
        decisions = [
            score_target(context, probe, surface, expected)
            for surface, expected in NORA["targets"].items()
        ]
        for decision in decisions:
            expected = next(
                m for m in context["mentions"] if m["surface"] == decision["expected"]
            )
            assert (
                decision["outcome"] == "correct_link"
                and decision["reason"] == "local coreference"
            )
            assert expected["id"] in decision["antecedents"]
        original = "".join(passages)
        for delta in (context, probe):
            for mention in delta["mentions"]:
                assert (
                    original[mention["source_start"] : mention["source_end"]]
                    == mention["surface"]
                )
        replay = [
            ingest(text, "library", i, collection) for i, text in enumerate(passages)
        ]
        assert replay == receipts and get_delta(probe["delta_id"]) == probe
        results[label] = {
            "collection": collection,
            "context_delta": context["delta_id"],
            "probe_delta": probe["delta_id"],
            "resolver_version": probe["resolver_version"],
            "decisions": decisions,
        }
    return results


def public_checks(store, adapter):
    """Exercise the public entry point with the specified trial policy and real parser."""
    collection = "eval-short-local-" + uuid4().hex
    with (
        patch("text_to_graph.ingestion.configured_store", return_value=store),
        patch("text_to_graph.ingestion.encoders", return_value=adapter),
    ):
        layouts = nora_layouts()
        items = []
        for story in json.loads(FIXTURE.with_name("local.json").read_text()):
            for seq, case in enumerate(story["segments"]):
                receipt = ingest(case["text"], story["source"], seq, collection)
                (did,) = receipt["delta_ids"]
                items.append(
                    (dict(case, source=story["source"], sequence=seq), get_delta(did))
                )
        local = trace_references(items)
    return {
        "nora_layouts": layouts,
        "local_collection": collection,
        "local_fixture": local,
    }


def replay_case(store, models, segments, case):
    collection = "eval-short-pronouns-" + uuid4().hex
    deltas, seconds = [], []
    for i, text in enumerate((case["context"], case["probe"])):
        segment = segments[text]
        source, seq = (
            ("probe", 0) if i and case.get("separate_sources") else ("story", i)
        )

        def frozen(raw, ident, start, end, saved=segment, expected=text):
            if raw != expected or ident != saved.id:
                raise ValueError("Frozen parse does not match the incoming segment")
            return replace(saved, start=start, end=end)

        before = perf_counter()
        receipt = ingest_passage(
            store, text, source, seq, collection, models=models, parser=frozen
        )
        seconds.append(perf_counter() - before)
        (did,) = receipt["delta_ids"]
        with store.session() as session:
            delta = session.execute_read(store.read, did)
        offset = len(case["context"]) if seq else 0
        if not all(parity(segment, delta, offset, text).values()):
            raise ValueError("Stored segment differs from frozen input")
        deltas.append(delta)
    context, probe = deltas
    return {
        "collection": collection,
        "context_delta": context["delta_id"],
        "probe_delta": probe["delta_id"],
        "decisions": [
            score_target(context, probe, surface, expected)
            for surface, expected in case["targets"].items()
        ],
    }, seconds


def paired_changes(cases, stock, candidate):
    changes = {
        "new_wrong_links": [],
        "lost_correct_links": [],
        "gained_correct_links": [],
    }
    for case, left, right in zip(cases, stock, candidate, strict=True):
        for a, b in zip(left["decisions"], right["decisions"], strict=True):
            label = {
                "context": case["context"],
                "probe": case["probe"],
                "surface": a["surface"],
            }
            old, new = a["outcome"], b["outcome"]
            if new == "wrong_link" and (
                old != new or a["actual_prior_mentions"] != b["actual_prior_mentions"]
            ):
                changes["new_wrong_links"].append(label)
            if old == "correct_link" and new != old:
                changes["lost_correct_links"].append(label)
            if new == "correct_link" and new != old:
                changes["gained_correct_links"].append(label)
    return changes


def scores_by_kind(cases, batch):
    return {
        kind: dict(
            Counter(
                d["outcome"]
                for case, row in zip(cases, batch, strict=True)
                if case["kind"] == kind
                for d in row["decisions"]
            )
        )
        for kind in ("clear", "ambiguous", "ungrounded")
    }


def replacement(cache, baseline_path):
    import gc

    import spacy
    import torch
    from huggingface_hub import snapshot_download

    torch.set_num_threads(3)
    reference = json.loads(baseline_path.read_text())
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["fixture_sha256"]:
        raise ValueError("Replacement and baseline must use the same labeled passages")
    cases = json.loads(raw)
    segments = frozen_segments([*cases, KNOWN_AMBIGUITY, WARMUP, NORA], cache)
    fingerprint = parse_digest(segments)
    if fingerprint != reference["parses_sha256"]:
        raise ValueError("Replacement and baseline must use identical native AMRs")
    path = Path(
        snapshot_download(
            "biu-nlp/lingmess-coref",
            revision=LINGMESS_REVISION,
            cache_dir=model_dir().parents[1] / "identity",
            allow_patterns=["*.json", "merges.txt", "vocab.txt", "pytorch_model.bin"],
        )
    )
    if not verified(path / "pytorch_model.bin", LINGMESS_SHA256):
        raise ValueError("LingMess checkpoint checksum mismatch")
    store, models = configured_store(), Encoders()
    store = Store(store.driver, store.database)
    store.resolver_version = 1
    store.coref_revision = LINGMESS_REVISION
    del models.coref
    gc.collect()
    from fastcoref import LingMessCoref

    models.coref = LingMessCoref(
        str(path), device="cpu", nlp=spacy.blank("en"), enable_progress_bar=False
    )
    adapter = StockEncoders(models)
    replay_case(store, adapter, segments, WARMUP)
    rows, times = [], []
    for case in cases:
        row, seconds = replay_case(store, adapter, segments, case)
        rows.append(row)
        times.extend(seconds)
    changes = paired_changes(
        cases, reference["decisions_in_fixture_order"]["stock"], rows
    )
    nora, _ = replay_case(store, adapter, segments, NORA)
    known, _ = replay_case(store, adapter, segments, KNOWN_AMBIGUITY)
    return {
        "model": "biu-nlp/lingmess-coref",
        "revision": LINGMESS_REVISION,
        "fixture_sha256": reference["fixture_sha256"],
        "parses_sha256": fingerprint,
        "cases": len(cases),
        "scores": scores_by_kind(cases, rows),
        "changes": changes,
        "heldout_gate_passed": not (
            changes["new_wrong_links"] or changes["lost_correct_links"]
        ),
        "warmed_latency": {
            "calls": len(times),
            "mean_seconds": mean(times),
            "median_seconds": median(times),
            "p95_seconds": p95(times),
        },
        "decisions_in_fixture_order": rows,
        "nora": nora,
        "known_ambiguity": known,
    }


def evaluate(cache):
    import torch

    torch.set_num_threads(3)
    raw = FIXTURE.read_bytes()
    cases = json.loads(raw)
    assert Counter(c["kind"] for c in cases) == {
        "clear": 12,
        "ambiguous": 8,
        "ungrounded": 4,
    }
    segments = frozen_segments([*cases, KNOWN_AMBIGUITY, WARMUP, NORA], cache)
    store, models = configured_store(), encoders()
    stock = Store(store.driver, store.database)
    stock.resolver_version = 1
    trial = Store(store.driver, store.database)
    trial.resolver_version = 2
    settings = {
        "stock": (stock, StockEncoders(models)),
        "four_mentions": (trial, FourMentionEncoders(models)),
    }
    rows, known, times, order = {}, {}, {k: [] for k in settings}, []
    for arm in ("stock", "four_mentions", "four_mentions", "stock"):
        selected, adapter = settings[arm]
        replay_case(selected, adapter, segments, WARMUP)
        batch, elapsed = [], []
        for case in cases:
            row, durations = replay_case(selected, adapter, segments, case)
            batch.append(row)
            elapsed.extend(durations)
        if arm in rows:
            if any(paired_changes(cases, rows[arm], batch).values()) or any(
                paired_changes(cases, batch, rows[arm]).values()
            ):
                raise RuntimeError("Repeated resolver decisions differ")
        else:
            rows[arm] = batch
            known[arm], _ = replay_case(selected, adapter, segments, KNOWN_AMBIGUITY)
        order.append(
            {
                "arm": arm,
                "calls": len(elapsed),
                "mean_seconds": mean(elapsed),
                "p95_seconds": p95(elapsed),
            }
        )
        times[arm].extend(elapsed)
        print(f"{arm} completed {len(cases)} passages", flush=True)
    scores = {arm: scores_by_kind(cases, batch) for arm, batch in rows.items()}
    changes = paired_changes(cases, rows["stock"], rows["four_mentions"])
    return {
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "parses_sha256": parse_digest(segments),
        "cases": len(cases),
        "scores": scores,
        "changes": changes,
        "heldout_gate_passed": not (
            changes["new_wrong_links"] or changes["lost_correct_links"]
        ),
        "runs": order,
        "warmed_latency": {
            arm: {
                "calls": len(v),
                "mean_seconds": mean(v),
                "median_seconds": median(v),
                "p95_seconds": p95(v),
            }
            for arm, v in times.items()
        },
        "decisions_in_fixture_order": rows,
        "known_ambiguity": {"case": KNOWN_AMBIGUITY, "decisions": known},
        "public_checks": public_checks(*settings["four_mentions"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--parses",
        type=Path,
        help="save or reuse the native segments from the pinned AMRBART model",
    )
    parser.add_argument(
        "--lingmess-against",
        type=Path,
        help="compare the pinned LingMess checkpoint with a recorded stock run",
    )
    args = parser.parse_args()
    result = (
        replacement(args.parses, args.lingmess_against)
        if args.lingmess_against
        else evaluate(args.parses)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "scores",
                    "changes",
                    "heldout_gate_passed",
                    "warmed_latency",
                )
            }
        )
    )
