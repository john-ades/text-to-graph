"""Run one resolver arm per process against the configured Homebrew database."""

import argparse
import hashlib
import json
import resource
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import torch
from paired import p95
from pruning import (
    NORA,
    WARMUP,
    FourMentionEncoders,
    StockEncoders,
    frozen_segments,
    paired_changes,
    parse_digest,
    replay_case,
    scores_by_kind,
)

from text_to_graph.encoders import encoders
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import Store, configured_store

HERE = Path(__file__).parent


def load(name):
    return json.loads((HERE / name).read_text())


def timing(times):
    return {
        "n": len(times),
        "p50": median(times),
        "p95": p95(times),
        "segments_per_second": len(times) / sum(times),
    }


def run(mode, cache, supplement=None):
    torch.set_num_threads(3)
    scenes = load("revision-scenes.json")
    cup = load("revision-cup.json")
    prose = load("revision-prose.json")["passages"]
    shorts = load("short-pronouns.json")
    if supplement:
        extra_fixture = f"revision-{supplement}.json"
        scenes = load(extra_fixture)
        cup, prose, shorts = [], [], []
    cases = (
        [{"context": t, "probe": t} for r in scenes + cup + prose for t in r["texts"]]
        + shorts
        + [NORA, WARMUP]
    )
    segments = frozen_segments(cases, cache)
    models = encoders()
    adapter = {
        "stock": StockEncoders(models),
        "four": FourMentionEncoders(models),
        "revisable": models,
    }[mode]
    cfg = configured_store()
    store = Store(cfg.driver, cfg.database)
    store.resolver_version = {"stock": 1, "four": 2, "revisable": 3}[mode]
    replay_case(store, adapter, segments, WARMUP)

    def read(d):
        with store.session() as s:
            return s.execute_read(store.read, d)

    def stream(case, live=False):
        col = "eval-revisions-" + uuid4().hex
        times = []
        trace = []
        ids = []
        names = {}
        origin = None
        for seq, t in enumerate(case["texts"]):

            def frozen(raw, ident, start, end, expected=t):
                assert raw == expected and ident == segments[expected].id
                return replace(segments[expected], start=start, end=end)

            start = perf_counter()
            receipt = ingest_passage(
                store,
                t,
                "story",
                seq,
                col,
                models=adapter,
                **({} if live else {"parser": frozen}),
            )
            times.append(perf_counter() - start)
            (did,) = receipt["delta_ids"]
            ids.append(did)
            if seq == 0:
                for m in read(did)["mentions"]:
                    entity = m["decisions"][-1].get("entity")
                    if entity:
                        names.setdefault(entity, []).append(m["surface"])
                        if [m["start"], m["end"]] == case.get("antecedent_span"):
                            origin = entity
                continue
            start = case.get("target_span", [case["texts"][1].index(case["target"])])[0]
            m = next(
                (
                    m
                    for m in read(ids[1])["mentions"]
                    if m["start"] == start and m["surface"] == case["target"]
                ),
                None,
            )
            d = m["decisions"][-1] if m else {}
            eid = d.get("entity")
            state = d.get("state", "resolved" if eid else "pending") if m else "missing"
            options = [
                name for c in d.get("candidates", []) for name in names.get(c, [])
            ]
            expected = (
                case["expected"][seq - 1] if "expected" in case else case["antecedent"]
            )
            ok = (
                state == expected
                if expected in ("pending", "disputed")
                else bool(
                    eid
                    and (
                        eid == origin
                        if "antecedent_span" in case
                        else set(names.get(eid, [])) & set(case["candidates"])
                        == {expected}
                    )
                )
            )
            trace.append(
                {
                    "after": seq + 1,
                    "expected": expected,
                    "state": state,
                    "selected": names.get(eid, []),
                    "candidates": options,
                    "revision": d.get("revision"),
                    "evidence": d.get("evidence"),
                    "correct": ok,
                }
            )
        return {"collection": col, "delta_ids": ids, "trace": trace, "seconds": times}

    result = {
        "mode": mode,
        "fixture_hashes": {
            n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
            for n in (
                "revision-scenes.json",
                "revision-cup.json",
                "revision-prose.json",
                "short-pronouns.json",
            )
        },
        "parse_digest": parse_digest(segments),
    }
    times = []
    for group, items in [("scenes", scenes), ("cup", cup), ("prose", prose)]:
        rows = []
        for case in items:
            row = stream(case)
            times.extend(row["seconds"])
            rows.append(row)
        result[group] = rows
        print(
            mode,
            group,
            sum(all(t["correct"] for t in r["trace"]) for r in rows),
            len(rows),
            flush=True,
        )
    if supplement:
        result["transfer_fixture_sha256"] = hashlib.sha256(
            (HERE / extra_fixture).read_bytes()
        ).hexdigest()
        result["frozen_timing"] = timing(times)
        return result
    legacy = [replay_case(store, adapter, segments, c)[0] for c in shorts]
    stock = load("short-pronoun-results.json")["pruning_comparison"][
        "decisions_in_fixture_order"
    ]["stock"]
    result.update(
        short_scores=scores_by_kind(shorts, legacy),
        short_decisions=legacy,
        changes=paired_changes(shorts, stock, legacy),
        frozen_timing=timing(times),
        frozen_peak_client_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    stream(scenes[0], True)  # warm the parser and writer
    live = [stream(x, True) for x in [*scenes[1::12], cup[0], prose[0], prose[1]]]
    result.update(
        live=live,
        live_timing=timing([t for r in live for t in r["seconds"]]),
        live_peak_client_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["stock", "four", "revisable"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--supplement", choices=("transfer", "confirmation", "audit"))
    a = p.parse_args()
    result = run(a.mode, a.cache, a.supplement)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
