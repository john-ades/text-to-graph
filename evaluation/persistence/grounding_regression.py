"""Replay frozen ground truth through the incremental v4 writer in an evaluation database."""

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import torch
from pruning import frozen_segments

from text_to_graph.encoders import encoders
from text_to_graph.ingestion import ingest_passage
from text_to_graph.store import configured_store

HERE = Path(__file__).parent


def run(cache, output, extended=False, version=4):
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
    torch.set_num_threads(3)
    store = configured_store()
    store.resolver_version = version
    models = encoders()
    result = {}
    groups = {
        "prose": "revision-prose",
        "audit": "revision-audit",
        "controls": "short-pronouns",
    }
    if extended:
        groups.update(
            {k: "revision-" + k for k in ("scenes", "cup", "transfer", "confirmation")}
        )
    for group, filename in groups.items():
        cases = json.loads((HERE / (filename + ".json")).read_text())
        if group == "prose":
            cases = cases["passages"]
        cases_text = [
            {"context": t, "probe": t}
            for case in cases
            for t in (case.get("texts") or [case["context"], case["probe"]])
        ]
        file = (
            (group + "-parses.json")
            if group in {"audit", "confirmation", "transfer"}
            else "parses.json"
        )
        segments = frozen_segments(cases_text, cache / file)
        rows = []
        for case in cases:
            col = "eval-ground-v4-" + uuid4().hex

            def parser(t, ident, a, b, frozen=segments):
                return replace(frozen[t], start=a, end=b)

            texts = case.get("texts") or [case["context"], case["probe"]]
            ids = []
            for i, t in enumerate(texts):
                separate = i > 0 and case.get("separate_sources", False)
                receipt = ingest_passage(
                    store,
                    t,
                    "other" if separate else "story",
                    0 if separate else i,
                    col,
                    models=models,
                    parser=parser,
                    spans=[(0, len(t))],
                )
                ids.extend(receipt["delta_ids"])
            with store.session() as session:

                def read(did, order=None):
                    return session.execute_read(store.read, did, order)

                intro = read(ids[0])["mentions"]
                options = {m["surface"]: m["decisions"][0].get("entity") for m in intro}
                targets = case.get("targets") or {
                    case["target"]: case.get("antecedent")
                }
                for surface, expected in targets.items():
                    start = (
                        case["target_span"][0]
                        if "target_span" in case
                        else texts[1].index(surface)
                    )
                    for i in range(1, len(ids)):
                        cutoff = read(ids[i])["collection_order"]
                        mention = next(
                            (
                                m
                                for m in read(ids[1], cutoff)["mentions"]
                                if (m["start"], m["end"], m["surface"])
                                == (start, start + len(surface), surface)
                            ),
                            {},
                        )
                        decision = (mention.get("decisions") or [{}])[-1]
                        entity = decision.get("entity")
                        state = (
                            decision.get("state", "resolved" if entity else "pending")
                            if mention
                            else "missing"
                        )
                        want = (
                            case["expected"][i - 1] if "expected" in case else expected
                        )
                        origins = {
                            m["decisions"][0].get("entity")
                            for m in intro
                            if (
                                [m["start"], m["end"]] == case["antecedent_span"]
                                if "antecedent_span" in case
                                else m["surface"] == want
                            )
                        } - {None}
                        ok = entity in origins
                        if want in (None, "pending"):
                            ok = (
                                bool(mention)
                                and not entity
                                and state
                                in (
                                    {"pending", "nonreferential"}
                                    if want is None
                                    else {"pending"}
                                )
                            )
                        elif want == "disputed":
                            claims = {options.get(k) for k in case["candidates"]}
                            ok = (
                                state == "disputed"
                                and not entity
                                and None not in claims
                                and len(claims) == 2
                                and claims == set(decision.get("claims", []))
                            )
                        rows.append(
                            {
                                "work": case.get("work"),
                                "stream": case.get("scene"),
                                "branch": case.get("branch"),
                                "text": texts[i],
                                "target": surface,
                                "found": bool(mention),
                                "state": state,
                                "expected": want,
                                "correct": ok,
                                "wrong": bool(entity and not ok),
                                "delta": ids[1],
                                "order": cutoff,
                                "reason": decision.get("reason"),
                            }
                        )
            result[group] = rows
            output.write_text(json.dumps(result, indent=2))
        print(group, sum(r["correct"] for r in rows), len(rows), flush=True)
    store.driver.close()
    configured_store.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--extended", action="store_true")
    p.add_argument("--version", type=int, choices=(4, 5), default=4)
    args = p.parse_args()
    run(args.cache, args.output, args.extended, args.version)
