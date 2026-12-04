"""Align optional reader claims to document-local predicate and argument evidence."""

import asyncio
import json
from copy import deepcopy
from typing import Literal

from pydantic import BaseModel


class Reading(BaseModel):
    fact_index: int
    trigger: str
    subject: str
    object: str
    speaker: str
    status: Literal[
        "asserted",
        "negative",
        "questioned",
        "directive",
        "possibility",
        "obligation",
        "permission",
        "future",
        "conditional",
        "reported",
        "unknown",
    ]


class Readings(BaseModel):
    readings: list[Reading]


def chunks_for(text):
    # Keep aligned passages within the small local generator's context.
    import re

    from .pipeline import bounded

    chunks = []
    for a, z in bounded(text, 0, len(text)):
        while z - a > 1400:
            window = text[a : a + 1400]
            cuts = list(re.finditer(r"[.!?。！？](?=\s)|\n", window))
            cut = cuts[-1].end() if cuts else window.rfind(" ")
            cut = cut if cut > 0 else len(window)
            chunks.append((a, text[a : a + cut]))
            a += cut
        if text[a:z].strip():
            chunks.append((a, text[a:z]))
    return chunks


async def readings(client, passage, facts):
    from graphiti_core.prompts.models import Message

    instruction = (
        "Extract grounded clauses. Copy each predicate, its grammatical subject and direct object, "
        "and its explicit speaker label exactly from the passage. Use empty strings for absent roles. "
        "Preserve polarity, speech act and modality. Withhold uncertain readings."
    )
    if facts is not None:
        instruction += (
            " Return only readings entailed by the passage AND described by a candidate fact, "
            "with its index. Reject a fact that reverses participants, invents an event, or omits "
            "a qualification that changes its meaning."
        )
    else:
        instruction += " Use fact_index zero."
    data = {"passage": passage}
    if facts is not None:
        data["candidates"] = facts
    result = await client.generate_response(
        [
            Message(role="system", content=instruction),
            Message(role="user", content=json.dumps(data, ensure_ascii=False)),
        ],
        response_model=Readings,
    )
    return Readings.model_validate(result).readings


def merge(b, offset, passage, reading, reader):
    """Require a unique predicate occurrence and parser support for every added role."""

    def locate(quote):
        if not quote or passage.count(quote) != 1:
            return None
        start = offset + passage.index(quote)
        return start, start + len(quote)

    trigger = locate(reading.trigger)
    if trigger is None:
        return False
    if any(
        r["start"] <= trigger[0] < r["end"] and r.get("routing_status") == "tentative"
        for r in b.graph.profile.get("routes", [])
    ):
        return False
    tokens = {t["id"]: t for t in b.graph.tokens}

    def bounds(token):
        span = b.spans[token["evidence"]]
        return span["start"], span["end"]

    anchors = [
        t
        for t in tokens.values()
        if bounds(t) == trigger and t["pos"] in {"VERB", "ADJ", "NOUN"}
    ]
    if len(anchors) != 1:
        return False
    anchor = anchors[0]
    events = [
        n
        for n in b.graph.nodes
        if n["kind"] == "event" and n["evidence"][0] == anchor["evidence"]
    ]
    if len(events) > 1:
        return False
    event = events[0] if events else None
    if event:
        scope = event["scope"]
        statuses = {
            scope.get("modal_force"),
            scope.get("time_reference"),
            scope.get("speech_act"),
        }
        if scope.get("condition"):
            statuses.add("conditional")
        if scope.get("reported_by") or scope.get("attributed_to"):
            statuses.add("reported")
        if scope.get("polarity") == "negative":
            statuses.add("negative")
        elif scope.get("polarity") == "positive" and not scope.get("condition"):
            statuses.add(scope.get("modality"))
        if reading.status not in statuses:
            return False
        if reading.speaker:
            speaker = b.nodes.get(scope.get("attributed_to"), {})
            if reading.speaker.casefold() != speaker.get("label", "").casefold():
                return False
    links = []
    for role, quote, deps in [
        ("SUBJECT", reading.subject, {"nsubj", "csubj"}),
        ("OBJECT", reading.object, {"dobj", "obj", "attr", "acomp"}),
    ]:
        if not quote:
            continue
        area = locate(quote)
        if area is None:
            return False
        heads = [
            t
            for t in tokens.values()
            if t.get("head") == anchor["id"]
            and t["dependency"] in deps
            and area[0] <= bounds(t)[0] < bounds(t)[1] <= area[1]
        ]
        if len(heads) != 1:
            return False
        # A quote containing a role head must remain inside that head's subtree.
        members = [t for t in tokens.values() if area[0] <= bounds(t)[0] < area[1]]
        if (
            not members
            or bounds(members[0])[0] != area[0]
            or bounds(members[-1])[1] != area[1]
        ):
            return False
        for t in members:
            seen = set()
            while t["id"] != heads[0]["id"]:
                if t["id"] in seen or t.get("head") not in tokens:
                    return False
                seen.add(t["id"])
                t = tokens[t["head"]]
        links.append((role, area))
    if not links:
        return False
    # New events require positive independent syntactic evidence for assertion.
    # Qualified clauses need a native scope owner to preserve nested attribution.
    if event is None and (
        reading.status != "asserted"
        or reading.speaker
        or anchor["dependency"].lower() != "root"
        or any(
            t.get("head") == anchor["id"]
            and t["dependency"] in {"aux", "neg", "mark", "cop"}
            for t in tokens.values()
        )
        or "VerbForm=Fin" not in anchor.get("features", "")
        or "Mood=Imp" in anchor.get("features", "")
        or any(c in passage for c in '?"“”«»：:')
        or not any(role == "SUBJECT" for role, _ in links)
    ):
        return False
    lang = b.spans[anchor["evidence"]]["language"]
    existing = [e for e in b.graph.edges if event and e["source"] == event["id"]]
    added = False
    for role, (start, end) in links:
        span = f"s:{start}:{end}"
        if any(
            e["predicate"] == role
            or (
                span in e["evidence"]
                and e["predicate"] not in {"MENTION_OF", "HAS_PART"}
            )
            for e in existing
        ):
            continue
        targets = [
            n["id"]
            for n in b.graph.nodes
            if n["kind"] in {"entity", "value"} and span in n["evidence"]
        ]
        if len(targets) > 1:
            continue
        if event is None:
            key = b.node(
                "event",
                anchor["evidence"],
                lemma=anchor["lemma"],
                reader=reader,
                scope={"polarity": "positive", "modality": "asserted"},
            )
            event = b.nodes[key]
        span = b.span(start, end, lang)
        target = (
            targets[0]
            if targets
            else b.node("entity", span, reference_status="unresolved", reader=reader)
        )
        b.edge(event["id"], role, target, [anchor["evidence"], span], reader=reader)
        added = True
    return added


async def propose(text, client, direct=False):
    from .graphiti_local import read_episodes

    chunks = chunks_for(text)
    facts = [] if direct or not chunks else await read_episodes(chunks, client)
    aligned = []
    for index, (offset, passage) in enumerate(chunks):
        candidates = [f for f in facts if index in f["episodes"]]
        if not direct and not candidates:
            continue
        for reading in await readings(client, passage, None if direct else candidates):
            if not direct and not 0 <= reading.fact_index < len(candidates):
                continue
            aligned.append((offset, passage, reading))
    return facts, aligned


async def collect(builder, client):
    facts, aligned = await propose(builder.text, client)
    accepted = sum(
        merge(builder, offset, passage, reading, "graphiti")
        for offset, passage, reading in aligned
    )
    return {
        "status": "complete",
        "accepted": accepted,
        "facts": facts,
    }


def enrich_graph(builder):
    # Stage changes so a failure in a later passage cannot publish a partial merge.
    if not builder.text.strip():
        builder.graph.profile["graphiti"] = {
            "status": "complete",
            "candidates": 0,
            "accepted": 0,
        }
        return
    staged = deepcopy(builder)

    async def run():
        from .graphiti_runtime import local_client

        with local_client() as client:
            async with client.client:
                return await collect(staged, client), client.model

    try:
        from . import models

        # Reserve the same serial worker as the native generator for this request.
        result, model = models._metal_worker.submit(lambda: asyncio.run(run())).result()
    except Exception as exc:  # noqa: BLE001 - preserve the native graph on optional-reader failure
        builder.graph.profile["graphiti"] = {
            "status": "unavailable",
            "reason": str(exc),
        }
    else:
        builder.graph.nodes[:] = staged.graph.nodes
        builder.graph.edges[:] = staged.graph.edges
        builder.graph.evidence[:] = staged.graph.evidence
        builder.nodes, builder.edges, builder.spans = (
            staged.nodes,
            staged.edges,
            staged.spans,
        )
        builder.graph.profile["graphiti"] = {
            "status": result["status"],
            "accepted": result["accepted"],
            "candidates": len(result["facts"]),
            "model": model,
        }
