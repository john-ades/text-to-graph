"""Paraphrase a semantic export in an isolated, source-free local model request."""

import argparse
import asyncio
import json
import re
from pathlib import Path

from extract import BENCH, rows

PROMPT = """You are given a semantic graph. Write a short, natural English
paraphrase of what its speaker or author said. Use ordinary prose, without
discussing JSON, node names, or the extraction process. Preserve the details
that are connected. If a material participant or reading is unknown, express
that uncertainty briefly. Do not connect isolated mentions by guessing.

Read every edge from source to target. SUBJECT and OBJECT link participants
to that predicate. Use its lexical meaning to interpret their roles. A subject
can be the experiencer of a state or the thing that undergoes a change.
attributed_to names the speaker. It does not identify who performed the action.
An unresolved predicate record just means the verb has no dictionary frame.
Its lexical meaning and its edges are usable. An unresolved personal reference
can still be a participant. A routing_role is a candidate, not a settled fact.
An argument quantifier and its restrictors describe the instances covered by
that role. A restriction is not an independently asserted event. Respect the
scope, direction and certainty of every claim. Return only the paraphrase."""


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def blind_view(view):
    # Alphabetical labels keep source order out of the reader's prompt. Occurrences
    # with identical labels keep distinct identities, including repeated events.
    nodes = sorted(
        view["nodes"], key=lambda n: (n["kind"], n["label"], n.get("lemma", ""))
    )
    ids = {n["id"]: f"n{i}" for i, n in enumerate(nodes, 1)}

    def clean(value):
        if isinstance(value, dict):
            return {
                k: clean(v)
                for k, v in value.items()
                if k
                not in {"evidence", "quote", "text", "start", "end", "reader", "rule"}
                and v is not None
            }
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str):
            if value in ids:
                return ids[value]
            if re.match(r"^(?:mention|event|entity|value|s|t):\d", value):
                raise ValueError(f"Unexpected unresolved source identifier {value!r}")
        return value

    return {
        "nodes": [clean(n) for n in nodes],
        **{
            key: sorted((clean(r) for r in view[key]), key=encoded)
            for key in ("edges", "unresolved")
            if key in view
        },
    }


async def read_file(client, model, records, destination, transform):
    # Each independent inference contains exactly two messages, no source IDs,
    # examples, questions, comparison partners, or conversation history.
    with destination.open("w", encoding="utf-8") as out:
        for record in records:
            graph = blind_view(transform(record))
            result = await client.chat.completions.create(
                model=model,
                temperature=0,
                seed=42,
                max_tokens=320,
                messages=[
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": encoded(graph)},
                ],
            )
            choice = result.choices[0]
            if choice.finish_reason != "stop" or not choice.message.content:
                raise ValueError(f"Incomplete response for {record['id']}")
            data = {
                "id": record["id"],
                "mode": record["mode"],
                "reading": choice.message.content,
            }
            out.write(json.dumps(data, ensure_ascii=False) + "\n")
            out.flush()


def main():
    from text_to_graph.graphiti_runtime import local_client

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with args.graphs.open() as stream:
        records = [json.loads(line) for line in stream]
    wanted = {r["source"] for r in rows(BENCH / "questions.tsv") if r["lang"] == "en"}
    selected = [
        r
        for r in records
        if r["mode"] == "supplied"
        and r["id"] in wanted | {"focus/right", "Macbeth 1.1"}
        or (r["mode"], r["id"]) == ("auto", "GUM_whow_mice")
    ]
    if len(selected) != len(wanted) + 3:
        raise ValueError("Input capture is incomplete")
    if args.pilot:
        from pilot import candidate_view as transform
    else:

        def transform(record):
            return record["grounded"]

    with local_client() as local:
        asyncio.run(read_file(local.client, local.model, selected, args.destination, transform))


if __name__ == "__main__":
    main()
