"""Follow-up on the same writer with typed, directed edges and two worked examples."""

import argparse
import json
from pathlib import Path

from evaluation.graph_writer.run import call, server

KEYS = ["head", "role", "tail", "cue"]
ROLES = [
    "agent",
    "patient",
    "experiencer",
    "addressee",
    "speaker",
    "content",
    "status",
    "polarity",
    "modality",
    "focus",
    "quantifier",
    "restrictor",
    "possessor",
    "spatial",
    "direction",
    "manner",
    "degree",
    "comparison",
    "time",
    "duration",
    "before",
    "simultaneous",
    "cause",
    "condition",
    "exception",
    "alternative",
    "reference",
    "topic",
    "value",
    "unit",
    "attribute",
    "other",
]
STRING = {"type": "string"}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["links"],
    "properties": {
        "links": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": KEYS,
                "properties": {
                    key: {"type": "string", "enum": ROLES} if key == "role" else STRING
                    for key in KEYS
                },
            },
        }
    },
}
SYSTEM = """Read the full passage and write its meaning as a graph. Use short
English labels for concepts. Give each occurrence a label such as weigh#1.
When a link describes an occurrence, its head is the occurrence. Use the same
label wherever that occurrence is mentioned. Each tail is another occurrence,
a participant, a value, or a qualification. Each cue is a short exact quote
from the passage. Use only the available roles. Where none fits, use other
and an explanatory short tail. Retain facts expressed by fragments and noun
phrases. Omit an edge if the passage supplies no support. Preserve the
difference between the author's commitment, a speaker's words, a requested
action, alternative readings, and an event inside someone else's claim.
Keep a question's unknown answer open. Include all grounded arguments.
A relative time link points from the earlier occurrence to the later one for
before, and a cause link from the cause to its effect. Use focus and
quantifier for operators and attach each to the expression it governs.

For 'Uma weighed linen' write edges equivalent to
weigh#1 / agent / Uma; weigh#1 / patient / linen.
For 'Inez hopes to skate' write
hope#1 / experiencer / Inez; hope#1 / content / skate#1;
skate#1 / agent / Inez; skate#1 / status / hoped for.
In the JSON include the cue for each edge. Return only the graph."""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    args = ap.parse_args()
    records = [
        r
        for r in map(json.loads, args.inputs.read_text().splitlines())
        if r["group"] in {"benchmark", "gum"}
    ]
    with (
        server(args.binary, args.model, args.output.with_suffix(".server.log")) as (
            client,
            base,
        ),
        args.output.open("w") as out,
    ):
        for record in records:
            row = call(
                client,
                base,
                record,
                "source",
                system=SYSTEM,
                schema=SCHEMA,
                edge_keys=KEYS,
            )
            row["arm"] = "typed_source"
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
