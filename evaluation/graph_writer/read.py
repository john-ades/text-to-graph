"""Independent, evidence-blind paraphrases and a source-access reader control."""

import argparse
import asyncio
import json
import random
from pathlib import Path

from text_to_graph.graphiti_runtime import local_client

PRESENT = """Write a short, natural English paraphrase of all the meaning that
the input supports. Preserve speakers, participants, qualifications, the
direction of relations, and meaningful uncertainty. Each graph row is an
oriented source, relation, target triple. A common endpoint links claims.
Avoid explaining the graph or filling missing relationships by guessing.
When a missing detail matters, express the uncertainty briefly. For plain
text input, paraphrase the text by the same standard. Return only prose."""


async def main(client, model, graphs, inputs, output, *, use_controls):
    source = {
        r["id"]: r["inputs"]["source"] for r in inputs if r["group"] == "benchmark"
    }
    jobs = [
        (
            r["id"],
            r["arm"],
            json.dumps(sorted([e[:3] for e in r["links"]]), ensure_ascii=False),
        )
        for r in graphs
        if r["group"] == "benchmark"
    ]
    if use_controls:
        jobs.extend((key, "source_control", text) for key, text in source.items())
    random.Random(931).shuffle(jobs)
    with output.open("w") as out:
        for key, arm, payload in jobs:
            response = await client.chat.completions.create(
                model=model,
                temperature=0,
                seed=42,
                max_tokens=220,
                messages=[
                    {"role": "system", "content": PRESENT},
                    {"role": "user", "content": payload},
                ],
            )
            choice = response.choices[0]
            json.dump(
                {
                    "id": key,
                    "arm": arm,
                    "reading": choice.message.content,
                    "finish": choice.finish_reason,
                },
                out,
                ensure_ascii=False,
            )
            out.write("\n")
            out.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("graphs", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--skip-controls", action="store_true")
    args = ap.parse_args()
    with local_client() as local:
        asyncio.run(
            main(
                local.client,
                local.model,
                list(map(json.loads, args.graphs.read_text().splitlines())),
                list(map(json.loads, args.inputs.read_text().splitlines())),
                args.output,
                use_controls=not args.skip_controls,
            )
        )
