"""Replay one local generator and Graphiti on identical passages and both native routings."""

import argparse
import asyncio
import csv
import json
import resource
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock

from text_to_graph.enrichment import merge, propose
from text_to_graph.graph import Builder, DocumentGraph
from text_to_graph.graphiti_local import read_episodes
from text_to_graph.graphiti_runtime import local_client


def restore(text, graph):
    b = Builder(text)
    b.graph = DocumentGraph(**deepcopy(graph))
    b.nodes = {n["id"]: n for n in b.graph.nodes}
    b.spans = {s["id"]: s for s in b.graph.evidence}
    b.edges = {
        (e["source"], e["predicate"], e["target"], e.get("source_event"))
        for e in b.graph.edges
    }
    return b


async def run(native, directory, client):
    calls = AsyncMock(wraps=client._generate_response)
    client._generate_response = calls
    smoke = directory / "development.json"
    if not smoke.exists():
        controls = [
            ["Nora repaired the violin."],
            ["Mira owns a violin.", "Mira polished her violin."],
            ["Ada says, “The bridge closed.”", "Ben denies that the bridge closed."],
        ]
        output = []
        for items in controls:
            facts = await read_episodes(list(enumerate(items)), client)
            output.append({"passages": items, "facts": facts})
        smoke.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    by_source = {}
    for line in native.read_text().splitlines():
        row = json.loads(line)
        by_source.setdefault(row["source"], []).append(row)
    with Path(__file__).with_name("questions.tsv").open() as bank:
        for row in csv.DictReader(bank, delimiter="\t"):
            text = row["text"].replace("\\n", "\n")
            path = directory / (str(list(by_source).index(row["source"])) + ".json")
            if path.exists():
                continue
            data = {}
            for arm in ("direct", "graphiti"):
                calls.reset_mock()
                start = time.monotonic()
                try:
                    facts, outputs = await propose(text, client, direct=arm == "direct")
                    runs = []
                    for base in by_source[row["source"]]:
                        b = restore(text, base["full"])
                        accepted = sum(merge(b, o, p, r, arm) for o, p, r in outputs)
                        runs.append(
                            {
                                "mode": base["mode"],
                                "full": b.graph.to_dict(),
                                "accepted": accepted,
                            }
                        )
                    data[arm] = {
                        "facts": facts,
                        "readings": [r.model_dump() for _, _, r in outputs],
                        "runs": runs,
                        "seconds": time.monotonic() - start,
                    }
                except Exception as exc:  # noqa: BLE001 - retain failures as evaluation outcomes
                    data[arm] = {"error": str(exc), "seconds": time.monotonic() - start}
                data[arm]["generator_calls"] = calls.await_count
            data["source"] = row["source"]
            data["peak_process_rss_bytes"] = resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False))
            tmp.replace(path)
            print(
                row["source"],
                {a: round(data[a]["seconds"], 1) for a in ("direct", "graphiti")},
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("native", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    with local_client() as client:
        startup = time.monotonic() - started

        async def measure():
            async with client.client:
                await run(args.native, args.destination, client)

        asyncio.run(measure())
    (args.destination / "resources.json").write_text(
        json.dumps(
            {
                "startup_seconds": startup,
                "generator_peak_rss_bytes": resource.getrusage(
                    resource.RUSAGE_CHILDREN
                ).ru_maxrss,
            }
        )
    )
