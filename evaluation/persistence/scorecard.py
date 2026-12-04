"""Run the Homebrew evaluation end to end and save the measurements and source evidence."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def service_snapshot():
    from text_to_graph.store import configured_store

    store = configured_store()

    def read(tx):
        ids = [
            row["id"]
            for row in tx.run(
                "MATCH (:TTGCollection {id:'service-check'})-[:TTG_SOURCE]->()-[:TTG_PASSAGE]->()"
                "-[:TTG_DELTA]->(d) RETURN d.id AS id ORDER BY id"
            )
        ]
        records = [store.read(tx, did) for did in ids]
        fingerprint = hashlib.sha256(
            json.dumps(records, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        return {"ids": ids, "sha256": fingerprint}

    with store.session() as session:
        return session.execute_read(read)


def assemble(directory, output, reranker):
    from paired import summarize

    from text_to_graph.encoders import CHECKPOINTS
    from text_to_graph.setup import MODEL, REVISION
    from text_to_graph.store import configured_store

    def load(name):
        return json.loads((directory / name).read_text())

    before = load("before.json")
    after = load("after.json")
    tests = re.search(
        r"^Ran (\d+) tests? in ([\d.]+)s\s*\n(OK(?: \([^\n]*\))?)$",
        (directory / "tests.log").read_text(),
        re.MULTILINE,
    )
    if not tests:
        raise ValueError("A successful integration test run is missing")
    resolver = load("resolvers-scored.json")
    scores = resolver["scores"]
    gain = scores["rerank"]["coverage"] - scores["dense"]["coverage"]
    verified_pairs = resolver["distinct_trusted_id_pairs"]
    trusted_intact = all(
        v == len(resolver["per_stream"]) for v in verified_pairs.values()
    )
    precision = scores["rerank"]["precision"]
    adoption = {
        "minimum_accepted_precision": 0.99,
        "minimum_coverage_gain": 0.05,
        "observed_coverage_gain": gain,
        "trusted_id_pairs_all_distinct": trusted_intact,
        "pass": precision is not None
        and precision >= 0.99
        and gain >= 0.05
        and trusted_intact,
    }
    historical = json.loads((HERE / "results.json").read_text())
    scale = json.loads((directory / "scale.log").read_text().strip().splitlines()[-1])
    timing = load("timing.json")
    timing["summary"] = summarize(timing["runs"])
    with configured_store().session() as s:
        server = s.run(
            "CALL dbms.components() YIELD name, versions, edition RETURN name, versions, edition"
        ).data()
    packages = ["torch", "transformers", "fastcoref", "neo4j"]
    version_query = """from importlib.metadata import version
import json
print(json.dumps({p: version(p) for p in ('gliner', 'torch', 'transformers')}))
"""
    worker_versions = subprocess.check_output(
        [str(reranker), "-c", version_query],
        text=True,
    )
    hardware = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], text=True
    ).splitlines()
    identity = {
        k: resolver[k]
        for k in (
            "dev_thresholds",
            "scores",
            "paired",
            "per_stream",
            "coverage_gain_interval",
            "distinct_trusted_id_pairs",
            "reranker_uncached_seconds",
            "paired_decisions",
            "rows",
        )
    }
    # The introductions are the same for every probe in a given stream and replay.
    for rows in identity["rows"].values():
        for row in rows:
            seeds = row.pop("introductions")
            identity.setdefault("introductions_by_collection", {}).setdefault(
                row["collection"], seeds
            )
    record = {
        "date": datetime.now().astimezone().date().isoformat(),
        "runtime": {
            "python": platform.python_version(),
            "host": hardware[0],
            "ram_bytes": int(hardware[1]),
            "device": os.environ.get("TEXT_TO_GRAPH_DEVICE", "cpu"),
            "service": server,
            "packages": {p: version(p) for p in packages},
            "reranker_packages": json.loads(worker_versions),
            "model_revisions": {
                MODEL: REVISION,
                **{repo: rev for repo, rev, _ in CHECKPOINTS.values()},
            },
        },
        "integration": {
            "tests": int(tests[1]),
            "seconds": float(tests[2]),
            "result": tests[3],
        },
        "service_check": {
            "before": before,
            "after": after,
            "identical": before == after,
        },
        "timing": timing,
        "frozen_resolution_timing": load("resolution.json"),
        "meaning": load("meaning.json"),
        "identity": identity,
        "reranker_gate": adoption,
        "retention": scale,
        "historical_isolated_server": {
            "fresh_32": historical["sustained_fresh"],
            "cached": historical["scale"],
        },
    }
    dump(output, record)
    if before != after:
        raise ValueError(
            "The service-check collection changed during evaluation. Both snapshots were saved."
        )


def run(output, reranker):
    env = {
        **os.environ,
        "TTG_TEST_NEO4J": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
        "TEXT_TO_GRAPH_DEVICE": "cpu",
    }
    # The outer process also uses the project connection and records the device setting.
    os.chdir(PROJECT)
    os.environ["TEXT_TO_GRAPH_DEVICE"] = env["TEXT_TO_GRAPH_DEVICE"]
    build = PROJECT / "build"
    build.mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix="graph-scorecard-", dir=build))
    print(f"Evaluation logs: {directory}", flush=True)
    dump(directory / "before.json", service_snapshot())
    steps = [
        ("tests", ["-m", "unittest", "discover", "-s", "tests", "-v"]),
        ("timing", [HERE / "paired.py", "--output", directory / "timing.json"]),
        ("scale", [HERE / "scale.py"]),
        (
            "resolution",
            [
                HERE / "paired.py",
                "--replay-from",
                directory / "timing.json",
                "--output",
                directory / "resolution.json",
            ],
        ),
        ("meaning", [HERE / "meaning.py", "--output", directory / "meaning.json"]),
        (
            "resolvers",
            [
                HERE / "compare.py",
                "--reranker-python",
                reranker,
                "--output",
                directory / "resolvers-scored.json",
            ],
        ),
    ]
    try:
        for name, args in steps:
            print(f"Running {name}", flush=True)
            with (directory / f"{name}.log").open("w") as log:
                subprocess.run(
                    [sys.executable, *args],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    check=True,
                )
    finally:
        dump(directory / "after.json", service_snapshot())
    output.parent.mkdir(exist_ok=True, parents=True)
    assemble(directory, output, reranker)
    print(f"Measurements: {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--reranker-python",
        type=Path,
        default=PROJECT / "build/identity-reranker/bin/python",
    )
    args = cli.parse_args()
    # Preserve the venv launcher path, which selects the reranker's own pinned packages.
    run(args.output.absolute(), args.reranker_python.absolute())
