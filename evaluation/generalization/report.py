"""Produce paired question decisions and resource measurements from completed local runs."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import median

from score import HERE, grade


def timings(values):
    values = sorted(values)
    return {
        "p50_seconds": round(median(values), 2),
        "p95_seconds": round(values[(95 * len(values) + 99) // 100 - 1], 2),
    }


def summarize(records):
    counts = Counter(v for row in records for v in row["decisions"])
    answered = counts["correct"] + counts["wrong"]
    return {
        **counts,
        "precision": round(counts["correct"] / answered, 4) if answered else None,
        "unsupported_assertions": sum(row["unsupported_assertion"] for row in records),
    }


def run(build):
    bank = HERE / "questions.tsv"
    gold = {row["source"]: row for row in csv.DictReader(bank.open(), delimiter="\t")}
    data = {
        "questions_sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
        "summary": {},
        "decisions": {},
        "cost": {},
    }
    baseline = {}
    for arm, filename, view in [
        ("baseline_full", "baseline", "full"),
        ("baseline_compact", "baseline", "compact"),
        ("predicates", "stage1", "full"),
        ("scope", "stage2", "full"),
        ("native", "native", "full"),
    ]:
        rows = [
            json.loads(l)
            for l in (build / (filename + ".jsonl")).read_text().splitlines()
        ]
        assert len(rows) == len(gold) * 2
        if arm == "native":
            baseline = {(r["source"], r["mode"]): r["full"] for r in rows}
        data["decisions"][arm] = []
        data["cost"][arm] = timings([r["seconds"] for r in rows])
        for r in rows:
            decisions, unsupported = grade(gold[r["source"]], r[view], r["full"])
            data["decisions"][arm].append(
                {
                    "source": r["source"],
                    "mode": r["mode"],
                    "decisions": decisions,
                    "unsupported_assertion": unsupported,
                }
            )
    data["facts"] = {}
    for arm in ("direct", "graphiti"):
        data["decisions"][arm] = []
        times = []
        call_counts = []
        for i, source in enumerate(gold):
            entry = json.loads((build / "paired" / f"{i}.json").read_text())
            assert entry["source"] == source
            result = entry[arm]
            times.append(result["seconds"])
            call_counts.append(result.get("generator_calls", 0))
            if arm == "graphiti":
                data["facts"][source] = result.get("facts", [])
            for mode in ("auto", "supplied"):
                graph = baseline[source, mode]
                accepted = 0
                if "runs" in result:
                    run = next(r for r in result["runs"] if r["mode"] == mode)
                    graph, accepted = run["full"], run["accepted"]
                decisions, unsupported = grade(gold[source], graph, graph)
                data["decisions"][arm].append(
                    {
                        "source": source,
                        "mode": mode,
                        "decisions": decisions,
                        "accepted": accepted,
                        "error": result.get("error"),
                        "unsupported_assertion": unsupported,
                    }
                )
        data["cost"][arm] = timings(times) | {"calls": sum(call_counts)}
    for arm, rows in data["decisions"].items():
        data["summary"][arm] = {
            mode: summarize([r for r in rows if r["mode"] == mode])
            for mode in ("supplied", "auto")
        }
    data["paired_changes"] = {}
    for arm, comparison in (
        ("native", "baseline_full"),
        ("graphiti", "native"),
        ("direct", "native"),
        ("graphiti", "direct"),
    ):
        for mode in ("supplied", "auto"):
            left = {
                r["source"]: r
                for r in data["decisions"][comparison]
                if r["mode"] == mode
            }
            right = [r for r in data["decisions"][arm] if r["mode"] == mode]
            deltas = []
            by_genre = Counter()
            gains = losses = 0
            for row in right:
                pairs = zip(
                    left[row["source"]]["decisions"], row["decisions"], strict=True
                )
                differences = [
                    int(b == "correct") - int(a == "correct") for a, b in pairs
                ]
                deltas.append(sum(differences))
                by_genre[gold[row["source"]]["genre"]] += sum(differences)
                gains += differences.count(1)
                losses += differences.count(-1)
            rng = random.Random(20261128)
            bootstrap = sorted(
                sum(rng.choices(deltas, k=len(deltas))) for _ in range(5000)
            )
            data["paired_changes"][f"{arm}_vs_{comparison}_{mode}"] = {
                "gains": gains,
                "losses": losses,
                "net_by_genre": dict(by_genre),
                "document_bootstrap_95pct_net": [bootstrap[125], bootstrap[4874]],
            }
    data["cost"]["resources"] = json.loads(
        (build / "paired/resources.json").read_text()
    )
    data["cost"]["resources"]["native_peak_rss_bytes"] = max(
        json.loads(line)["peak_rss_bytes"]
        for line in (build / "native.jsonl").read_text().splitlines()
    )
    data["cost"]["resources"]["comparison_host_peak_rss_bytes"] = max(
        json.loads(path.read_text())["peak_process_rss_bytes"]
        for path in (build / "paired").glob("[0-9]*.json")
    )
    raw_review = list(csv.DictReader((HERE / "raw-review.tsv").open(), delimiter="\t"))
    if [r["source"] for r in raw_review] != list(gold):
        raise ValueError("Raw review does not match the question bank")
    data["raw_semantic_review"] = dict(
        Counter(
            r[k] for r in raw_review for k in ("predicate", "role1", "role2", "status")
        )
    )
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("build", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(run(args.build), ensure_ascii=False, indent=2) + "\n"
    )
