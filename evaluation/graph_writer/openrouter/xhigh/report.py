"""Display ungraded artifacts or build the scored release from trial checkpoints."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from math import ceil, fsum
from pathlib import Path
from statistics import median

from evaluation.graph_writer.openrouter.trial import (
    HERE,
    OUT,
    load,
    reader_digest,
    reading_jobs,
)

DEST = Path(__file__).parent


def collect():
    docs = json.loads((HERE / "results.json").read_text())["documents"]
    writes = {(r["id"], r["arm"]): r for r in load(OUT / "writes.jsonl")}
    reads = {r["digest"]: r for r in load(OUT / "reader.jsonl")}
    jobs = {
        (k, a): reads[reader_digest(p)]
        for k, a, p in reading_jobs(docs, writes)
        if reader_digest(p) in reads
    }
    return docs, writes, jobs, reads


def grade_digest(doc, value):
    payload = [doc["id"], doc["text"], doc.get("units", doc.get("target")), value]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def ratings():
    current = {key: grade_digest(doc, value) for key, doc, value in items()}
    data = {}
    for line in (DEST / "ratings.tsv").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, digest, value, *note = line.split("\t", maxsplit=3)
        if current.get(key) != digest:
            continue
        assert key not in data, key
        data[key] = {
            "units": [int(v) for v in value if v != "-"],
            "unsupported": " ".join(note),
        }
    return data


def items():
    docs, writes, jobs, _ = collect()
    for i, d in enumerate(docs):
        for a in ("source", "hinted"):
            tag = str(i) + a[0]
            w = writes.get((d["id"], a), {})
            if "links" in w:
                yield "g" + tag, d, w["links"]
            for rn, label in (("new", "r"), ("saved", "p")):
                if j := jobs.get((d["id"], rn + "/" + a)):
                    yield label + tag, d, j["reading"]
        if j := jobs.get((d["id"], "source_control")):
            yield "c" + str(i), d, j["reading"]


def build(scores):
    docs, writes, jobs, reads = collect()
    groups = defaultdict(Counter)
    documents = []
    for i, d in enumerate(docs):
        obj = {
            k: d[k]
            for k in ("id", "text", "lang", "units", "group", "target")
            if k in d
        }
        obj["outputs"] = {}
        for arm in ("source", "hinted", "source_control"):
            k = d["id"]
            if arm == "source_control":
                if "units" not in d:
                    continue
                rows = [("control", jobs[k, arm], scores["c" + str(i)], [])]
            else:
                suffix = str(i) + arm[0]
                w = writes[k, arm]
                gs = scores["g" + suffix]
                obj["outputs"][arm] = {"writer": w, "graph_grade": gs}
                rows = [
                    ("new", jobs[k, "new/" + arm], scores["r" + suffix], gs["units"]),
                    ("saved", jobs[k, "saved/" + arm], scores["p" + suffix], []),
                ]
            for run, reading, grade, graph_units in rows:
                obj["outputs"].setdefault(arm, {})[run] = {
                    "reader_digest": reading["digest"],
                    "grade": grade,
                }
                t = groups["/".join([d["group"], arm, run])]
                n = len(d.get("units", [1]))
                for l in (grade["units"], graph_units):
                    assert all(1 <= u <= n for u in l) and len(l) == len(set(l))
                t.update(
                    cases=1,
                    possible=n,
                    read=len(grade["units"]),
                    unsupported=int(bool(grade["unsupported"])),
                    complete_supported=int(
                        len(grade["units"]) == n and not grade["unsupported"]
                    ),
                )
                if run == "new":
                    t.update(
                        encoded=len(graph_units),
                        both=len(set(graph_units) & set(grade["units"])),
                        complete_traceable_supported=int(
                            len(set(graph_units) & set(grade["units"])) == n
                            and not grade["unsupported"]
                        ),
                    )
                if run == "saved":
                    old = d["outputs"][arm]
                    t["previous_qwen_read"] += (
                        len(old["reader_units"])
                        if "units" in d
                        else int(old["reading_target"] == "S")
                    )
                    t["previous_qwen_unsupported"] += bool(old["unsupported"])
        documents.append(obj)
    runtime = {}
    for arm in ("source", "hinted", "reader"):
        records = (
            list(reads.values())
            if arm == "reader"
            else [r for (k, a), r in writes.items() if a == arm]
        )
        seconds = sorted(r["seconds"] for r in records)
        runtime[arm] = {
            "requests": len(records),
            "stops": dict(Counter(r["finish"] for r in records)),
            "valid": sum("invalid" not in r for r in records),
            "median_seconds": median(seconds),
            "p95_seconds": seconds[ceil(0.95 * len(seconds)) - 1],
            "cost_usd": fsum(r["usage"]["cost"] for r in records),
        }
    result = {
        "settings": {
            "writer": "prism-ml/ternary-bonsai-2-27b",
            "effort": "xhigh",
            "completion_limit": 24576,
            "reader": "openai/gpt-4.1",
            "reader_limit": 220,
        },
        "runtime": runtime,
        "groups": groups,
        "documents": documents,
        "readers": reads,
    }
    (DEST / "results.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"runtime": runtime, "groups": groups}, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["review", "build"])
    cli.add_argument("prefix", nargs="?", default="")
    cli.add_argument("lo", nargs="?", type=int, default=0)
    cli.add_argument("hi", nargs="?", type=int, default=51)
    args = cli.parse_args()
    scores = ratings()
    if args.stage == "build":
        build(scores)
    else:
        for k, d, val in items():
            i = int(k[1:].rstrip("sh"))
            if (
                k in scores
                or not k.startswith(args.prefix)
                or not args.lo <= i < args.hi
            ):
                continue
            print(
                k,
                grade_digest(d, val),
                " ".join("/".join(e[:3]) for e in val)
                if isinstance(val, list)
                else val.replace("\n", " "),
            )
