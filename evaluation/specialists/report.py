"""Assemble verified per-passage evidence, coverage tables, and paired reader outcomes."""

import csv
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ARMS = ["drs", "ibm", "amr"]
READERS = ["openai/gpt-4.1", "anthropic/claude-sonnet-4.5"]


def rows(name):
    path = HERE / (name + ".jsonl")
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        assert row["id"] not in result
        result[row["id"]] = row
    return result


def build():
    corpus = HERE / "corpus.json"
    assert (
        sha256(corpus.read_bytes()).hexdigest()
        == "87a650eb0b5677e65fe6986bd0a6ef4c77c5ca7043a00199584616a3f579bbde"
    )
    docs = json.loads(corpus.read_text())
    parses = {name: rows(name) for name in ARMS}
    reviews = {name: rows(name + "-review") for name in ARMS + ["source"]}
    cache = Path("build/specialists/responses")
    if not cache.exists():
        cache = HERE / "responses"
    packed = HERE / "responses.json.gz"
    records = (
        json.loads(gzip.decompress(packed.read_bytes())) if packed.exists() else {}
    )
    for file in cache.glob("*.json"):
        records[file.stem] = json.loads(file.read_text())
    # Include only responses referenced by the scored configuration.
    referenced = set()
    for by_doc in reviews.values():
        for review in by_doc.values():
            if "graph_grade" in review:
                referenced.add(review["graph_grade"])
            for reader in review["readers"].values():
                referenced.add(reader["reading"])
                if "grade" in reader:
                    referenced.add(reader["grade"])
    records = {k: records[k] for k in sorted(referenced)}
    packed.write_bytes(
        gzip.compress(json.dumps(records, ensure_ascii=False).encode(), mtime=0)
    )
    audit = {
        (r["arm"], r["id"]): r
        for r in csv.DictReader((HERE / "unseen-review.tsv").open(), delimiter="\t")
    }

    def audited(value):
        return {
            "units": list(value.rstrip("!")),
            "unsupported": ["material addition"] if "!" in value else [],
        }

    # A reviewed rating belongs to a particular native graph and two particular readings.
    hashes_path = HERE / "unseen-hashes.json"
    hashes = {}
    for (arm, case), grade in audit.items():
        review = reviews[arm][case]
        evidence = [
            review,
            [
                records[r["reading"]].get("answer", r.get("error"))
                for r in review["readers"].values()
            ],
            parses[arm][case].get("graph", "") if arm != "source" else "",
            grade,
        ]
        hashes[arm + "/" + case] = sha256(
            json.dumps(evidence, sort_keys=True).encode()
        ).hexdigest()
    if hashes_path.exists():
        assert hashes == json.loads(hashes_path.read_text()), (
            "Re-review changed unseen evidence"
        )
    else:
        hashes_path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    summary = {}
    for name in ARMS:
        assert set(parses[name]) == {
            d["id"] for d in docs if name == "drs" or d["lang"] == "en"
        }
    for group, pick in [
        ("unseen", lambda d: d["group"] == "unseen"),
        ("archived English", lambda d: d["group"] != "unseen" and d["lang"] == "en"),
        ("archived German/Italian", lambda d: d["lang"] != "en"),
    ]:
        for name in ARMS + ["source"]:
            totals = Counter()
            seconds = []
            for d in filter(pick, docs):
                i = d["id"]
                if name != "source" and i not in parses[name]:
                    continue
                total = {str(j + 1) for j in range(len(d["units"]))}
                totals.update(cases=1, units=len(total))
                if name != "source":
                    p = parses[name][i]
                    seconds.append(p["seconds"])
                    totals["parser_" + p["status"]] += 1
                    if p["status"] != "ok":
                        continue
                totals["usable"] += 1
                if i not in reviews[name]:
                    totals["assessment_missing"] += 1
                    continue
                review = reviews[name][i]
                manual = audit.get((name, i)) if group == "unseen" else None
                if group == "unseen":
                    assert manual is not None, (name, i)
                graph_units = total
                graph_clean = True
                if name != "source":
                    g = (
                        audited(manual["graph"])
                        if manual
                        else records[review["graph_grade"]].get(
                            "answer", {"units": {}, "unsupported": []}
                        )
                    )
                    graph_units = set(g["units"])
                    assert graph_units <= total
                    graph_clean = not g["unsupported"]
                    totals["graph_additions"] += int(not graph_clean)
                    totals["encoded"] += len(graph_units)
                both = True
                for label, reader in zip(("GPT", "Claude"), READERS):
                    item = review["readers"][reader]
                    if "error" in item or "answer" not in records[item["grade"]]:
                        totals[label + "_service_failure"] += 1
                        both = False
                        continue
                    grade = (
                        audited(manual[label.lower()])
                        if manual
                        else records[item["grade"]]["answer"]
                    )
                    units = set(grade["units"])
                    assert units <= total
                    covered = units & graph_units
                    complete = covered == total and not grade["unsupported"]
                    totals[label + "_read"] += len(units)
                    totals[label + "_grounded"] += len(covered)
                    totals[label + "_complete"] += int(complete)
                    totals[label + "_additions"] += int(bool(grade["unsupported"]))
                    both &= complete
                totals["both"] += int(both)
                totals["both_clean_graph"] += int(both and graph_clean)
            if seconds:
                totals["median_seconds"] = median(seconds)
            if totals:
                summary[group + " / " + name] = dict(totals)
    (HERE / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build()
