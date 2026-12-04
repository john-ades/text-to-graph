"""Fail-closed promotion gates for the span-first resolver."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from scipy.stats import beta


def metrics(counts):
    def rate(a, b):
        return counts[a] / counts[b] if counts[b] else 0.0

    return {
        "counts": counts,
        "precision": rate("exact", "predicted"),
        "recall": rate("exact", "gold"),
        "accepted_precision": rate("correct", "accepted"),
    }


def paired(result, docs, manifest_hash):
    if result["manifest_sha256"] != manifest_hash or set(result["streams"]) != {
        d["doc"] for d in docs
    }:
        raise ValueError("Incomplete evaluation or different manifest")
    out = {}
    for genre in ["all", *sorted({d["genre"] for d in docs})]:
        totals = {"3": Counter(), "4": Counter()}
        lost = []
        for doc in docs:
            if genre != "all" and doc["genre"] != genre:
                continue
            arms = result["streams"][doc["doc"]]["arms"]
            correct = {}
            for v, counts in totals.items():
                counts.update(arms[v]["counts"])
                correct[v] = {
                    (x["sentence"], *x["span"])
                    for x in arms[v]["links"]
                    if x["correct"]
                }
            lost.extend(
                [doc["doc"], *span] for span in sorted(correct["3"] - correct["4"])
            )
        out[genre] = {v: metrics(c) for v, c in totals.items()}
        out[genre]["lost_correct_links"] = lost
    return out


def sample_acceptances(result, documents):
    """Choose a single accepted link per source using only its text position and document ID."""
    rows = {}
    for doc in documents:
        links = result["streams"][doc["doc"]]["arms"]["4"]["links"]
        if not links:
            continue

        def order(link, name=doc["doc"]):
            key = [name, link["sentence"], link["span"]]
            return sha256(json.dumps(key).encode()).hexdigest()

        chosen = min(links, key=order)
        if doc["source"] in rows:
            raise ValueError("Repeated source in precision cohort")
        rows[doc["source"]] = {
            "source": doc["source"],
            "genre": doc["genre"],
            "sentence": chosen["sentence"],
            "span": chosen["span"],
            "correct": chosen["correct"],
        }
    groups = {
        genre: sorted(
            (r for r in rows.values() if r["genre"] == genre),
            key=lambda r: sha256(r["source"].encode()).hexdigest(),
        )
        for genre in ("literary", "dialogue", "factual", "technical")
    }
    return [row for quartet in zip(*groups.values()) for row in quartet]


def source_precision(evidence, protocol):
    """One prespecified decision per independent source, equal counts per genre per look."""
    sources = set()
    counts = Counter()
    correct = 0
    looks = []
    for row in evidence:
        if (
            not row["source"]
            or row["source"] in sources
            or type(row["correct"]) is not bool
        ):
            raise ValueError("Expected one labeled decision per distinct source")
        sources.add(row["source"])
        counts[row["genre"]] += 1
        correct += row["correct"]
        n = len(sources)
        if n in protocol["precision_looks"]:
            if (
                set(counts) != {"literary", "dialogue", "technical", "factual"}
                or len(set(counts.values())) != 1
            ):
                raise ValueError("Precision look is not source-balanced")
            alpha = protocol["alpha_per_look"][protocol["precision_looks"].index(n)]
            lower = float(beta.ppf(alpha, correct, n - correct + 1)) if correct else 0.0
            looks.append(
                {
                    "n": n,
                    "correct": correct,
                    "alpha": alpha,
                    "lower_bound": lower,
                    "passed": correct / n >= protocol["minimum_pooled_precision"]
                    and lower >= protocol["minimum_lower_bound"],
                }
            )
    return looks


def score(manifest, regression, dev, locked=None, precision=None):
    policy = json.loads(manifest.read_text())
    manifest_hash = sha256(manifest.read_bytes()).hexdigest()
    result = {"manifest_sha256": manifest_hash, "gates": {}}
    gates = result["gates"]
    r = json.loads(regression.read_text())
    old = json.loads(Path(__file__).with_name("revision-results.json").read_text())[
        "arms"
    ]["revisable"]
    lit = r["prose"]
    gates["literary_offsets"] = len(lit) == 12 and all(row["found"] for row in lit)
    gates["retain_literary_links"] = len(lit) == len(old["prose"]) and all(
        not baseline["trace"][-1]["correct"] or now["correct"]
        for baseline, now in zip(old["prose"], lit)
    )
    controls = [row for row in r["controls"] if row["expected"] is None]
    gates["controls"] = len(controls) == 13 and all(
        row["found"] and not row["wrong"] for row in controls
    )
    prior = [d for item in old["short_decisions"] for d in item["decisions"]]
    gates["retain_short_links"] = len(prior) == len(r["controls"]) and all(
        before["outcome"] != "correct_link" or after["correct"]
        for before, after in zip(prior, r["controls"])
    )
    conflicts = [row for row in r["audit"] if row["expected"] == "disputed"]
    gates["conflicts"] = len(conflicts) == 4 and all(
        row["correct"] for row in conflicts
    )
    result["frozen"] = {
        "literary_targets": len(lit),
        "literary_correct": sum(t["correct"] for t in lit),
        "controls": len(controls),
        "correct_disputes": sum(t["correct"] for t in conflicts),
    }
    for group, path in (("dev", dev), ("locked", locked)):
        gates[group] = False
        if path:
            report = paired(
                json.loads(path.read_text()), policy["splits"][group], manifest_hash
            )
            result[group] = report
            a, b = report["all"]["3"], report["all"]["4"]
            if group == "dev":
                gates[group] = (
                    b["recall"] - a["recall"] >= policy["release"]["dev_recall_gain"]
                    and a["precision"] - b["precision"]
                    <= policy["release"]["dev_max_precision_drop"]
                    and not report["all"]["lost_correct_links"]
                )
            else:
                gates[group] = (
                    len(policy["splits"][group]) == 100
                    and b["accepted_precision"]
                    >= policy["release"]["minimum_pooled_precision"]
                    and not report["all"]["lost_correct_links"]
                    and all(
                        report[g]["4"]["recall"] >= report[g]["3"]["recall"]
                        for g in report
                    )
                )
    cohort = json.loads(precision.read_text()) if precision else {}
    if cohort and cohort["prior_manifest_sha256"] != manifest_hash:
        raise ValueError("Precision cohort used a different evaluation manifest")
    looks = source_precision(cohort.get("samples", []), policy["release"])
    result["source_precision_looks"] = looks
    gates["source_precision"] = cohort.get("pooled_precision", 0) >= policy["release"][
        "minimum_pooled_precision"
    ] and any(r["passed"] for r in looks)
    # Operational evidence is reviewed independently before editing a default.
    result["accuracy_eligible"] = all(gates.values())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "regression", "dev", "locked", "precision", "output"):
        p.add_argument(
            "--" + name,
            type=Path,
            required=name in {"manifest", "regression", "dev", "output"},
        )
    args = p.parse_args()
    args.output.write_text(
        json.dumps(
            score(
                args.manifest, args.regression, args.dev, args.locked, args.precision
            ),
            indent=2,
        )
        + "\n"
    )
