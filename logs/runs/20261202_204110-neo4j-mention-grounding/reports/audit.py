"""Recount saved evaluations and the surface-form condition in pinned LitBank gold.

Run with the project Python. This script reads files and never starts a model,
opens a database connection or changes evaluation inputs.
"""

import argparse
import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from text_to_graph.graph import Attribute, Edge, Node, Segment, SemanticGraph
from text_to_graph.identity import PRONOUNS, aligned_mentions
from text_to_graph.references import THIRD_PERSON


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_segment(data):
    graph = data["graph"]
    parsed = SemanticGraph(
        graph["root"],
        [Node(**node) for node in graph["nodes"]],
        [Edge(**edge) for edge in graph["edges"]],
        [Attribute(**attribute) for attribute in graph["attributes"]],
    ) if graph else None
    return Segment(data["id"], data["start"], data["end"], data["status"], parsed)


def aligned_at(segment, text, span):
    return [
        mention for mention in aligned_mentions(segment, text, include_nominal_arguments=True)
        if [mention.start, mention.end] == span
    ]


FAMILIES = {name: PRONOUNS[name] for name in sorted(THIRD_PERSON)}
FAMILY_OF = {form.lower(): name for name, forms in FAMILIES.items() for form in forms}
PATTERNS = {
    name: re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, forms)) + r")(?!\w)", re.I)
    for name, forms in FAMILIES.items()
}


def literary_targets(fixture, parses, arms):
    rows = []
    for i, case in enumerate(fixture):
        earlier, current = case["texts"]
        antecedent_span, target_span = case["antecedent_span"], case["target_span"]
        family = FAMILY_OF[case["target"].lower()]
        assert earlier[slice(*antecedent_span)] == case["antecedent"]
        assert current[slice(*target_span)] == case["target"]
        antecedents = aligned_at(as_segment(parses[earlier]), earlier, antecedent_span)
        target = aligned_at(as_segment(parses[current]), current, target_span)
        hits = [[m.start(), m.end()] for m in PATTERNS[family].finditer(current)]
        assert target_span in hits
        graph = parses[current]["graph"]
        family_nodes = [n["id"] for n in graph["nodes"] if n["concept"] == family]
        traces = {arm: rows_arm["prose"][i]["trace"][0] for arm, rows_arm in arms.items()}
        saved = traces["revisable"]
        assert bool(target) == (saved["state"] != "missing")
        if saved["correct"]:
            signature = "linked"
        elif not family_nodes:
            signature = "no pronoun concept"
        elif len(hits) > 1 and not target:
            signature = "multiple surface matches"
        else:
            signature = "other"
        rows.append({
            "work": case["work"], "antecedent": case["antecedent"],
            "antecedent_offset": antecedent_span, "antecedent_aligned": bool(antecedents),
            "target": case["target"], "target_offset": target_span, "family": family,
            "target_aligned": bool(target), "family_spans": hits, "family_nodes": family_nodes,
            "outcomes": {a: {"state": t["state"], "correct": t["correct"]} for a, t in traces.items()},
            "diagnosis": signature,
        })
    return rows


def classify_annotations(path):
    text = path.with_suffix(".txt").read_text()
    starts, multiplicities = [], []
    offset = 0
    for line in text.splitlines(keepends=True):
        starts.append(offset)
        offset += len(line)
        multiplicities.append({key: len(p.findall(line)) for key, p in PATTERNS.items()})
    seen = set()
    for annotation in path.read_text().splitlines():
        if not annotation.startswith("T"):
            continue
        fields = annotation.split("\t", 2)
        if len(fields) != 3:
            continue
        _, spec, surface = fields
        label, positions = spec.split(" ", 1)
        family = FAMILY_OF.get(surface.lower())
        if not label.startswith("PRON_") or family is None:
            continue
        start, end = map(int, positions.split())
        assert text[start:end] == surface
        seen.add((start, end, family))
    counts = {key: Counter() for key in FAMILIES}
    for start, end, family in seen:
        line = bisect_right(starts, start) - 1
        assert line >= 0 and (line + 1 == len(starts) or end <= starts[line + 1])
        count = multiplicities[line][family]
        assert count >= 1
        counts[family]["multiple" if count > 1 else "unique"] += 1
    return counts


def corpus_screen(directory, selected_works):
    files = sorted(directory.glob("*.ann"))
    assert files
    per_book = {}
    totals = {key: Counter() for key in FAMILIES}
    remainder = Counter()
    for path in files:
        counts = classify_annotations(path)
        per_book[path.stem] = counts
        for family, result in counts.items():
            totals[family].update(result)
            if path.stem not in selected_works:
                remainder.update(result)
    overall = sum(totals.values(), Counter())
    return {
        "books": len(files), "counts": overall, "by_family": totals,
        "outside_12_books": remainder, "by_book": per_book,
        "books_with_multiplicity": sum(any(v["multiple"] for v in counts.values()) for counts in per_book.values()),
        "definition": "Distinct BRAT PRON_* spans exactly matching a stock third-person form. Count every surface in the same family in the BRAT sentence, irrespective of the other surfaces' labels.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("evidence.json"))
    args = parser.parse_args()
    repo = args.repo
    ev, build = repo / "evaluation/persistence", repo / "build/revisable"
    results = load(ev / "revision-results.json")
    arms = results["arms"]
    fixture = load(ev / "revision-prose.json")["passages"]
    parse_sets = {}
    for stage, filename in [
        ("base", "parses.json"), ("audit", "audit-parses.json"),
        ("transfer", "transfer-parses.json"), ("confirmation", "confirmation-parses.json"),
    ]:
        segments = load(build / filename)["segments"]
        encoded = json.dumps(segments, sort_keys=True, ensure_ascii=False).encode()
        fingerprint = hashlib.sha256(encoded).hexdigest()
        for arm in arms.values():
            scores = arm if stage == "base" else arm[stage]
            assert scores["parse_digest"] == fingerprint
            for source, checksum in scores["fixture_hashes"].items():
                assert digest(ev / source) == checksum
            if stage != "base":
                assert digest(ev / f"revision-{stage}.json") == scores["transfer_fixture_sha256"]
        parse_sets[stage] = segments
    rows = literary_targets(fixture, parse_sets["base"], arms)
    groups = ["cup", "scenes", "transfer", "confirmation", "audit", "prose"]
    counts = {}
    for name, arm in arms.items():
        counts[name] = {}
        for group in groups:
            if group in ("scenes", "cup", "prose"):
                streams, recorded = arm[group], arm["metrics"][group]
            else:
                streams, recorded = arm[group]["scenes"], arm[group]["metrics"]
            passed = sum(all(x["correct"] for x in row["trace"]) for row in streams)
            assert passed == recorded["complete_streams"] and len(streams) == recorded["streams"]
            counts[name][group] = [passed, len(streams)]
    audit_gold = load(ev / "revision-audit.json")
    audit = [
        {"texts": c["texts"], "branch": c["branch"], "scene": c["scene"], "trace": row["trace"]}
        for c, row in zip(audit_gold, arms["revisable"]["audit"]["scenes"], strict=True)
    ]
    inputs = [
        ev / "revision-results.json", ev / "revision-audit.json", ev / "revision-prose.json",
        ev / "short-pronoun-results.json", ev / "homebrew-comparison.json",
        build / "parses.json", build / "audit-parses.json",
        repo / "src/text_to_graph/identity.py", repo / "src/text_to_graph/store.py",
        repo / "src/text_to_graph/references.py",
    ]
    data = {
        "input_sha256": {str(p.relative_to(repo)): digest(p) for p in inputs},
        "litbank_revision": "3e50db0ffc033d7ccbb94f4d88f6b99210328ed8",
        "streams": counts, "literary_cases": rows,
        "literary_breakdown": dict(Counter(r["diagnosis"] for r in rows)),
        "antecedents_at_gold_offset": sum(r["antecedent_aligned"] for r in rows),
        "literary_target_mentions": sum(r["target_aligned"] for r in rows),
        "litbank_screen": corpus_screen(build / "litbank/coref/brat", {c["work"] for c in fixture}),
        "v3_audit": audit, "release_checks": results["release_checks"],
        "timings": {name: {"frozen": arm["frozen_timing"], "raw": arm["live_timing"]}
                    for name, arm in arms.items()},
        "scale": results["scale"]["probes"],
    }
    args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({k: data[k] for k in ["streams","literary_breakdown","antecedents_at_gold_offset","literary_target_mentions"]}))
    print(json.dumps({k: v for k,v in data["litbank_screen"].items() if k != "by_book"}))


if __name__ == "__main__":
    main()

