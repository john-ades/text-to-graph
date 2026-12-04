"""Assemble comparable stage-level accuracy and evidence from three recorded arms."""

import argparse
import json
import platform
import re
import subprocess
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from revisions import load

from text_to_graph.store import configured_store


def summarize(rows, cases, store):
    counts = Counter()
    for row, case in zip(rows, cases, strict=True):
        trace = row["trace"]
        if "candidates" in case:
            for t in trace:
                if t["expected"] in case["candidates"] and t["state"] == "resolved":
                    t["correct"] = set(t["selected"]) & set(case["candidates"]) == {
                        t["expected"]
                    }
        counts["streams"] += 1
        if "candidates" in case:
            with store.session() as s:
                intro = s.execute_read(store.read, row["delta_ids"][0])
                probe = s.execute_read(store.read, row["delta_ids"][1])
            target = next(
                (m for m in probe["mentions"] if m["surface"] == case["target"]), {}
            )
            first = (target.get("decisions") or [{}])[0]
            expected = [
                {
                    m["decisions"][0].get("entity")
                    for m in intro["mentions"]
                    if m["surface"] == n
                }
                - {None}
                for n in case["candidates"]
            ]
            options = set(first.get("candidates", []))
            counts["both_candidates_retained"] += any(
                a != b for a in expected[0] & options for b in expected[1] & options
            )
            counts["prefixes"] += 1
            decisions = {v["revision"]: v for v in target.get("decisions", [])}
            for t in trace:
                if t["expected"] == "disputed" and t["state"] == "disputed":
                    record = decisions[t["revision"]]
                    claims = set(record.get("claims", []))
                    t["correct"] = record.get("entity") is None and any(
                        a != b
                        for a in claims & expected[0]
                        for b in claims & expected[1]
                    )
        counts["complete_streams"] += all(t["correct"] for t in trace)
        for i, t in enumerate(trace):
            if t["expected"] in ("pending", "disputed"):
                counts["open_stages"] += 1
                counts["premature_links"] += t["state"] == "resolved"
                counts["correct_open_stages"] += t["correct"]
                if t["expected"] == "disputed":
                    counts["disputes"] += 1
                    counts["correct_disputes"] += t["correct"]
            else:
                counts["resolvable_stages"] += 1
                counts["correct_resolved"] += t["correct"]
                counts["wrong_entity"] += t["state"] == "resolved" and not t["correct"]
                if i == 0 or trace[i - 1]["expected"] != t["expected"]:
                    counts["decisive_cues"] += 1
                    # Observe only until the next change in what the source establishes.
                    for j in range(i, len(trace)):
                        if trace[j]["expected"] != t["expected"]:
                            break
                        if trace[j]["correct"]:
                            counts[f"resolution_lag_{j - i}_segments"] += 1
                            break
        if case.get("branch") == "correction":
            counts["corrections"] += 1
            counts["correct_corrections"] += (
                all(t["correct"] for t in trace[-2:])
                and trace[-1]["revision"] != trace[-2]["revision"]
            )
    return dict(counts)


def assemble(directory):
    store = configured_store()
    groups = {
        "scenes": load("revision-scenes.json"),
        "cup": load("revision-cup.json"),
        "prose": load("revision-prose.json")["passages"],
    }
    arms = {}
    for mode in ("stock", "four", "revisable"):
        arm = json.loads((directory / (mode + ".json")).read_text())
        arm["metrics"] = {
            k: summarize(arm[k], cases, store) for k, cases in groups.items()
        }
        for name in ("transfer", "confirmation", "audit"):
            extra = json.loads((directory / f"{mode}-{name}.json").read_text())
            extra["metrics"] = summarize(
                extra["scenes"], load(f"revision-{name}.json"), store
            )
            arm[name] = extra
        arms[mode] = arm
    for group in ("transfer", "confirmation", "audit"):
        assert len({a[group]["parse_digest"] for a in arms.values()}) == 1
        assert len({a[group]["transfer_fixture_sha256"] for a in arms.values()}) == 1
    assert len({a["parse_digest"] for a in arms.values()}) == 1
    assert all(
        a["fixture_hashes"] == arms["stock"]["fixture_hashes"] for a in arms.values()
    )
    public = json.loads((directory / "public.json").read_text())
    local = public["local_fixture"]
    scale = json.loads((directory / "scale.json").read_text())
    restart = json.loads(
        (directory / "restart.log").read_text().strip().splitlines()[-1]
    )
    tests = re.search(
        r"Ran (\d+) tests in ([.\d]+)s\s+OK\b", (directory / "suite.log").read_text()
    )
    if not tests:
        raise ValueError("Successful integration tests are required")
    v3 = arms["revisable"]
    safety_sets = [
        v3["metrics"]["scenes"],
        v3["metrics"]["cup"],
        *[v3[g]["metrics"] for g in ("transfer", "confirmation", "audit")],
    ]
    checks = {
        "no_lost_correct_or_new_wrong_on_frozen_short_comparison": not (
            v3["changes"]["lost_correct_links"] or v3["changes"]["new_wrong_links"]
        ),
        "both_cup_candidates_retained": v3["metrics"]["cup"]["both_candidates_retained"]
        == 14,
        "all_original_cup_branches": v3["metrics"]["cup"]["complete_streams"] == 14,
        "all_authored_branches": v3["metrics"]["scenes"]["complete_streams"] == 48,
        "ambiguous_prefixes_and_disputes_have_no_active_identity": all(
            g["premature_links"] == 0 for g in safety_sets
        ),
        "grounded_disputes_return_both_claims": all(
            g.get("correct_disputes", 0) == g.get("disputes", 0) for g in safety_sets
        ),
        "same_source_long_range": [p["gap"] for p in scale["probes"]]
        == [1, 8, 100, 10000],
        "nora_both_layouts_and_six_local_links": set(public["nora_layouts"])
        == {"single", "split"}
        and local["correct"] == 6
        and local["spurious"] == 0,
        "restart_and_correction": restart["equal_after_restart"]
        and restart["states"] == ["pending", "resolved", "disputed", "resolved"],
    }
    with store.session() as session:
        neo = session.run(
            "CALL dbms.components() YIELD name,versions RETURN name,versions"
        ).data()
    hardware = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], text=True
    ).splitlines()
    return {
        "arms": arms,
        "public_controls": public,
        "scale": scale,
        "restart": restart,
        "integration": {"tests": int(tests[1]), "seconds": float(tests[2])},
        "runtime": {
            "cpu": hardware[0],
            "ram_bytes": int(hardware[1]),
            "device": "cpu",
            "python": platform.python_version(),
            "neo4j": neo,
            "packages": {
                k: version(k) for k in ("torch", "transformers", "fastcoref", "neo4j")
            },
        },
        "release_checks": checks,
        "default_eligible": all(checks.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(assemble(args.directory), indent=2, ensure_ascii=False) + "\n"
    )
