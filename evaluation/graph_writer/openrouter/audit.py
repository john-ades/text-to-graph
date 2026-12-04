"""Recompute the registered graph-only benchmarks from the released per-document audit."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def summarize(docs):
    by_group = defaultdict(dict)
    for group in sorted({d["group"] for d in docs}):
        subset = [d for d in docs if d["group"] == group]
        for arm in ("source", "hinted", "native", "source_control"):
            pairs = [(d, d["outputs"][arm]) for d in subset if arm in d["outputs"]]
            if not pairs:
                continue
            cnt = Counter()
            for d, r in pairs:
                cnt["documents"] += 1
                cnt["unsupported_readings"] += bool(r["unsupported"])
                if arm in {"hinted", "source"} and r.get("links"):
                    cnt["nonempty_graphs"] += 1
                    cnt["unsupported_readings_from_nonempty"] += bool(r["unsupported"])
                if "units" in d:
                    g = {i for i, v in enumerate(r.get("unit_paths", []), 1) if v}
                    read = set(r["reader_units"])
                    n = len(d["units"])
                    cnt["units"] += n
                    if arm != "source_control":
                        cnt["encoded"] += len(g)
                        cnt["encoded_and_read"] += len(g & read)
                        cnt["complete_traceable_supported"] += (
                            len(g & read) == n and not r["unsupported"]
                        )
                    cnt["read"] += len(read)
                    cnt["complete_supported"] += len(read) == n and not r["unsupported"]
                else:
                    cnt["graph_target_full"] += r["graph_target"] == "S"
                    cnt["reading_target_full"] += r["reading_target"] == "S"
            by_group[group][arm] = dict(cnt)
    runtime = {}
    for arm in ("source", "hinted"):
        rs = [d["outputs"][arm] for d in docs]
        tokens = [r["usage"] for r in rs if "usage" in r]
        secs = sorted(r["seconds"] for r in rs if "seconds" in r)
        cues = [a for r in rs for a in r.get("anchors", [])]
        runtime[arm] = {
            "valid": sum("invalid" not in r and "error" not in r for r in rs),
            "requests": len(rs),
            "nonempty": sum(bool(r.get("links")) for r in rs),
            "finish_reasons": dict(Counter(r.get("finish", "error") for r in rs)),
            "token_limit_without_visible_output": sum(
                r.get("finish") == "length" and r.get("invalid") == "" for r in rs
            ),
            "median_seconds": round(median(secs), 2),
            "p95_seconds": round(secs[math.ceil(len(secs) * 0.95) - 1], 2),
            "receipted_cost_usd": math.fsum(v.get("cost", 0) for v in tokens),
            "edges": len(cues),
            "unique_cue": sum(len(a) == 1 for a in cues),
            "missing_cue": sum(not a for a in cues),
            "prompt_tokens": sum(v["prompt_tokens"] for v in tokens),
            "completion_tokens": sum(v["completion_tokens"] for v in tokens),
            "reasoning_tokens": sum(
                v.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
                for v in tokens
            ),
        }
    paired = {}
    for group in by_group:
        counts = Counter()
        for d in docs:
            if d["group"] != group:
                continue
            s, h = (d["outputs"][arm] for arm in ("source", "hinted"))
            if not s.get("links") or not h.get("links"):
                continue
            counts["both_nonempty"] += 1
            if "units" in d:
                counts["possible_units"] += len(d["units"])
                for arm, r in (("source", s), ("hinted", h)):
                    counts[arm] += sum(bool(path) for path in r["unit_paths"])
            else:
                counts["source"] += s["graph_target"] == "S"
                counts["hinted"] += h["graph_target"] == "S"
        paired[group] = dict(counts)
    return {"groups": dict(by_group), "runtime": runtime, "paired_nonempty": paired}


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    print(json.dumps(summarize(data["documents"]), indent=2))
