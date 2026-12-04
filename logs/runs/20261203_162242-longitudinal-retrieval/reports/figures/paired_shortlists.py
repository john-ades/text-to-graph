"""Compare equal-sized identity shortlists using the already frozen query traces."""

import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def interleave(left, right, limit):
    chosen = []
    for pair in zip_longest(left, right):
        for eid in pair:
            if eid and eid not in chosen:
                chosen.append(eid)
                if len(chosen) == limit:
                    return chosen
    return chosen


reports = Path(__file__).resolve().parents[1]
frozen = json.loads((reports.parent / "working/verified/gap-1000.json").read_text())
assert frozen["complete"] and frozen["gap"] == 1000
cases = []
for row in frozen["rows"]:
    if row["identity"] is None:
        continue
    old = row["writer"]["candidates"]
    hybrid = list(dict.fromkeys(h["entity"] for h in row["hits"] if h["entity"]))
    combined = interleave(old, hybrid, 5)
    gold = set(row["target_entities"])
    found = {
        k: bool(gold.intersection(v[:5]))
        for k, v in (("old", old), ("hybrid", hybrid), ("combined", combined))
    }
    for metric, field in (("old", "writer_pool_rank"), ("hybrid", "entity_rank")):
        assert found[metric] == (row[field] is not None and row[field] <= 5)
    cases.append(
        {
            "source": row["source"],
            "surface": row["surface"],
            "identity": row["identity"],
            "earlier_id": bool(gold),
            "writer_observed": row["writer"]["action"] != "unobserved",
            **found,
            "combined_top_five": combined,
        }
    )

# An interpretation check on two discordant annotations. Keep both rows in the
# original benchmark and show the effect of excluding them in a separate view.
set_aside = {"GUM_news_warhol", "GUM_vlog_mermaid"}
panels = {
    "As annotated": cases,
    "Two ambiguous returns set aside": [
        r for r in cases if r["source"] not in set_aside
    ],
}
assert len(panels["As annotated"]) - len(panels["Two ambiguous returns set aside"]) == 2
series = {
    "old": "Previous writer",
    "hybrid": "Hybrid search",
    "combined": "Both lists interleaved",
}
scores = {
    name: {
        "returns": len(rows),
        **{metric: sum(r[metric] for r in rows) for metric in series},
    }
    for name, rows in panels.items()
}
paired_labels = {
    (True, True): "both",
    (True, False): "old",
    (False, True): "hybrid",
    (False, False): "neither",
}
agreements = Counter(paired_labels[r["old"], r["hybrid"]] for r in cases)
out = {
    "gap": frozen["gap"],
    "scores": scores,
    "paired_outcomes": dict(agreements),
    "set_aside_sources": sorted(set_aside),
    "cases": cases,
}
(reports / "paired-shortlists.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False) + "\n"
)

fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 2.8), layout="constrained")
for ax, (name, s) in zip(axes, scores.items(), strict=True):
    for i, (key, color) in enumerate(
        zip(series, ("#778996", "#246e90", "#00835f"), strict=True)
    ):
        pct = s[key] / s["returns"] * 100
        ax.barh(i, pct, height=0.53, color=color)
        ax.text(pct + 1, i, f"{s[key]}/{s['returns']}", va="center", fontsize=10)
    ax.set(
        xlim=(0, 106),
        xticks=[0, 50, 100],
        xticklabels=["0%", "50%", "100%"],
        yticks=[0, 1, 2],
        yticklabels=list(series.values()),
    )
    ax.set_title(name, loc="left", fontsize=11)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
axes[0].invert_yaxis()
fig.suptitle(
    "Correct earlier entity among five candidates", fontsize=14, fontweight="bold"
)
fig.savefig(reports / "figures/paired-shortlists.png", dpi=160)
