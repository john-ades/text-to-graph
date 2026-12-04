"""Plot the counts from a completed retrieval acceptance run."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
report = json.loads((root / "final.json").read_text())
trials = report["trials"]
positive = [r for r in trials if r["split"] == "held-out" and r["facts"]]
checks = [
    ("Present in stored AMR", "represented"),
    ("At least one fact seeded", "direct_seed_fact_count"),
    ("Exact result assembled", "gold_in_candidates"),
    ("Passed to reranker", "gold_in_finalists"),
    ("Supported result in top 5", "hit_at_5"),
]
rows = [sum(bool(r[key]) for r in positive) for _, key in checks]
timed = [r for r in trials if r["split"] == "held-out"]
types = ["Two-hop" if len(r["facts"]) == 2 else "Fact" if r["facts"] else "Control" for r in timed]
colors = {"Two-hop": "#326f9b", "Fact": "#328471", "Control": "#a26039"}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained",
                         gridspec_kw={"width_ratios": [1.25, 1]})
stages, latency = axes
y = range(len(rows))
stages.barh(y, rows, color="#326f9b", height=0.56)
stages.set_yticks(list(y), [label for label, _ in checks])
for i, count in enumerate(rows):
    stages.text(count + .07, i, f"{count}/{len(positive)}", va="center")
stages.invert_yaxis()
stages.set_xlim(0, len(positive) + 1)
stages.set_xlabel("Positive held-out queries")
stages.set_title("Where answers survived", loc="left", fontweight="bold")
for pos, name in enumerate(colors):
    values = [r["seconds"] for r, typ in zip(timed, types) if typ == name]
    offsets = [(i - (len(values) - 1) / 2) * .12 for i in range(len(values))]
    latency.scatter([pos + dx for dx in offsets], values, color=colors[name], s=45, zorder=3)
latency.set_xticks(range(len(colors)), list(colors))
latency.set_xlim(-.6, 2.6)
latency.set_ylim(bottom=0)
latency.set_ylabel("Seconds per English query")
latency.set_title("Warm local search latency", loc="left", fontweight="bold")
latency.grid(axis="y", linestyle=":", alpha=.5)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(root / "figures" / "retrieval.png", dpi=170)
