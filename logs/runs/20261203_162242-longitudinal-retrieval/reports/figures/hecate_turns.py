"""Plot observed owner-visible turn durations from the recorded Hecate r5 release."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

rows = json.loads(Path(sys.argv[1]).read_text())["results"]
labels = {
    "threads": "Two project threads",
    "preference": "Updated preference",
    "procedure": "Revised procedure",
}
selected = [r for r in rows if r["arm"] == "compact" and r["name"] in labels]
fig, ax = plt.subplots(figsize=(7.4, 2.8), layout="constrained")
for y, row in enumerate(selected):
    left = 0
    for i, seconds in enumerate(row["owner_visible_s"]):
        ax.barh(
            y,
            seconds,
            left=left,
            height=0.53,
            color=["#536979", "#386b89", "#087557"][i],
        )
        ax.text(
            left + seconds / 2,
            y,
            f"{seconds:.1f}s",
            color="white",
            ha="center",
            va="center",
            fontsize=9,
        )
        left += seconds
ax.set_yticks(range(len(selected)), [labels[r["name"]] for r in selected])
ax.invert_yaxis()
ax.set_xlabel("Owner-visible seconds across three turns, one M2 trial per scenario")
ax.set_title(
    "Existing Hecate timings before any graph integration", loc="left", weight="bold"
)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
fig.savefig(Path(__file__).with_name("hecate-turns.png"), dpi=155)
