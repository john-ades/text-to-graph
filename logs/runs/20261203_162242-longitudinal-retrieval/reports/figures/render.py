"""Render the verified 1,000-registration replay, including the object challenge."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

charts = Path(__file__).resolve().parent
panel = json.loads((charts.parent / "verified.json").read_text())["gaps"]["1000"]
groups = [
    ("historical namesakes", "Earlier namesake cases"),
    ("John and vessels", "John and vessel cases"),
    ("GUM", "Dated corpus excerpts"),
    ("documented object namesakes", "Documented spacecraft"),
]
series = [
    ("writer_pool_rank@5", "Writer's shortlist", "#99aab5"),
    ("entity_rank@5", "Hybrid search shortlist", "#246e90"),
    ("committed_correct_links", "Correct committed links", "#00835f"),
]
fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.2), sharex=True)
for ax, (key, title) in zip(axes.flat, groups, strict=True):
    row = panel["groups"][key]
    n = row["positive"]
    for y, (metric, label, color) in enumerate(series):
        count = row[metric]
        width = count / n
        ax.barh(y, width, height=0.57, color=color)
        ax.text(width + 0.025, y, f"{count}/{n}", va="center", fontsize=10)
    ax.set_yticks(range(len(series)), [label for _, label, _ in series], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.tick_params(axis="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=9)
fig.suptitle(
    "Recovering an earlier identity after 1,000 registrations",
    fontsize=15,
    fontweight="bold",
)
fig.text(
    0.04,
    0.014,
    "Shortlists count the correct entity among five candidates. Fractions use all labeled returning mentions in each group.",
    fontsize=9,
)
fig.tight_layout(rect=(0.012, 0.055, 1, 0.94), h_pad=2, w_pad=1.2)
fig.savefig(charts / "longitudinal.png", dpi=160, bbox_inches="tight")
