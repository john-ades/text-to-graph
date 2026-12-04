"""Plot blind judgments for the frozen writer and subsequent experimental policy."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

root = Path("build/identity-v5")
def read(path):
    return json.loads(path.read_text())
paired = read(root/"scorecard.json")["arms"]
full = read(root/"shared/review/scorecard.json")["arms"]
trial = read(root/"name-trial/scorecard.json")
panels = []
for split, title in (("dev", "Development\n30 sources"), ("locked", "Earlier holdout\n100 sources"), ("fresh", "Fresh windows\n20 sources")):
    panels.append((title, {
        version: (paired[f"{split}/{version}"]["correct"], paired[f"{split}/{version}"]["accepted"])
        for version in ("4","5")
    }))
panels.append(("Full documents\n2 sources", {**{arm:(full[arm]["supported"],full[arm]["accepted"]) for arm in ("4","profile","5")}, "trial":(trial["shared"]["correct"],trial["shared"]["accepted"])}))
valid = root/"validation-stream/review/scorecard.json"
if valid.exists():
    data = read(valid)["arms"]
    panels.append(("New documents\n2 sources", {arm:(data[arm]["supported"], data[arm]["accepted"]) for arm in ("4","profile","5","trial")}))
fig, axes = plt.subplots(1,len(panels), figsize=(len(panels)*2.85,3.65), sharey=True, layout="constrained",width_ratios=[len(v)/2 for _, v in panels])
largest = max(n for _, panel in panels for y,n in panel.values())
for i,(ax,(title,rows)) in enumerate(zip(axes,panels)):
    names=[]
    for j,(arm,(yes,n)) in enumerate(rows.items()):
        ax.bar(j,yes,width=.64,color="#17746c",label="Text supports identity" if i==0 and j==0 else None)
        ax.bar(j,n-yes,bottom=yes,width=.64,color="#d69356",label="Insufficient or different" if i==0 and j==0 else None)
        ax.text(j,n+.5,f"{yes}/{n}",ha="center",fontsize=8)
        names.append({"4":"v4","5":"v5","profile":"Profile\nonly","trial":"Name\ntrial"}[arm])
    ax.set_xticks(range(len(rows)),names,fontsize=8)
    ax.set_title(title,fontsize=11)
    ax.spines[["top","right"]].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].set_ylabel("Accepted links")
axes[0].set_ylim(0,largest*1.17+1)
fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
fig.suptitle("How many accepted identities did the source text support?",fontsize=15)
fig.savefig(Path(__file__).with_name("accepted-links.png"),dpi=160)
