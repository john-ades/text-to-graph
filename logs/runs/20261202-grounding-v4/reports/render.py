"""Render paired accuracy from the machine-readable gate results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parents[4]
base=root/"build/grounding-v4"
r=json.loads((base/"scorecard.json").read_text())
fig,axes=plt.subplots(1,3,figsize=(12,4.1),layout="constrained")
colors=["#748494","#006a70"]
for ax,field,title in zip(axes,["precision","recall","accepted_precision"],
                          ["Exact mention precision","Exact mention recall","Accepted identity precision"]):
    for idx,split in enumerate(["dev","locked"]):
        for j,v in enumerate(["3","4"]):
            stats=r[split]["all"][v]
            x=idx+(j-.5)*.34
            ax.bar(x,stats[field],width=.30,color=colors[j],label=f"v{v}" if idx==0 else None)
            a,b={"precision":("exact","predicted"),"recall":("exact","gold"),
                 "accepted_precision":("correct","accepted")}[field]
            ax.text(x,stats[field]+.022,f'{stats["counts"].get(a,0)}/{stats["counts"].get(b,0)}',
                    fontsize=8,ha="center")
    ax.set(ylim=(0,1.10),xticks=[0,1],xticklabels=["Development","Holdout"],title=title)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["top","right"]].set_visible(False)
    ax.yaxis.grid(True,alpha=.18)
    ax.set_axisbelow(True)
axes[0].legend(loc="upper left",frameon=False)
fig.savefig(Path(__file__).with_name("evaluation.png"),dpi=170)
