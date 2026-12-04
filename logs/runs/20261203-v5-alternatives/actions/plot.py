import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
p=Path("build/v5-alternatives")
r=json.loads((p/"release-gates.json").read_text())["sets"]
fig,axs=plt.subplots(1,3,figsize=(13.4,4.9),gridspec_kw={"width_ratios":[1.05,1.05,1]})
arms=["4","5","local","alternatives"]
labels=["v4","Frozen v5","Within-source readings","Full readings"]
for ax,(subset,title) in zip(axs[:2],[("archived","Four development documents"),("unseen","Six newly frozen documents")]):
    for y,arm in enumerate(arms):
        d=r[subset][arm]
        ax.barh(y,d["supported"],color="#087e80",height=.56)
        ax.barh(y,d["accepted"]-d["supported"],left=d["supported"],color="#d06432",height=.56)
        ax.annotate(f'{d["supported"]}/{d["accepted"]}',(d["accepted"],y),xytext=(4,0),textcoords="offset points",va="center",fontsize=9)
    ax.set_xlim(0,max(r[subset][a]["accepted"] for a in arms)*1.27)
    ax.set_title(title,loc="left",size=11,weight="bold")
    ax.set_xlabel("Initial identity links")
ax=axs[2]
for y,arm in enumerate(arms):
    v=len(r["unseen"][arm]["distinct_supported_bridges"])
    ax.barh(y,v,color="#4059a3",height=.56)
    ax.annotate(str(v),(v,y),xytext=(4,0),textcoords="offset points",va="center",fontsize=9)
ax.set_xlim(0,max(1,max(len(r["unseen"][a]["distinct_supported_bridges"]) for a in arms))*1.3)
ax.set_xlabel("Distinct entity and source-pair links")
ax.set_title("New-document bridges",loc="left",size=11,weight="bold")
for i,ax in enumerate(axs):
    ax.set_yticks(range(4),labels if i==0 else [""]*4)
    ax.invert_yaxis()
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    ax.grid(axis="x",alpha=.14)
    ax.set_axisbelow(True)
fig.suptitle("Accepted identity links in chronological shared graphs",x=.02,ha="left",fontsize=17,weight="bold")
fig.legend(handles=[Patch(color="#087e80",label="Supported"),Patch(color="#d06432",label="Different or insufficient"),Patch(color="#4059a3",label="Supported non-date, non-ID cross-source entities")],loc="lower center",ncol=3,frameon=False,fontsize=9)
fig.subplots_adjust(left=.14,right=.985,bottom=.22,top=.8,wspace=.18)
fig.savefig("logs/runs/20261203-v5-alternatives/reports/precision-and-yield.png",dpi=165,bbox_inches="tight")
