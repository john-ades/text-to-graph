"""Generate the comparison figure directly from the registered model scores."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path("build/coref-first")
scores=json.loads((root/"scores.json").read_text())
pairs=json.loads((root/"pairs/scores.json").read_text())
arms=["fcoref","lingmess","stanza","maverick","maverick-boundaries"]
names=["F-Coref (current)","LingMess","Stanza OntoNotes","Maverick MES","Maverick MES¹"]
colors=["#748398","#748398","#226963","#147e83","#83a7a4"]
fig,axes=plt.subplots(1,3,figsize=(10.5,4.25),sharey=True,gridspec_kw={"width_ratios":[1,1,1.2]})
quantities=[
    ("Other biography openings","Linked out of 14",14,[scores[a]["targeted"]["biography"]["anchored"] for a in arms]),
    ("Distinct-person controls","Wrong links out of 12",12,[scores[a]["targeted"]["namesake"]["anchored"] for a in arms]),
    ("General prose","Correct pairs out of 76",76,[scores[a]["general"]["tp"] for a in arms]),
]
for ax,(title,label,denom,values) in zip(axes,quantities):
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e9ebeb")
    ax.barh(range(len(arms)),values,color=(["#b56c50"]*len(arms) if denom==12 else colors),height=.59)
    for j,val in enumerate(values):
        ax.text(val+denom*.025,j,str(val),va="center",fontsize=10)
    ax.set_xlim(0,denom*1.09)
    ax.set_xticks([0,denom//2,denom])
    ax.set_title(title,fontsize=12,loc="left",weight="bold",pad=10)
    ax.set_xlabel(label,fontsize=9)
    ax.tick_params(length=0,pad=5,labelsize=9)
    ax.spines[:].set_visible(False)
axes[0].set_yticks(range(len(names)),labels=names)
axes[0].invert_yaxis()
fig.suptitle("Coreference before graph fallback",x=.02,y=.97,ha="left",fontsize=17,weight="bold")
fig.text(.02,.045,"¹ Maverick with explicit source-segment boundaries. Biography counts allow a wider phrase containing the name.\n"
         "Only raw-text Maverick linked the exact Dvořák opening. General-prose scoring requires exact annotated person spans.",fontsize=9)
fig.subplots_adjust(left=.18,right=.975,wspace=.31,top=.77,bottom=.28)
out=Path(__file__).parent
fig.savefig(out/"models.png",dpi=155,facecolor="white")
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(8,3.5),sharey=True)
for ax,data,title in zip(axes,["positive_links","false_links"],["Correct links to the same person","False links between distinct people"]):
    vals=[pairs[a]["summary"]["all"][data] for a in ["fcoref","maverick"]]
    ax.barh(range(2),vals,height=.5,color="#287f78" if data=="positive_links" else "#b56c50")
    for j,val in enumerate(vals):
        ax.text(val+.21,j,str(val),va="center")
    ax.set_xlim(0,13)
    ax.set_xticks([0,3,6,9,12])
    ax.set_title(title,fontsize=10,loc="left",weight="bold")
    ax.set_xlabel("Cases out of 12",fontsize=9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=9)
axes[0].set_yticks([0,1],labels=["F-Coref","Maverick MES"])
axes[0].invert_yaxis()
fig.suptitle("Requiring two exact full names",x=.025,y=.97,ha="left",fontsize=16,weight="bold")
fig.subplots_adjust(left=.18,right=.97,top=.73,bottom=.23,wspace=.25)
fig.savefig(out/"matched-names.png",dpi=155,facecolor="white")
plt.close(fig)
