"""Compare eligible correct links retained and wrong merges accepted."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path("build/tiny-link-verifier")
groups=json.loads((root/"results.json").read_text())["groups"]
arms=["maverick","native","head","head_0.5"]
names=["Maverick alone","Maverick score cutoff","Tiny head, strict cutoff","Tiny head, 0.5 cutoff"]
fig,axes=plt.subplots(1,3,sharey=True,figsize=(10.5,3.9))
panels=[
    ("Namesake challenge","Correct links kept","test/fresh-matched","supported",12,"#1f766e"),
    ("Namesake challenge","Wrong merges accepted","test/fresh-matched","wrong",12,"#a6553f"),
    ("Natural prose","Correct links kept","test/natural","supported",29,"#1f766e"),
]
for ax,(subtitle,label,group,key,maximum,color) in zip(axes,panels):
    values=[groups[group][a][key] for a in arms]
    ax.barh(range(len(arms)),values,color=color,height=.55)
    for j,v in enumerate(values):
        ax.text(v+maximum*.024,j,str(v),va="center",fontsize=10)
    ax.set_xlim(0,maximum*1.13)
    ax.set_xticks([0,maximum//2,maximum])
    ax.set_xlabel(label,fontsize=10)
    ax.set_title(subtitle,fontsize=12,loc="left",weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5,labelsize=10)
    ax.grid(axis="x",color="#e6e6e6",lw=.7)
    ax.set_axisbelow(True)
axes[0].set_yticks(range(len(arms)),labels=names)
axes[0].invert_yaxis()
fig.suptitle("What the verifier keeps and defers",x=.02,y=.97,ha="left",fontsize=16,weight="bold")
fig.text(.02,.025,"The matched challenge includes 12 genuine and 12 distinct-person cases. Natural prose covers 24 separate sources.\n"
         "The strict cutoffs were selected on calibration sources. The graph fallback was outside the measurement.",fontsize=9)
fig.subplots_adjust(left=.22,right=.98,top=.77,bottom=.28,wspace=.25)
fig.savefig(Path(__file__).with_name("verifier.png"),facecolor="white",dpi=155)
plt.close(fig)
