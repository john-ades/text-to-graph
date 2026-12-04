"""Render the retrospective charts from audit.py output using matplotlib."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE.parent / "evidence.json").read_text())
COLORS = {"stock": "#758294", "four": "#C27D47", "revisable": "#186B76"}
TEAL, BLUE, RUST, GRAY = "#186B76", "#3C6390", "#A65232", "#DCE5E8"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "font.family": "DejaVu Sans",
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False, "axes.labelcolor": "#253745",
    "text.color": "#182B37", "xtick.color": "#34495A", "ytick.color": "#34495A",
    "savefig.facecolor": "white", "savefig.dpi": 165,
})


def save(fig, name):
    fig.savefig(HERE / name, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def split_performance():
    groups = ["cup", "scenes", "transfer", "confirmation", "audit", "prose"]
    names = ["Cup / bowl\n14 streams", "Original\n48 streams", "Additional I\n24 streams",
             "Additional II\n16 streams", "Untouched\n8 streams", "LitBank\n12 passages"]
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    fig.subplots_adjust(top=.78, bottom=.22, left=.07, right=.99)
    ax.axvspan(3.54, 5.52, color="#EFF4F4", zorder=0)
    for idx, (arm, label) in enumerate([("stock","Stock F-Coref"),("four","Four-mention minimum"),("revisable","Revisable v3")]):
        numer = [DATA["streams"][arm][g][0] for g in groups]
        values = [a/b for a,b in (DATA["streams"][arm][g] for g in groups)]
        positions = [j+(idx-1)*.225 for j in range(len(groups))]
        bars = ax.bar(positions, values, width=.20, color=COLORS[arm], label=label, zorder=3)
        for bar, number in zip(bars, numer):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.025,str(number),
                    ha="center",va="bottom",fontsize=8)
    ax.set(xticks=range(6), xticklabels=names, ylim=(0,1.13), ylabel="Entire stream correct",
           yticks=[0,.25,.5,.75,1], xlim=(-.52,5.52))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y",color="#DAE2E5",lw=.7,zorder=1)
    ax.tick_params(length=0)
    fig.suptitle("Revisable references passed the development cases and failed to generalize",
                 x=.065, y=.99, ha="left", fontsize=14, fontweight="bold")
    ax.legend(ncols=3,frameon=False,loc="lower left",bbox_to_anchor=(-.005,1.01),fontsize=9)
    fig.text(.07,.025,"Labels above bars count complete streams. The final eight share four scenes. Each literary passage has one gold target.",fontsize=9)
    save(fig, "resolver-results.png")


def grounding():
    fig, axes = plt.subplots(1,2,figsize=(10.9,4.35),gridspec_kw={"width_ratios":[1.02,1]})
    fig.subplots_adjust(left=.21, right=.99, wspace=.49, top=.79, bottom=.19)
    ax=axes[0]
    items=[("Named antecedent present",DATA["antecedents_at_gold_offset"],TEAL),
           ("Pronoun linked",DATA["literary_breakdown"]["linked"],TEAL),
           ("Lost at repeated forms",DATA["literary_breakdown"]["multiple surface matches"],RUST),
           ("No pronoun concept",DATA["literary_breakdown"]["no pronoun concept"],BLUE)]
    for y,(label,n,c) in enumerate(items):
        ax.barh(y,12,color="#EDF1F3",height=.5)
        ax.barh(y,n,color=c,height=.5)
        ax.text(n-.17,y,str(n),va="center",ha="right",color="white",fontweight="bold",fontsize=9)
    ax.set(yticks=range(4),yticklabels=[x[0] for x in items],xticks=[0,3,6,9,12],xlim=(0,12.1),
           xlabel="Targets out of 12")
    ax.invert_yaxis()
    ax.set_title("Archived literary cases",loc="left",fontsize=11,fontweight="bold",pad=10)
    ax.tick_params(length=0)
    ax=axes[1]
    screen=DATA["litbank_screen"]
    families=[("All four",screen["counts"])] + [(k,screen["by_family"][k]) for k in ("he","she","they","it")]
    for y,(label,v) in enumerate(families):
        frac=v["multiple"]/sum(v.values())
        ax.barh(y,1,color="#EDF1F3",height=.53)
        ax.barh(y,frac,color=BLUE if y else TEAL,height=.53)
        ax.text(frac-.015,y,f"{100*frac:.1f}%",color="white",va="center",ha="right",fontsize=9)
    ax.set(yticks=range(5),yticklabels=[x[0] for x in families],xticks=[0,.25,.5,.75,1],
           xlim=(0,1.01), xlabel="Annotated mentions with multiple matches")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.invert_yaxis()
    ax.set_title("Same-family forms in a LitBank sentence",loc="left",fontsize=11,fontweight="bold",pad=10)
    ax.tick_params(length=0)
    fig.suptitle("A unique spelling is a poor prerequisite for recording a pronoun",x=.055,ha="left",y=.99,fontsize=14,fontweight="bold")
    fig.text(.055,.01,"Right panel counts 9,063 annotated third-person forms in excerpts from 100 books. It measures the matching condition only.",fontsize=9)
    save(fig,"mention-grounding.png")


def long_stream():
    fig,ax=plt.subplots(figsize=(7.4,3.65))
    fig.subplots_adjust(left=.105,right=.98,bottom=.23,top=.75)
    data=DATA["scale"]
    x=[r["gap"] for r in data]
    for key,marker,label,color in (("p50","o","Median",TEAL),("p95","s","95th percentile",RUST)):
        ax.plot(x,[1000*r[key] for r in data],marker=marker,color=color,label=label,lw=2)
    ax.set(xscale="log",xticks=x,xticklabels=["1","8","100","10,000"],ylim=(60,152),
           xlabel="Intervening segments (log scale)",ylabel="Milliseconds")
    ax.grid(axis="y",color="#DCE4E6",lw=.8)
    ax.tick_params(which="both",length=0)
    ax.legend(frameon=False,ncols=2,loc="upper left")
    fig.suptitle("Indexed revision lookup stayed selective for one known cue",x=.08,ha="left",
                 y=.985,fontsize=13,fontweight="bold")
    fig.text(.08,.005,"One match and 30 lookup DB hits at every gap. Five warm, rolled-back trials per gap. Parsing and durable commit excluded.",fontsize=8)
    save(fig,"long-stream-lookup.png")


if __name__ == "__main__":
    split_performance()
    grounding()
    long_stream()

