"""Render the published recall comparison and the local AMR alignment illustration."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUTPUT = Path(__file__).resolve().parent
INK = "#172b39"
TEAL = "#137668"
BLUE = "#416987"
MUTED = "#526372"
GRID = "#e5ebe9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})


def recall_figure():
    # Gutiérrez et al., arXiv:2502.14802v2, Table 4. All three rows omit the LLM filter.
    datasets = ["MuSiQue", "2Wiki", "HotpotQA", "Average"]
    methods = [
        ("Entity names → nodes", [53.8, 91.2, 78.8, 74.6], "#8095a3"),
        ("Whole query → nodes", [44.9, 65.5, 68.3, 59.6], "#46566a"),
        ("Whole query → triples", [73.0, 90.7, 95.4, 86.4], TEAL),
    ]
    fig, ax = plt.subplots(figsize=(9.4, 5.5))
    fig.subplots_adjust(left=.135, right=.94, bottom=.17, top=.73)
    fig.text(.055, .92, "Triple retrieval as a starting point", fontsize=20, weight="bold")
    fig.text(.055, .852, "HippoRAG 2  •  Supporting-passage recall at five results (%)", fontsize=11, color=MUTED)
    for idx, (name, values, color) in enumerate(methods):
        positions = [center + (idx - 1) * .215 for center in range(len(datasets))]
        ax.barh(positions, values, height=.17, label=name, color=color, zorder=2)
        for y, value in zip(positions, values):
            ax.text(value+1, y, f"{value:.1f}", va="center", fontsize=8.5, color=color, weight="bold")
    ax.set_yticks(range(4), datasets)
    ax.set_ylim(3.45, -.45)
    ax.set_xlim(0, 104)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=MUTED, pad=6)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.035), ncol=3, frameon=False,
              handlelength=1.2, handletextpad=.45, columnspacing=1.5, fontsize=9)
    fig.text(.055, .06, "Published ablation, Table 4 (Gutiérrez et al., 2025). The three settings shown use no triple filter.",
             fontsize=9, color=MUTED)
    fig.savefig(OUTPUT/"published-recall.png", dpi=165, facecolor="white")
    plt.close(fig)


def alignment_figure():
    fig, ax = plt.subplots(figsize=(10.2, 5.3))
    fig.subplots_adjust(left=.04, right=.96, top=.96, bottom=.05)
    ax.set(xlim=(0, 12), ylim=(0, 6.2))
    ax.axis("off")

    def node(x, y, label, width, shade, stroke):
        height=.58
        box = FancyBboxPatch((x-width/2, y-height/2),width,height,
                             boxstyle="round,pad=.015,rounding_size=.07",
                             facecolor=shade, edgecolor=stroke, linewidth=1.2, zorder=3)
        ax.add_patch(box)
        ax.text(x,y,label,ha="center",va="center",fontsize=10,weight="bold",zorder=4)

    def link(start, end, label, label_xy, color):
        arrow=FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=11,linewidth=1.45,
                              color=color,shrinkA=1,shrinkB=1,zorder=2)
        ax.add_patch(arrow)
        ax.text(*label_xy,label,ha="center",va="center",fontsize=9,color=color,
                bbox={"facecolor":"white","edgecolor":"none","pad":.8})

    ax.text(.05,5.86,"One participant connects the two events",fontsize=19,weight="bold")
    ax.text(.05,5.37,"Query AMR   •   Selected concepts and roles from the local parse",fontsize=11,color=MUTED)
    for x,label,w,shade,stroke in [(1,"Mira",1.15,"#f1f5f7",BLUE),(3.25,"thank-01",1.5,"#e8f1f5",BLUE),
                                   (6,"person",1.45,"#dcf1e9",TEAL),(8.75,"repair-01",1.55,"#e8f1f5",BLUE),
                                   (11,"pump P-17",1.6,"#f1f5f7",BLUE)]:
        node(x,4.55,label,w,shade,stroke)
    link((2.49,4.55),(1.59,4.55),"ARG0",(2.02,4.8),BLUE)
    link((4.01,4.55),(5.25,4.55),"ARG1",(4.61,4.8),BLUE)
    link((7.96,4.55),(6.74,4.55),"ARG0",(7.35,4.8),BLUE)
    link((9.55,4.55),(10.17,4.55),"ARG1",(9.85,4.8),BLUE)
    node(6,3.44,"engineer-01",1.8,"#e8f1f5",BLUE)
    link((6,3.75),(6,4.24),"ARG0",(6.37,3.99),BLUE)
    ax.plot([.05,11.95],[2.85,2.85],color=GRID)
    ax.text(.05,2.42,"Candidate memory path   •   Conditional on both mentions identifying Jo",fontsize=11,color=MUTED)
    for x,label,w in [(1.4,"Mira",1.4),(6,"Jo",1.2),(10.6,"pump P-17",1.85)]:
        node(x,1.58,label,w,"#dcf1e9",TEAL)
    link((2.12,1.58),(5.38,1.58),"THANKED",(3.74,1.86),TEAL)
    link((6.62,1.58),(9.66,1.58),"REPAIRED",(8.15,1.86),TEAL)
    ax.text(3.74,1.11,"“Mira thanked Jo.”",ha="center",fontsize=9,color=MUTED)
    ax.text(8.15,1.11,"“Jo, an engineer, repaired pump P-17.”",ha="center",fontsize=9,color=MUTED)
    ax.text(.05,.38,"The arrows in the lower row summarize event frames. Each result retains the original role edges and source sentence.",
            fontsize=9,color=MUTED)
    fig.savefig(OUTPUT/"query-alignment.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    recall_figure()
    alignment_figure()
