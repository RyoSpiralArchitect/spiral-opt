"""Render the two primary height-gate contrasts from the published group summaries."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1), layout="constrained")
    for ax, domain, title, limits, ticks in (
        (axes[0], "familiar", "Original four families", (-.5, 3), (0, 1, 2, 3)),
        (axes[1], "smooth", "Smooth three-well control", (-50, 5), (-50, -40, -30, -20, -10, 0)),
    ):
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12,pad=11)
        ax.axvline(0,color="#444444",lw=1)
        for rep,y in (("a",1),("b",0)):
            data=json.loads((folder/f"{domain}-{rep}.json").read_text())
            pair=data["groups"]["all"]["strict"]["against"]["height"]
            lo,hi=(v*100000 for v in pair["ci99"])
            mean=pair["gain"]*100000
            color="#006858" if mean>0 else "#923d24"
            ax.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt="o",color=color,capsize=4,lw=1.8,ms=6)
        ax.set(xlim=limits,xticks=ticks,ylim=(-.65,1.65),yticks=(0,1),yticklabels=("Panel B","Panel A"))
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.16)
        ax.tick_params(axis="y",length=0)
    fig.supxlabel("Change in 0.001 successes per 100,000 cases (paired 99% intervals)",fontsize=10)
    fig.savefig(folder/"strict-comparison.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot(Path(__file__).with_name("results"))
