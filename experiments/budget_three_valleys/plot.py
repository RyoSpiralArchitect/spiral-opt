"""Render signed strict-success differences with paired center intervals."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    fig, axes = plt.subplots(1,2,figsize=(9,3.35),layout="constrained")
    for ax,domain,title,limits,ticks in (
        (axes[0],"familiar","Original four families",(-2.,1.5),(-2,-1,0,1)),
        (axes[1],"smooth","Smooth three wells",(-3.,47.),(0,10,20,30,40)),
    ):
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12,pad=12)
        ax.axvline(0,color="#555555",lw=.9)
        for letter,offset,color in (("a",.11,"#147b6f"),("b",-.11,"#86420d")):
            group=json.loads((folder/f"{domain}-{letter}.json").read_text())["groups"]["all"]
            for ref,y in (("height",1),("three",0)):
                p=group["strict"]["against"][ref]
                point=p["gain"]*1e5
                lo,hi=(v*1e5 for v in p["ci99"])
                ax.errorbar(point,y+offset,xerr=[[point-lo],[hi-point]],fmt="o",
                            lw=1.7,ms=5,capsize=3,color=color,label=f"Panel {letter.upper()}" if y==1 else None)
        ax.set(xlim=limits,xticks=ticks,ylim=(-.5,1.55),yticks=(0,1),
               yticklabels=("vs all-budget\nthree-valley rule","vs height gate"))
        ax.tick_params(axis="y",length=0)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.16)
    axes[1].legend(frameon=False,loc="upper right",fontsize=8)
    fig.supxlabel("Change in 0.001 successes per 100,000 cases (paired 99% intervals)",fontsize=10)
    fig.savefig(folder/"budget-comparison.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot(Path(__file__).with_name("results"))
