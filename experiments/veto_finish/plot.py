"""Draw the first helpful and harmful veto on the two preregistered shape controls."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

RESULTS = Path(__file__).with_name("results")


def panel(ax, case, family, title, top, ticks):
    row = case["pair"][family]
    c, w = case["center"], case["width"]
    u = np.linspace(-.08, .08, 801)
    y = abs(u) if family=="linear_well" else u*u
    ax.plot(u,y,color="#565f67",lw=1.6)
    ax.axhspan(0,.001,color="#d6ebd7",alpha=.9)
    ax.axhline(.001,ls="--",lw=.8,color="#608665")
    for x,fy in row["nearest_paid"]:
        pos=(x-c)/w
        if abs(pos)<=.08:
            ax.scatter(pos,fy+1,color="#65727b",s=21,zorder=3)
    for key,color,marker in (("v","#08776c","o"),("native","#af4924","D")):
        x,fy=row[key]
        ax.scatter((x-c)/w,fy+1,marker=marker,s=82,c=color,edgecolors="white",linewidths=1.05,zorder=4)
    ax.set(title=title,xlim=(-.08,.08),ylim=(-top*.055,top),yticks=ticks,xticks=[-.08,-.04,0,.04,.08])
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(length=3,labelsize=9)
    ax.grid(axis="y",alpha=.14)
    ax.set_xlabel("Position relative to true center / well width",fontsize=9)


if __name__=="__main__":
    examples=json.loads((RESULTS/"shape-examples.json").read_text())["shape-a"]
    fig, axes=plt.subplots(1,2,figsize=(9.4,3.7))
    fig.subplots_adjust(left=.085,right=.975,bottom=.26,top=.70,wspace=.35)
    panel(axes[0],examples["linear_well_lost"],"linear_well","Linear floor, center 50",.084,[0,.02,.04,.06,.08])
    panel(axes[1],examples["quadratic_well_saved"],"quadratic_well","Quadratic floor, center 681",.0068,[0,.002,.004,.006])
    axes[0].set_ylabel("Gap at queried position",fontsize=9)
    fig.text(.065,.93,"Where returning to the parent helps or hurts",fontsize=16,fontweight="bold")
    fig.text(.065,.81,"Final evaluation at budget 256. Shading marks a gap of 0.001 or less.",fontsize=10,color="#37444a")
    handles=[Line2D([],[],ls="",marker=m,color=c,markersize=6,label=t) for m,c,t in
             (("o","#65727b","Earlier paid point"),("o","#08776c","V from curvature rule"),("D","#af4924","Parent after veto"))]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,.01))
    fig.savefig(RESULTS/"shape-comparison.png",dpi=165,facecolor="white")
    plt.close(fig)
