"""Plot prespecified span alternatives and the independently confirmed selected point."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(data):
    sweep=json.loads((data/"training-audit.json").read_text())["two_flat_flanks_extent_sweep"]
    confirmed=[json.loads((data/(p+".json")).read_text())["groups"] for p in ("confirm-a","confirm-b")]
    extents=(1.,2.,4.,8.)
    colors=("#155e72","#b25132")
    fig,(ax,loss)=plt.subplots(1,2,figsize=(10.3,4.8))
    for axis in (ax,loss):
        axis.axvspan(1.85,2.15,color="#dfede5",zorder=0)
        axis.set_xticks(range(4),["1×","2×","4×","8×"])
        axis.set_xlabel("Minimum flat span on each flank / V half-width")
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="y",color="#e3e8e9",lw=.75)
        axis.set_axisbelow(True)
    for i,(rep,den) in enumerate((("a",9087),("b",9281))):
        off=(i-.5)*.09
        xs=[j+off for j in range(4)]
        ys=[100*sweep[str(x)]["linear_well/"+rep]["strict_saved"]/den for x in extents]
        marker="o" if i==0 else "s"
        ax.plot(xs,ys,marker=marker,markersize=5,color=colors[i],lw=1.7,ls="-" if i==0 else "--")
        actual=100*confirmed[i]["linear_well"]["strict"]["additional_recovery_fraction"]
        ax.scatter(2+off,actual,s=100,marker="*",facecolor=colors[i],edgecolor="white",lw=.6,zorder=4)
        for fam,color in (("quadratic_well","#495a92"),("ripple_decoy","#bc602c")):
            vals=[sweep[str(x)][fam+"/"+rep]["strict_lost"] for x in extents]
            loss.plot(xs,vals,color=color,marker=marker,markersize=5,ls="-" if i==0 else "--",lw=1.6)
    ax.set(title="Remaining straight-V losses recovered",ylabel="Share recovered (%)",ylim=(-4,104))
    loss.set(title="Previous control successes given back",ylabel="Historical cases at gap ≤ 0.001")
    ax.legend(handles=[Line2D([],[],color=colors[0],marker="o",label="Historical A"),Line2D([],[],color=colors[1],marker="s",ls="--",label="Historical B"),
                       Line2D([],[],color="#294539",marker="*",ms=10,lw=0,label="Fresh A/B at 4×")],loc="upper right",fontsize=9,frameon=False)
    loss.legend(handles=[Line2D([],[],color="#495a92",label="Quadratic"),Line2D([],[],color="#bc602c",label="Ripple"),
                 Line2D([],[],color="#53616b",marker="o",label="A"),Line2D([],[],color="#53616b",ls="--",marker="s",label="B")],
                 loc="upper right",frameon=False,fontsize=9,ncol=2)
    fig.suptitle("How far must the observed plateau extend?",x=.085,y=.98,ha="left",fontsize=17,fontweight="bold")
    fig.subplots_adjust(left=.085,right=.98,top=.8,bottom=.19,wspace=.28)
    fig.savefig(data/"extent-sweep.png",dpi=155,facecolor="white",metadata={"Software":"spiral-opt"})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    plot(p.parse_args().data)
