"""Compare every registered exact depth at the chosen distance with the locked fresh result."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from experiments.short_flank.geometry import DEPTHS, Rule


def plot(data):
    diag = json.loads((data/"training-audit.json").read_text())["simple_exact_depth_or_reach_sweep"]
    sweep = [diag[Rule(d,"exact","half",10.,0.,"none",0.).id] for d in DEPTHS]
    fresh = [json.loads((data/(name+".json")).read_text())["groups"]["linear_well"]["strict"]
             for name in ("confirm-a","confirm-b")]
    colors = {"a":"#12636a","b":"#a84d31","quadratic_well":"#385783","ripple_decoy":"#aa671d"}
    fig, (ax, losses) = plt.subplots(1, 2, figsize=(11.4,4.65))
    for axis in (ax, losses):
        axis.axvspan(-.35,.35,color="#e5eee7",zorder=0)
        axis.set_xticks(range(len(DEPTHS)),[str(d-1) for d in DEPTHS])
        axis.set_xlim(-.5,len(DEPTHS)-.5)
        axis.set_xlabel("Additional observed points on the short side", labelpad=9)
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="y", color="#dde3e5", linewidth=.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=3, color="#94a1a6", labelsize=9)
    for j,(rep,total) in enumerate((("a",11275),("b",11457))):
        off = -.09 if j==0 else .09
        xs = [i+off for i in range(len(DEPTHS))]
        style = dict(marker=("o","s")[j], lw=1.55, ms=4, linestyle=("-","--")[j])
        ax.plot(xs,[100*r["linear_well/"+rep]["strict_saved"]/total for r in sweep],
                label="Historical "+rep.upper(), color=colors[rep], **style)
        for fam,label in (("quadratic_well","Quadratic"),("ripple_decoy","Ripple")):
            losses.plot(xs,[r[fam+"/"+rep]["strict_lost"] for r in sweep],
                        color=colors[fam],label=label+" "+rep.upper(),**style)
    ax.scatter([-.09,.09], [100*r["additional_fraction"] for r in fresh], marker="*", s=110,
               color="#252e30",edgecolor="white",linewidth=.6,zorder=5,label="Fresh A/B (locked depth)")
    ax.set(ylabel="Remaining strict linear losses recovered (%)",ylim=(-5,103))
    ax.legend(loc="center",bbox_to_anchor=(.57,.42),frameon=False,fontsize=9)
    losses.set(ylabel="Historical strict hits lost (cases)",ylim=(-300,8600))
    losses.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    losses.legend(loc="center",bbox_to_anchor=(.61,.46),ncol=2,frameon=False,fontsize=9)
    ax.set_title("Straight V",loc="left",fontweight="bold",fontsize=12)
    losses.set_title("Quadratic and ripple controls",loc="left",fontweight="bold",fontsize=12)
    fig.text(.085,.935,"Extending the short side at a fixed 10 half-widths",fontweight="bold",fontsize=17)
    fig.text(.085,.873,"One flat long interval, exact short depth and normalized gap ≤ 0.001.",fontsize=10.5,color="#43565a")
    fig.subplots_adjust(left=.085,right=.984,top=.755,bottom=.17,wspace=.26)
    fig.savefig(data/"depth-sweep.png",dpi=150,facecolor="white",metadata={"Software":"spiral-opt"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    plot(parser.parse_args().data)
