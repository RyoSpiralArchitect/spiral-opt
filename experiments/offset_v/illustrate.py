"""Plot the measured development example and the correction, using only two 256-call traces."""
import argparse
from pathlib import Path
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from experiments.measured_v.geometry import offer
from experiments.offset_v import run
from experiments.offset_v.test_offset_v import OFFSET, objective

INK = "#162C40"
MUTED = "#53697D"
SOFT = "#DBE4E8"
OLD = "#B64B25"
NEW = "#00796E"
PAPER = "#FAFBF8"


def draw(path):
    fn,phase,depth = objective(OFFSET)
    before,after = (run(k,fn,(-16.,16.),phase=phase,capture=True) for k in ("parent",2007))
    paid = after["observations"]
    g = offer(paid[:254],(-16.,16.),math.nan)
    b,y = g["bottom"],g["y"]
    x,z = paid[254]
    xp,yp = before["observations"][-1]
    xv,yv = paid[-1]
    assert z>y and x!=g["probe"] and yv+depth==0 and yp+depth>.01
    slope = (z-y)/(x-b)
    floor = y-slope*abs(xv-b)
    assert abs(floor-yv)<1e-12
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,
                         "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED})
    fig = plt.figure(figsize=(12,5.75),facecolor=PAPER)
    fig.text(.046,.91,"A higher observation can still locate the bottom",size=21,weight="bold")
    fig.text(.047,.85,"Development panel A    /    center 63,120    /    depth only    /    256 calls per policy",color=MUTED)
    for box,zoom in (([.086,.223,.48,.51],False),([.68,.223,.28,.51],True)):
        ax = fig.add_axes(box,facecolor=PAPER)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color(SOFT)
        ax.tick_params(length=0,pad=7,labelsize=10)
        ax.grid(axis="y",color=SOFT,lw=.8)
        ax.set_axisbelow(True)
        ax.set_ylabel("Objective value" if not zoom else "Gap from known minimum",labelpad=9,fontsize=10)
        if not zoom:
            ax.set_title("01     The extra point reveals a steeper side",loc="left",pad=14,size=12,weight="bold")
            grid = np.sort(np.r_[np.linspace(-13.137,-13.106,400),g["probe"],xv])
            ax.plot(grid,g["predicted"]+g["steep"]*abs(grid-g["probe"]),color=MUTED,ls="--",lw=1.6)
            ax.plot(grid,floor+slope*abs(grid-xv),color=NEW,lw=2.3)
            ax.set(xlim=(grid.min(),grid.max()),ylim=(-1.36,.63))
            ax.set_xticks([-13.135,-13.125,-13.115,-13.105],labels=["−13.135","−13.125","−13.115","−13.105"])
            ax.scatter(b,y,s=72,color=INK,zorder=4,edgecolor=PAPER,lw=1)
            ax.scatter(x,z,s=80,color=OLD,zorder=4,edgecolor=PAPER,lw=1)
            ax.scatter(xv,yv,s=85,marker="D",color=NEW,zorder=4,edgecolor=PAPER,lw=1)
            ax.annotate("255   Higher",xy=(x,z),xytext=(-111,13),textcoords="offset points",color=OLD,weight="bold",
                        arrowprops=dict(arrowstyle="-",color=OLD,shrinkB=7))
            ax.annotate("Best so far",xy=(b,y),xytext=(14,-17),textcoords="offset points",color=INK)
            ax.annotate("256",xy=(xv,yv),xytext=(-35,-2),textcoords="offset points",color=NEW,weight="bold")
            ax.legend([Line2D([],[],color=MUTED,lw=1.6,ls="--"),Line2D([],[],color=NEW,lw=2.3)],
                      ["Fit after 254","Fit after 255"],frameon=False,loc="upper left",fontsize=10)
        else:
            ax.set_title("02     Last call, magnified",loc="left",pad=14,size=12,weight="bold")
            grid = np.sort(np.r_[np.linspace(xv-.00035,xv+.00026,200),xv])
            ax.plot(grid,slope*abs(grid-xv),color=NEW,lw=2.3)
            ax.set(ylim=(-.0025,.030),xlim=(grid.min(),grid.max()))
            ax.set_yticks([0.,.01,.02,.03])
            ax.set_xticks([-13.1267,-13.1265,-13.1263],labels=["−13.1267","−13.1265","−13.1263"])
            ax.scatter(xp,yp+depth,s=82,color=OLD,zorder=4,edgecolor=PAPER,lw=1)
            ax.scatter(xv,yv+depth,s=85,marker="D",color=NEW,zorder=4,edgecolor=PAPER,lw=1)
            ax.annotate("1478   0.0170",xy=(xp,yp+depth),xytext=(13,1),textcoords="offset points",color=OLD,weight="bold")
            ax.annotate("2007   0",xy=(xv,0.),xytext=(15,2),textcoords="offset points",color=NEW,weight="bold")
        ax.set_xlabel("Position x",labelpad=9,fontsize=10)
    fig.text(.047,.045,"Both policies observe the same first 255 points. Lines show fitted V models. Only the final query changes.",
             size=10,color=MUTED)
    fig.savefig(path,dpi=160,metadata={"Software":"spiral-opt"})
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    draw(p.parse_args().out)
