"""Plot the incremental effect over fixed T2 and the follow-up's matched strict hits."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


GREEN, BLUE, RED, GREY = "#11745e", "#447590", "#ad4b38", "#8996a0"


def read(path):
    return json.loads(path.read_text())


def draw(root, output):
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False}):
        fig, axes = plt.subplots(2,2,figsize=(10,6.8),layout="constrained")
        for col,(stage,label) in enumerate((("confirm","Familiar families"),("transfer","Affine families"))):
            first=read(root/stage/"summary.json")
            new=read(root/"followup"/stage/"summary.json")
            ax=axes[0,col]
            for y,(key,threshold) in enumerate((("strict","0.001"),("primary","0.01"))):
                for metric,ci,dy,color in [(first["paired"]["t2-vertex"][key],"ci95",-.115,BLUE),
                                            (new["paired"]["t2"][key],"ci99",.115,GREEN)]:
                    mid=metric["gain"]*100
                    lo,hi=[v*100 for v in metric[ci]]
                    ax.errorbar(mid,y+dy,xerr=[[mid-lo],[hi-mid]],fmt="o",color=color,
                                capsize=4,ms=5,elinewidth=1.8,zorder=3)
            ax.set_yticks([1,0],["Gap 0.01","Gap 0.001"])
            ax.set_ylim(-.45,1.5)
            ax.set_title(label,loc="left",fontweight="bold")
            ax.set_xlabel("Success-rate gain over fixed T2 (percentage points)")
            ax.axvline(0,lw=1,color=GREY)
            ax.grid(axis="x",alpha=.15)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            if not col:
                ax.legend([Line2D([],[],color=c,marker="o") for c in (BLUE,GREEN)],
                          ["Progress alone (95% interval)","Progress + geometry (99% interval)"],
                          handlelength=1.6,loc="best",fontsize=8)
            ax=axes[1,col]
            y=range(len(new["families"]))
            families=list(new["families"])
            wins=[new["families"][f]["rescues"] for f in families]
            losses=[new["families"][f]["losses"] for f in families]
            ax.barh(y,wins,color=GREEN,height=.52)
            ax.barh(y,[-v for v in losses],color=RED,height=.52)
            extent=max(1,max(wins),max(losses))
            pad=.025*extent
            for i,(win,loss) in enumerate(zip(wins,losses)):
                if win:
                    ax.text(win+pad,i,str(win),va="center",fontsize=8)
                if loss:
                    ax.text(-loss-pad,i,str(loss),ha="right",va="center",fontsize=8)
                if not (win or loss):
                    ax.text(pad,i,"0",va="center",fontsize=8,color=GREY)
            ax.axvline(0,lw=.8,color=GREY)
            ax.set_xlim(-max(losses)-.17*extent,max(wins)+.17*extent)
            ax.set_yticks(list(y),[f.replace("_"," ") for f in families])
            ax.invert_yaxis()
            ax.set_xlabel("Matched cases at gap 0.001")
            ax.set_title(f"Geometry gate · {new['matched_cases']:,} cases",loc="left",fontsize=10)
            ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
            if not col:
                ax.legend([Patch(color=RED),Patch(color=GREEN)],["Lost T2 hits","Rescued T2 misses"],
                          loc="upper center",bbox_to_anchor=(.5,-.22),ncols=2,fontsize=8)
        fig.suptitle("Starting the final polish two evaluations earlier",ha="left",x=.02,
                     fontsize=15,fontweight="bold")
        fig.savefig(output,dpi=170,bbox_inches="tight",facecolor="white")
        plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
    cli.add_argument("--output",type=Path)
    a=cli.parse_args()
    draw(a.results,a.output or a.results/"followup"/"comparison.png")
