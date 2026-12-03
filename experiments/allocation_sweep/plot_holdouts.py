"""Compare paired effects across the three frozen allocation experiments."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


RESULTS = Path(__file__).resolve().parent / "results"
INK, MUTED, GRID = "#182f3d", "#4e626b", "#e0e4e2"
PRIMARY, STRICT = "#087969", "#904c2a"
ADAPT, ROUTER = "r-spread-steep-off", "routed-four"
ROWS = ((3.6, "Stagnation rule", "Selected from 36 rules"),
        (2.55, "Relief rule", "Selected from 18 rules"),
        (1.23, "Four-valley switch", "Fixed combination"),
        (.18, "Relief rule, always on", "Same sites as the switch"))


def read(results):
    panels, metadata = {}, {}
    for stage in ("confirm", "transfer"):
        data = []
        for prefix in ("", "relief-", "route-"):
            path = results/(prefix+stage)/"summary.json"
            payload = path.read_bytes()
            s = json.loads(payload)
            metadata[prefix+stage+"_sha256"] = hashlib.sha256(payload).hexdigest()
            if s["errors"] or s.get("interrupted") or s["stage"] != stage or s["primary"] != .01 or s["strict"] != .001:
                raise ValueError(f"incompatible holdout in {path}")
            if prefix == "route-":
                if s["winner"] != ROUTER or s["verified_router_pairs"] != s["rows"]//3:
                    raise ValueError("incomplete router confirmation")
                data.extend([s["paired"][ROUTER], s["paired"][ADAPT]])
            else:
                if prefix == "relief-" and s["winner"] != ADAPT:
                    raise ValueError("retested fixed allocation rule does not match")
                data.append(s["paired"])
        panels[stage] = data
    return panels, metadata


def signed(v):
    return f"{v:+.2f}".replace("-", "−") if abs(v) >= .005 else "0.00"


def render(panels, path, metadata):
    all_ends = [100*x for stages in panels.values() for row in stages for level in row.values()
                for x in level["ci95"]]
    lo, hi = min(-1., *all_ends), max(1., *all_ends)
    span = hi-lo
    with plt.rc_context({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK}):
        fig = plt.figure(figsize=(12.1, 6.25), facecolor="white")
        fig.text(.035,.927,"Allocation rules on held-out functions",fontsize=21,fontweight="bold")
        fig.text(.035,.867,"Change in the fraction of runs reaching the target at the same callback budget, in percentage points.",
                 fontsize=10.8,color=MUTED)
        handles = [Line2D([], [], marker=marker, color=color, markerfacecolor=face,
                          linewidth=1.6, markersize=6, label=label)
                   for marker, color, face, label in (("o",PRIMARY,PRIMARY,"Gap ≤ 0.01"),
                                                       ("s",STRICT,"white","Gap ≤ 0.001"))]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.972,.975),
                   frameon=False, ncols=2, handlelength=1.7, columnspacing=1.1, fontsize=10)
        bottom, height, ymin, ymax = .244, .5, -.33, 4.13
        for stage, title, x in (("confirm", "Familiar families", .28), ("transfer", "Transfer families", .645)):
            ax = fig.add_axes((x,bottom,.32,height))
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x",color=GRID,linewidth=.9)
            ax.axvline(0,color=MUTED,lw=1.2,zorder=1)
            ax.axvline(1 if stage=="confirm" else -1,color="#5d6571",linestyle=(0,(3,3)),lw=1.1)
            ax.axhline(1.91,color=GRID,lw=1)
            ax.set_ylim(ymin,ymax)
            ax.set_xlim(lo-span*.08, hi+span*.25)
            ax.set_yticks([])
            ax.xaxis.set_major_locator(MultipleLocator(.5 if span < 4 else 1))
            ax.tick_params(axis="x",length=0,labelsize=9,color=MUTED,labelcolor=MUTED)
            ax.set_title(title,loc="left",pad=9,fontsize=13,fontweight="bold",color=INK)
            for (y, _, _), series in zip(ROWS, panels[stage]):
                for level, offset, color, marker, face in (("primary",.17,PRIMARY,"o",PRIMARY),
                                                            ("strict",-.17,STRICT,"s","white")):
                    stat = series[level]
                    gain = 100*stat["gain"]
                    low, high = [100*q for q in stat["ci95"]]
                    ax.errorbar(gain,y+offset,xerr=[[gain-low],[high-gain]],fmt=marker,
                                mec=color,mfc=face,color=color,lw=1.65,ms=5.8,capsize=3.4,zorder=4)
                    ax.annotate(signed(gain),(high,y+offset),xytext=(5,0),textcoords="offset points",
                                ha="left",va="center",fontsize=9.1,color=color,
                                bbox=dict(facecolor="white",edgecolor="none",pad=.5))
        fig.text(.035,.768,"Tested method",fontsize=11,color=MUTED,fontweight="bold")
        for y, title, detail in ROWS:
            fy = bottom + (y-ymin)/(ymax-ymin)*height
            fig.text(.035,fy+.007,title,fontsize=11.5,fontweight="bold",va="center")
            fig.text(.035,fy-.023,detail,fontsize=9.5,color=MUTED,va="center")
        fig.text(.035,.158,"Whiskers show 95% intervals from 5,000 paired block resamples. Dashed lines mark the primary thresholds of +1 and −1 point.",
                 fontsize=9.5,color=MUTED)
        fig.text(.035,.107,"The first two methods each used fresh cohorts of 2,048 familiar and 1,024 transfer blocks. The last two methods shared 4,096 familiar and 2,048 transfer blocks.",
                 fontsize=9.05,color=MUTED)
        fig.text(.035,.055,"All comparisons use the published interleaved-polish solver as the control.",fontsize=9.5,color=INK)
        fig.savefig(path,dpi=190,format="png",metadata=metadata)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=RESULTS)
    parser.add_argument("--output",type=Path,default=RESULTS/"holdouts.png")
    args = parser.parse_args()
    panels, provenance = read(args.results)
    render(panels,args.output,provenance)
