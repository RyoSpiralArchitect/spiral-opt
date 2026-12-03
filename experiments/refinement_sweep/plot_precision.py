"""Render paired precision results using the two completed verification summaries."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

FREE = "p12-free"
INTERLEAVED = "p12-interleave"
INK = "#172e3b"
TEAL = "#087b72"
SLATE = "#475b6d"
GRID = "#dde3e5"
GROUPS = (
    ("check", "Known families", ("asymmetric", "hidden", "ripple_decoy", "flat_needle", "smooth_multi", "rastrigin")),
    ("novel", "Novel families", ("cusp", "chirp", "double_basin", "edge_well")),
)
LABELS = {"asymmetric":"Asymmetric", "hidden":"Hidden", "ripple_decoy":"Ripple + decoy",
          "flat_needle":"Flat needle", "smooth_multi":"Smooth multi", "rastrigin":"Rastrigin",
          "cusp":"Cusp", "chirp":"Chirp", "double_basin":"Double basin", "edge_well":"Edge well"}


def read_summary(path, expected):
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report["stage"] != expected or report["winner"] != INTERLEAVED or report["errors"]
            or report["targets"] != {"primary":0.01,"strict":0.001}):
        raise ValueError(f"unexpected stage, candidate, errors or thresholds in {path}")
    return report


def clean_axes(ax):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=GRID)
    ax.tick_params(axis="both", length=0, labelsize=9.5, pad=5, colors=SLATE)


def family_rates(fig, reports):
    ax = fig.add_axes((0.14, 0.19, 0.32, 0.62))
    clean_axes(ax)
    ax.set(xlim=(59,101.5), ylim=(-0.55,11.9), xticks=(60,70,80,90,100))
    ax.set_xlabel("Runs reaching normalized gap ≤ 0.001 (%)", labelpad=10)
    y_ticks, y_labels = [], []
    ax.text(1.045, 10.88, "Free / interleaved", transform=ax.get_yaxis_transform(),
            va="center", fontsize=8.4, color=SLATE)
    for (stage, name, families), top in zip(GROUPS,(10.25,2.85)):
        if set(reports[stage]["families"]) != set(families):
            raise ValueError(f"incomplete {stage} families")
        ax.text(-0.34, top+0.63, f"{name}    n = {reports[stage]['blocks']:,} blocks",
                transform=ax.get_yaxis_transform(), fontweight="bold", fontsize=10, va="center")
        for i, family in enumerate(families):
            y = top-i
            arms = reports[stage]["families"][family]
            free, inter = (100*arms[r]["strict_rate"] for r in (FREE,INTERLEAVED))
            ax.plot([free,inter],[y,y],color="#8f9fa6",lw=2.1,zorder=2)
            ax.scatter(free,y,s=68,facecolor="white",edgecolor=SLATE,linewidth=1.5,zorder=3)
            ax.scatter(inter,y,s=23,marker="D",facecolor=TEAL,edgecolor="none",zorder=4)
            y_ticks.append(y)
            y_labels.append(LABELS[family])
            ax.text(1.045, y, f"{free:.1f} / {inter:.1f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8.8, color=INK)
    ax.set(yticks=y_ticks,yticklabels=y_labels)


def paired_gains(fig,reports):
    ax=fig.add_axes((0.675,0.28,0.285,0.49))
    clean_axes(ax)
    ax.set(xlim=(-1.2,4.75), ylim=(-0.6,4.95), xticks=(-1,0,1,2,3,4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:+g}" if x else "0"))
    ax.set_xlabel("Interleaved minus free (percentage points)",labelpad=11)
    ax.axvline(0,color="#687781",lw=1.1)
    ticks, labels=[], []
    for (stage,name,_), top in zip(GROUPS,(3.65,1.0)):
        report=reports[stage]
        ax.text(-0.23,top+0.66,name,transform=ax.get_yaxis_transform(),
                va="center",fontweight="bold",fontsize=10)
        for offset,threshold in enumerate(("primary","strict")):
            y=top-offset
            p=report["comparisons"][FREE][threshold]
            gain=100*p["gain"]; low,hi=[100*x for x in p["percentile_ci95"]]
            ax.errorbar(gain,y,xerr=[[gain-low],[hi-gain]],fmt="D",ms=5,color=TEAL,
                        ecolor=INK,elinewidth=1.7,capsize=4,capthick=1.3)
            label=f"{gain:+.2f} [{low:+.2f}, {hi:+.2f}]" if any((gain,low,hi)) else "0.00 [0.00, 0.00]"
            ax.annotate(label,(gain,y),xytext=(0,-12),textcoords="offset points",fontsize=8.4,
                        ha="right" if gain>3 else "left",va="top",color=INK)
            ticks.append(y); labels.append(f"≤ {report['targets'][threshold]:g}")
    ax.set(yticks=ticks,yticklabels=labels)


def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",type=Path,default=here/"results/check.json")
    parser.add_argument("--novel",type=Path,default=here/"results/novel.json")
    parser.add_argument("--output",type=Path,default=here/"results/precision.png")
    args=parser.parse_args()
    reports={s:read_summary(getattr(args,s),s) for s in ("check","novel")}
    with plt.rc_context({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK,"font.size":10}):
        fig=plt.figure(figsize=(12.2,7.1), facecolor="white")
        fig.text(0.032,0.95,"Precision of two parabolic refinement schedules",fontsize=18,fontweight="bold")
        fig.text(0.032,0.9,"Both use up to four brackets and at most 12 local evaluations per bracket.",fontsize=11,color=SLATE)
        fig.text(0.032,0.83,"Strict-target success by family",fontsize=14,fontweight="bold")
        fig.text(0.60,0.83,"Paired difference in success rate",fontsize=14,fontweight="bold")
        family_rates(fig,reports); paired_gains(fig,reports)
        fig.legend(handles=[Line2D([],[],marker="o",ls="none",mfc="white",mec=SLATE,ms=8,label="Free parabolic steps"),
                            Line2D([],[],marker="D",ls="none",mfc=TEAL,mec="none",ms=6,label="Interleaved steps")],
                   loc="upper left",bbox_to_anchor=(0.025,0.093),frameon=False,ncol=2,fontsize=9.5,columnspacing=1.6)
        fig.text(0.6,0.145,"Bars span paired 95% bootstrap intervals.\nEach family has equal weight in its panel.",
                 fontsize=9.4, color=SLATE, linespacing=1.5)
        fig.text(0.032,0.035,"Free may take successive parabolic steps. Interleaved inserts an anchored step after a paid parabolic proposal.",
                 fontsize=9.2,color=SLATE)
        metadata={stage+"_sha256":hashlib.sha256(getattr(args,stage).read_bytes()).hexdigest() for stage in reports}
        fig.savefig(args.output,dpi=190,format="png",metadata=metadata)
        plt.close(fig)


if __name__=="__main__":
    main()
