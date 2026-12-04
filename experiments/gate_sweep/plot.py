"""Plot the gate screen and paired results for the one locked policy."""
import argparse
from collections import Counter
import json
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


T2 = "t2-vertex"
T4 = "t4-vertex"
DOMAINS = ("familiar", "affine")
BLUE, GREEN, RED, GREY = "#155b8e", "#17805f", "#b4422e", "#7f8a95"


def read(folder, stage):
    return json.loads((folder / stage / "summary.json").read_text())


def screen(ax, data):
    eligible = set(data["eligible"])
    winner = data["winner"]
    def delta(arm):
        return tuple(100 * (data["domains"][domain][arm]["strict_rate"] -
                            data["domains"][domain][T2]["strict_rate"]) for domain in DOMAINS)
    for rules, color, label in [
        (set(data["rule_ids"]) - eligible, GREY, "Outside screen criteria"),
        (eligible, BLUE, "Eligible"),
    ]:
        counts = Counter(delta(arm) for arm in rules)
        if counts:
            ax.scatter([p[0] for p in counts], [p[1] for p in counts],
                       s=[12 + 9 * sqrt(n) for n in counts.values()], c=color, alpha=.70,
                       edgecolors="white", linewidths=.4, label=label, zorder=3)
    for rule, marker, color, label in [(T4, "x", RED, "Always start at 4"),
                                       (winner, "*", "#e89c24", "Locked gate")]:
        x, y = delta(rule)
        ax.scatter(x,y,s=140 if marker=="*" else 46,marker=marker,color=color,
                   edgecolors="#724900" if marker=="*" else None,linewidths=1,label=label,zorder=5)
    ax.axhline(0, color=GREY, lw=.9)
    ax.axvline(0, color=GREY, lw=.9)
    ax.set(xlabel="Familiar families (percentage points)", ylabel="Affine families (percentage points)")
    ax.set_title("A   Screen gain over fixed T2 at gap 0.001", loc="left", fontweight="bold")
    ax.legend(fontsize=8, loc="best", frameon=True, framealpha=.95)
    ax.xaxis.set_major_locator(MaxNLocator(5))


def confirmation(ax, panels):
    colors = (BLUE, GREEN)
    for i,summary in enumerate(panels):
        for j, threshold in enumerate(("primary", "strict")):
            metric = summary["paired"][T2][threshold]
            x = 100*metric["gain"]
            lo, hi = [100*v for v in metric["ci95"]]
            y = 2.6 - (i*1.5+j*.46)
            ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],marker="o",color=colors[i],
                        ecolor=colors[i],capsize=4,elinewidth=1.8,ms=5,zorder=3)
    ax.axvline(0,color=GREY,lw=.9)
    ax.set_yticks([2.6,2.14,1.1,.64], ["Familiar   0.01", "Familiar   0.001",
                                        "Affine   0.01", "Affine   0.001"])
    ax.set_ylim(.2,3)
    ax.set(xlabel="Locked gate minus fixed T2 (percentage points)")
    ax.set_title("B   Independent confirmation (95% intervals)", loc="left", fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(5))


def routing(ax, panels):
    height=.28
    for i,(domain, panel) in enumerate(zip(DOMAINS,panels)):
        counts = panel["strict_opportunities"][domain]
        chosen = panel["strict_switches"]["overall"]
        for j,(potential,actual,color) in enumerate([("strict_t4_only","selected_rescues",GREEN),
                                                     ("strict_t2_only","selected_losses",RED)]):
            y = (1-i)*1.1 + (.19 if j==0 else -.19)
            n, n_selected = counts[potential], chosen[actual]
            ax.barh(y,n,color="#e2e7ea",height=height)
            ax.barh(y,n_selected,color=color,height=height)
            ax.text(n+1.5,y,f"{n_selected} / {n}",va="center",fontsize=9)
    ax.set_yticks([1.29,.91,.19,-.19],["Familiar   T4 rescues","Familiar   T4 losses",
                                         "Affine   T4 rescues","Affine   T4 losses"])
    largest = max(v for domain,p in zip(DOMAINS,panels) for v in p["strict_opportunities"][domain].values())
    ax.set_xlim(0, max(10,largest*1.20+3))
    ax.set(xlabel="Cases at gap 0.001   ·   color shows where the gate actually chose T4")
    ax.set_title("C   Which differences between the two finishes did the gate select?",loc="left",fontweight="bold")


def draw(folder, output):
    data = read(folder,"screen")
    panels = [read(folder,s) for s in ("confirm","transfer")]
    if any(s["winner"] != data["winner"] for s in panels):
        raise ValueError("inconsistent locked winner")
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titlepad":9}):
        fig = plt.figure(figsize=(11,7.1),layout="constrained")
        axes=fig.subplot_mosaic([["screen","confirm"],["routing","routing"]],
                                gridspec_kw={"height_ratios":[1.5,.95]})
        screen(axes["screen"],data)
        confirmation(axes["confirm"],panels)
        routing(axes["routing"],panels)
        fig.suptitle("Start polishing now or wait two more calls?",x=.015,ha="left",
                     fontsize=15,fontweight="bold")
        fig.savefig(output,dpi=165,bbox_inches="tight",facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=Path(__file__).with_name("results"))
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    draw(args.results,args.output or args.results/"gate.png")
