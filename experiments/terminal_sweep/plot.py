"""Plot the development cutoff surface and independent held-out paired effects."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


RESULTS = Path(__file__).resolve().parent/"results"
PARENT = "r-spread-steep-off"
LEGACY = "p12-interleave"
CUTOFFS = (2, 4, 6, 8, 12, 16, 24, 32)
MODES = ("active", "reopen", "vertex")
DOMAINS = (("familiar", "confirm", "Familiar families"),
           ("affine", "transfer", "Affine-transformed families"))
LEVELS = (("primary", "target_rate", "0.01"), ("strict", "strict_rate", "0.001"))
INK, MUTED, GRID = "#203540", "#52666e", "#d8e2e4"
TEAL, ORANGE = "#047a70", "#a04d19"
CMAP = LinearSegmentedColormap.from_list("effect", ["#bc664c", "#fcfaf6", "#32938a"])


def signed(x):
    return "0.00" if abs(x) < 0.005 else f"{x:+.2f}".replace("-", "−")


def load(folder):
    studies, hashes = {}, {}
    for stage in ("screen", "confirm", "transfer"):
        raw = (folder/stage/"summary.json").read_bytes()
        s = json.loads(raw)
        if s["stage"] != stage or s["errors"] or s.get("interrupted") or not s.get("winner"):
            raise ValueError(f"incomplete {stage} measurement")
        if s["primary"] != .01 or s["strict"] != .001:
            raise ValueError("unexpected target thresholds")
        hashes[stage+"_sha256"] = hashlib.sha256(raw).hexdigest()
        if stage != "screen":
            if s["winner"] != studies["screen"]["winner"] or s["selection_sha256"] != hashes["screen_sha256"]:
                raise ValueError(f"{stage} does not point to this locked screen")
        studies[stage] = s
    return studies, hashes


def surfaces(screen):
    mats = {}
    for domain, _, _ in DOMAINS:
        scores = screen["domains"][domain]
        for _, rate, _ in LEVELS:
            mats[domain, rate] = [[100*(scores[f"t{cutoff}-{mode}"][rate]-scores[PARENT][rate])
                                   for cutoff in CUTOFFS] for mode in MODES]
    return mats


def draw(studies, hashes, path):
    screen = studies["screen"]
    winner = screen["winner"]
    window, mode = winner.split("-")
    cutoff = int(window[1:])
    mats = surfaces(screen)
    # Use the same color scale across domains within each accuracy target.
    scales = {rate: max(.01, max(abs(x) for dom, _, _ in DOMAINS
                                  for row in mats[dom, rate] for x in row))
              for _, rate, _ in LEVELS}
    holdout_ends = [100*p for _, stage, _ in DOMAINS for stats in studies[stage]["paired"].values()
                    for level in ("primary", "strict") for p in stats[level]["ci95"]]
    low, high = min(min(holdout_ends), 0), max(max(holdout_ends), 0)
    padding = max(.15, (high-low)*.08)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
                         "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED}):
        fig = plt.figure(figsize=(13.6, 10.8), facecolor="white")
        fig.text(.035,.965,"When should the final evaluations return to polishing?",
                 fontsize=21,fontweight="bold",va="top")
        fig.text(.035,.924,f"The screen selected {mode} with {cutoff} evaluations remaining.",
                 fontsize=13,color=MUTED)
        fig.text(.035,.87,"Cutoff sweep",fontsize=16,fontweight="bold")
        fig.text(.035,.839,"Cells show changes in hit rate versus the parent in percentage points. "
                          "The outline marks the locked choice.",fontsize=10.5,color=MUTED)
        lefts = (.135,.612)
        width = .352
        for j,(domain,stage,title) in enumerate(DOMAINS):
            left = lefts[j]
            fig.text(left,.793,f"{title}  ·  {screen['domain_blocks'][domain]:,} screen blocks",
                     fontsize=12.5,fontweight="bold")
            for i,(_,rate,target) in enumerate(LEVELS):
                bottom = (.64,.472)[i]
                extent = scales[rate]
                ax = fig.add_axes((left,bottom,width,.110))
                grid = mats[domain,rate]
                ax.imshow(grid,origin="upper",aspect="auto",cmap=CMAP,
                          norm=TwoSlopeNorm(vmin=-extent,vcenter=0,vmax=extent))
                for row in range(3):
                    for col,value in enumerate(grid[row]):
                        ax.text(col,row,signed(value),ha="center",va="center",fontsize=9.1,
                                color="white" if abs(value)>.84*extent else INK)
                ax.set_xticks(range(len(CUTOFFS)),[str(v) for v in CUTOFFS])
                ax.set_yticks(range(3),[s.title() for s in MODES])
                ax.set_xticks([v-.5 for v in range(1,8)],minor=True)
                ax.set_yticks([.5,1.5],minor=True)
                ax.grid(which="minor",color="white",lw=1)
                ax.tick_params(which="both",length=0)
                ax.tick_params(axis="x",labelbottom=(i==1))
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.add_patch(Rectangle((CUTOFFS.index(cutoff)-.475, MODES.index(mode)-.48),
                                       .95,.96,fc="none",ec=INK,lw=2.0))
                fig.text(left,bottom+.122,f"Gap ≤ {target}",fontsize=10.5,fontweight="bold")
            fig.text(left+width/2,.423,"Evaluations remaining when polishing takes priority",
                     ha="center",fontsize=10,color=MUTED)
        fig.text(.035,.363,"Independent confirmation",fontsize=16,fontweight="bold")
        handles = [Line2D([],[],marker="o",color=TEAL,label="Gap ≤ 0.01",lw=1.5),
                   Line2D([],[],marker="s",mfc="white",color=ORANGE,label="Gap ≤ 0.001",lw=1.5)]
        fig.legend(handles=handles,loc="center right",bbox_to_anchor=(.977,.373),
                   ncol=2,frameon=False,fontsize=10.5)
        for j,(domain,stage,title) in enumerate(DOMAINS):
            s = studies[stage]
            left = lefts[j]
            fig.text(left,.318,f"{title}  ·  {s['domain_blocks'][domain]:,} fresh blocks",
                     fontsize=12.5,fontweight="bold")
            ax = fig.add_axes((left,.135,width,.163))
            ax.set_xlim(low-padding,high+2.8*padding)
            ax.set_ylim(-.55,1.55)
            ax.axvline(0,color="#8498a0",lw=1.1,zorder=1)
            ax.grid(axis="x",color=GRID,linewidth=.8,zorder=0)
            for y,control in ((1,PARENT),(0,LEGACY)):
                for level,offset,color,marker in (("primary",.19,TEAL,"o"),("strict",-.19,ORANGE,"s")):
                    stat = s["paired"][control][level]
                    point = stat["gain"]*100
                    a,b = [x*100 for x in stat["ci95"]]
                    ax.hlines(y+offset,a,b,lw=1.7,color=color)
                    ax.vlines((a,b),y+offset-.046,y+offset+.046,color=color,lw=1.5)
                    ax.plot(point,y+offset,marker=marker,ms=5.8,mec=color,
                            mfc=color if level=="primary" else "white",zorder=3)
                    ax.annotate(signed(point),(b,y+offset),xytext=(5,0),textcoords="offset points",
                                va="center",fontsize=9.5,color=color)
            ax.set_yticks([1,0],["vs parent","vs legacy"])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            for edge in ("left","right","top"): ax.spines[edge].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(length=0)
            ax.set_xlabel("Change in hit rate (percentage points)",labelpad=7)
        fig.text(.035,.066,"Whiskers show paired 95% intervals from 5,000 whole-block bootstrap draws. "
                          "Screen differences are descriptive.",fontsize=10,color=MUTED)
        fig.text(.035,.037,f"The parent is {PARENT}. The legacy solver is {LEGACY}.  "
                          "The cutoff changes the last allocation decisions at the same total evaluation budget.",
                 fontsize=10,color=MUTED)
        fig.savefig(path,dpi=170,metadata=hashes)
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=RESULTS)
    cli.add_argument("--output",type=Path)
    args = cli.parse_args()
    studies, hashes = load(args.results)
    draw(studies,hashes,args.output or args.results/"cutoffs.png")
