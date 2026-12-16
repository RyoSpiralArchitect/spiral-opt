"""Plot two real, paid historical examples. Lines connect measured neighbors only."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from experiments.outer_v import run
from experiments.outer_v.test_outer_v import FLAT, BOWL, objective

PAPER = "#FAFBF8"
INK, MUTED, FAINT = "#172F41", "#536A7B", "#D5E0E2"
EARLY, LATE = "#2D579E", "#A74C24"
WIN = "#006D61"


def draw(path):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,
                         "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED})
    fig = plt.figure(figsize=(12,7.15),facecolor=PAPER)
    fig.text(.055,.923,"When the steeper side flips",size=21,weight="bold")
    fig.text(.055,.867,"Both valleys switch sides on call 255. The earlier slope separates these two cases.",size=12,color=MUTED)
    for j,(case,title) in enumerate(((FLAT,"Straight V"),(BOWL,"Quadratic"))):
        fn,phase,depth = objective(case)
        base,opened,selected = (run(i,fn,(-16.,16.),phase=phase,capture=True) for i in (0,1,2))
        paid = selected["observations"][:255]
        assert paid==base["observations"][:255]==opened["observations"][:255]
        f = selected["decision"]["features"]
        assert f["turn"]=="flip" and selected["decision"]["changed"]==(j==0)
        low = min(paid[:-1], key=lambda pair:pair[1])
        ordered = sorted(paid)
        k = ordered.index(paid[-1])
        local = ordered[k-2:k+3]
        assert low==local[1 if not j else 3]
        x,y = np.array(local).T
        x = (x-case[1][0])*1e3
        y += depth
        left = .055+j*.477
        fig.text(left,.786,title,weight="bold",size=15)
        fig.text(left+.407,.786,("Return to V","Keep parent")[j],ha="right",weight="bold",size=12,color=WIN)
        ax = fig.add_axes([left+.03,.400,.375,.325],facecolor=PAPER)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color(FAINT)
        ax.tick_params(length=0,pad=6,labelsize=10)
        ax.set_axisbelow(True)
        ax.set(ylim=(-.12,2.4),yticks=[0,1,2],xlabel="Position relative to minimum  (×10⁻³)")
        ax.grid(axis="y",color=FAINT,lw=.8)
        ax.plot(x,y,color="#9CAFB8",lw=1.6,zorder=2)
        for indices,color in (([0,1] if not j else [3,4],EARLY),([2,3] if not j else [1,2],LATE)):
            ax.plot(x[indices],y[indices],lw=3.1,color=color,zorder=3)
        ax.scatter(x,y,color=INK,s=46,zorder=4,edgecolor=PAPER,lw=1)
        ax.scatter(x[2],y[2],s=76,color=LATE,marker="D",edgecolor=PAPER,lw=1,zorder=5)
        for i,label in enumerate(("Earlier slope","Updated slope","Earlier slope vs. nearest level")):
            z = .257-.043*i
            color = (EARLY,LATE,MUTED)[i]
            fig.text(left,z,label,color=color)
            values = [("Left" if not j else "Right")+f"    {max(f['pre_left'],f['pre_right']):.2f}",
                      ("Right" if not j else "Left")+f"    {max(f['left'],f['right']):.2f}",f"{f['scaled']:.3%}"]
            fig.text(left+.407,z,values[i],ha="right",weight="bold",color=color)
        for n,(label,value) in enumerate((("Parent",base["fun"]+depth),("V",opened["fun"]+depth))):
            chosen = n!=j
            fig.text(left+.239*n,.098,f"{label}   {value:.6f}",ha="left",color=WIN if chosen else MUTED,
                     weight="bold" if chosen else "normal",size=12)
        fig.add_artist(Line2D([left,left+.407],[.145,.145],transform=fig.transFigure,color=FAINT,lw=1))
    fig.text(.055,.028,"Y shows the gap to the true minimum. Bottom row shows the best gap after 256 calls.     ◆  Call 255     /     Development A, centers 122478 and 140386",color=MUTED,size=9)
    fig.savefig(path,dpi=150,facecolor=PAPER)
    plt.close(fig)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    draw(ap.parse_args().out)
