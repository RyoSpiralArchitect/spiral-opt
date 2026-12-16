"""Plot a paid landing and the registered response window on archived fresh cases."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from experiments.turnback_v import design
from experiments.turnback_v.score import DETAIL

INK = "#152C42"
MUTED = "#506476"
BLUE = "#2261AE"
RED = "#BD4638"
GREEN = "#067963"
GRID = "#DEE6EE"


def draw(folder, results, dest):
    fonts = font_manager.get_font_names()
    jp = next((name for name in ("Hiragino Sans","Noto Sans CJK JP","IPAexGothic","Yu Gothic") if name in fonts),None)
    if jp is None:
        raise RuntimeError("Install a Japanese font listed in plot.py")
    plt.rcParams.update({"font.family":["DejaVu Sans",jp],"font.size":11,"axes.labelcolor":MUTED,
                         "text.color":INK,"xtick.color":MUTED,"ytick.color":MUTED,"axes.edgecolor":GRID,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.titlelocation":"left",
                         "axes.titleweight":"bold","axes.titlepad":18,"axes.titlesize":14})
    fig, (a,b) = plt.subplots(1,2,figsize=(13.2,5.9),gridspec_kw={"width_ratios":[1.,1.16]})
    fig.subplots_adjust(left=.077,right=.979,top=.785,bottom=.215,wspace=.265)
    fig.text(.028,.91,"255回目の観測から、最後の1点をどこに置くか",fontsize=20,weight="bold")
    fig.text(.977,.917,"spiral-opt   /   256 evaluations",color=MUTED,ha="right",fontsize=11)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=GRID,linewidth=.75)
        ax.tick_params(length=0,pad=7)

    info = json.loads((results/"confirm-a-location.json").read_text())
    ex = info["primary_example"]
    assert ex["straight_segment"] and ex["selected"]
    sign = np.sign(ex["shift"]/(ex["vertex"]-ex["probe"]))
    scale = abs(ex["vertex"]-ex["probe"])
    x_star = sign*(ex["center"]-ex["probe"])/scale
    x_old = sign*(ex["parent_x"]-ex["probe"])/scale
    gap = lambda x:abs(x-x_star)*scale/ex["width"]
    lo,hi = min(-.5,x_old-.6),max(2.,x_old+.6)
    x = np.sort(np.r_[np.linspace(lo,hi,301),x_star])
    a.plot(x,gap(x),color="#89A8C4",linewidth=2.6)
    a.set_xlim(lo,hi)
    top = max(gap(lo),gap(hi))
    a.set_ylim(-.085*top,1.12*top)
    a.axvline(1,color=GREEN,linewidth=1,linestyle=(0,(3,4)))
    for xx, label, c, offset, align in (
        (0,"255回目の観測",INK,(4,13),"left"),
        (x_old,"親119の予定点",BLUE,(-9,12),"right"),
        (1,"更新したV字点",GREEN,(30,0),"left")):
        a.scatter(xx,gap(xx),s=92,edgecolors="white",linewidth=1.5,color=c,zorder=4)
        a.annotate(label,(xx,gap(xx)),xytext=offset,textcoords="offset points",ha=align,fontsize=11,color=c,bbox=dict(facecolor="white",edgecolor="none",pad=1.2))
    a.set_title("1   直線V字を回収した実例")
    a.set_ylabel("谷底からの関数値の差",labelpad=9)
    a.set_xlabel("255回目からの距離  （更新したV字点を 1 とする）",labelpad=12)
    a.set_xticks(range(int(np.ceil(lo)),int(np.floor(hi))+1))
    a.text(.045,.94,"255回目までの最小誤差   %.5f\n振り返り後の最小誤差    %.6f" %
           (ex["probe_value"]+ex["depth"],ex["vgap"]),transform=a.transAxes,va="top",linespacing=1.65,
           bbox=dict(facecolor="white",edgecolor=GRID,boxstyle="round,pad=.5"),fontsize=10)

    data = {"target":[],"other":[],"loss":[]}
    for panel in design.PANELS:
        for i,s,pc,vc,flags,r,pred,drop,pg,vg,z in DETAIL.iter_unpack((folder/(panel+".rows")).read_bytes()):
            if not (-1/6<=r<=-1/6+14/8192):
                continue
            if any(vc<k<=pc for k in (1,2)):
                key = "loss"
            elif s in design.PRIMARY and pc<2<=vc:
                key = "target"
            elif any(pc<k<=vc for k in (1,2)):
                key = "other"
            else:
                continue
            data[key].append(((r+1/6)*8192,z))
    mid = 1/6+1/128
    b.axhspan(mid-6/1024,mid+6/1024,color="#B1E4D2",zorder=1)
    for key,label,c,marker,size in (("other","その他の獲得",BLUE,"o",24),
                                    ("target","主要条件の回収",GREEN,"o",35),
                                    ("loss","親の成功の喪失",RED,"X",74)):
        arr = np.asarray(data[key]).reshape(-1,2)
        b.scatter(arr[:,0],arr[:,1],s=size,facecolors=c if key!="other" else "none",
                  edgecolors="white" if key!="other" else c,marker=marker,linewidths=.85,
                  label=label+"  "+str(len(arr)),zorder=3)
    b.set_title("2   枝30の成否を谷の深さで分ける")
    b.set_xlabel("予測からのずれ  (r + 1/6) × 8192",labelpad=12)
    b.set_ylabel("ほかの谷を基準とした深さ  C",labelpad=9)
    b.set_xlim(-.35,14.35)
    b.set_xticks(range(0,15,2))
    b.set_ylim(0,max(.38,max(z for d in data.values() for _,z in d)*1.16))
    b.legend(loc="upper center",ncol=3,fontsize=9.5,handletextpad=.2,columnspacing=.8,framealpha=.95,
             edgecolor="none",bbox_to_anchor=(.5,1.015))
    fig.text(.077,.048,"1  ｜  確認A  地点 %s ・ 条件 %s。線は局所の直線V字。" %
             (f'{ex["index"]:,}',ex["slot"]),color=MUTED,fontsize=9.4)
    fig.text(.523,.048,"2  ｜  確認A・Bで成否が変わったケース。枝1478は緑の帯の内側で振り返る。",color=MUTED,fontsize=9.4)
    fig.savefig(dest,dpi=160,facecolor="white",metadata={"Software":"spiral-opt"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("results",type=Path)
    p.add_argument("dest",type=Path)
    a = p.parse_args()
    draw(a.folder,a.results,a.dest)
