"""Draw the first registered narrow-linear gain and missed opportunity in independent A."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from experiments.affine_finish.common import write_json
from experiments import affine_finish, veto_finish
from experiments.bilateral_finish import design
from experiments.three_valleys.prepare import PARAM, unpack_block
from experiments.three_valleys.replay import PAIR, recorded


def plot(data):
    examples=json.loads((data/"examples.json").read_text())
    base="confirm-a/linear_well/0.015/strict/"
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.8),sharey=True)
    rows=[]
    for ax,key in zip(axes,("veto/gain","curvature/loss"),strict=True):
        e=examples[base+key]
        idx=e["center"]
        with (data/"confirm-a.params").open("rb") as f:
            f.seek(idx*PARAM.size)
            block=unpack_block(PARAM.unpack(f.read(PARAM.size)),"familiar")
        obj,bounds,minimum,_=design.objective(block,e["family"],e["width"])
        _,v=recorded(affine_finish.run_locked,obj,bounds,256)
        _,j=recorded(veto_finish.run_locked,obj,bounds,256)
        assert v[:-16]==j[:-16]
        points=sorted(PAIR.iter_unpack(v[:-16]))
        pos=min(range(len(points)),key=lambda i:points[i][1])
        five=points[pos-2:pos+3]
        assert len(five)==5
        width=e["width"]
        center=block["center"]
        norm=lambda x:(x-center)/width
        px,py=zip(*[(norm(x),y-minimum) for x,y in five],strict=True)
        lo,hi=-2.65,5.45
        grid=np.linspace(lo,hi,1400)
        ax.plot(grid,[obj(center+float(z)*width)-minimum for z in grid],color="#b9c0c5",lw=2.4,zorder=1)
        for i in (0,3):
            ax.plot(px[i:i+2],py[i:i+2],color="#426985",lw=2.1,zorder=2)
        ax.scatter(px,py,s=33,color="#153952",edgecolors="white",linewidths=.8,zorder=3)
        vx,vy=PAIR.unpack(v[-16:])
        jx,jy=PAIR.unpack(j[-16:])
        taken=e["retained_v"]
        ax.scatter(norm(vx),vy-minimum,marker="D",s=57,facecolor="#157960" if taken else "white",
                   edgecolor="#157960",linewidth=1.8,zorder=5)
        ax.scatter(norm(jx),jy-minimum,marker="x",s=59,color="#a04b2f",linewidth=1.8,zorder=4)
        title="V kept" if taken else "V declined"
        ax.set_title(f"{title}  ·  center {idx:,}",loc="left",fontweight="bold",color="#153952",fontsize=12,pad=8)
        ratios=e["apex_agreement"]
        ax.text(.035,.80,f"Exterior slope agreement\n{max(ratios):.6f}  /  {min(ratios):.6f}",
                transform=ax.transAxes,va="top",fontsize=10,bbox=dict(facecolor="white",edgecolor="none",alpha=.88))
        ax.set(xlim=(lo,hi),ylim=(-.12,2.24),xlabel="Distance from true bottom / well width")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#e4e8eb",lw=.8)
        ax.set_axisbelow(True)
        rows.append(dict(panel=e["panel"],center_id=idx,width=width,true_center=center,five_paid_neighbors=five,
                         native_endpoint=[jx,jy],v_endpoint=[vx,vy],apex_agreement=ratios,selected_v=taken,
                         best_gaps=e["gaps"],paid_prefix_sha256=e["paid_prefix_sha256"]))
    axes[0].set_ylabel("Objective gap above the true minimum")
    fig.suptitle("Where a thin straight V meets the background",x=.08,y=.98,ha="left",fontsize=17,fontweight="bold")
    legend=[Line2D([],[],color="#b9c0c5",lw=2.5,label="True objective"),
            Line2D([],[],color="#426985",marker="o",lw=2,label="Paid exterior segment"),
            Line2D([],[],color="#157960",marker="D",lw=0,label="V proposal"),
            Line2D([],[],color="#a04b2f",marker="x",lw=0,markersize=8,label="Parent proposal")]
    fig.legend(handles=legend,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.004))
    fig.subplots_adjust(left=.08,right=.985,top=.81,bottom=.22,wspace=.12)
    fig.savefig(data/"linear-examples.png",dpi=155,facecolor="white",metadata={"Software":"spiral-opt"})
    plt.close(fig)
    write_json(data/"illustrations.json",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    plot(p.parse_args().data)
