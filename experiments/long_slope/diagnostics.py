"""Describe the frozen micro-slope envelope and the physical change between the two paid points."""
import argparse
import math
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import write_json
from experiments.long_slope import design, fine, lock, records
from experiments.long_slope.replay import WITNESS

WTYPE=np.dtype([("center","<u4"),("cell","u1"),("code","u1"),("prefix","u1",(32,)),("v","<f8",(18,))])


def quantiles(data):
    return np.quantile(data,[0,.1,.5,.9,1]).tolist() if len(data) else None


def float_order(x):
    bits=x.view("<u8")
    sign=np.uint64(1)<<np.uint64(63)
    return np.where(bits&sign,~bits,bits^sign)


def nearest(linear, harmful):
    if not len(linear) or not len(harmful):
        return None
    h=harmful[np.argsort(harmful["ratio"],kind="stable")]
    r=linear["ratio"]
    j=np.searchsorted(h["ratio"],r)
    ix=np.column_stack((np.maximum(j-1,0),np.minimum(j,len(h)-1)))
    distances=np.abs(r[:,None]-h["ratio"][ix])
    i,k=np.unravel_index(distances.argmin(),distances.shape)
    def sample(row):
        return dict(center=int(row["center"]),cell=int(row["cell"]),ratio=float(row["ratio"]))
    return dict(absolute_distance=float(distances[i,k]),linear=sample(linear[i]),control=sample(h[ix[i,k]]))


def diagnostics(folder,panel):
    a=records.rows(folder/(panel+".slopes"))
    ratio=a["ratio"];native=a["code"]&3;v=(a["code"]>>2)&3
    saved=records.read(Path(__file__).with_name("results")/"training"/"fine-selection.json")
    lo,hi=saved["development_envelope"]
    fine_rule=lock.RULES["fine"]
    selections={"first_positive_coarse_cell":(ratio>0)&(ratio<=2.**-40),
        "full_fine_octave":(ratio>fine.ORIGIN)&(ratio<=fine.edge(fine.CELLS)),
        "combined_development_envelope":(ratio>=lo)&(ratio<=hi),
        "frozen_fine_window":(ratio>fine.edge(fine_rule.low))&(ratio<=fine.edge(fine_rule.high))}
    effects={};closest={}
    strict=(native<2)&(v==2)
    harm=((native==2)&(v<2))|((native>0)&(v==0))
    linear=a[(a["cell"]//2==0)&strict]
    for j,fam in enumerate(design.FAMILIES):
        family=a["cell"]//2==j
        if j: closest[fam]=nearest(linear,a[family&harm])
        effects[fam]={}
        for label,mask in selections.items():
            n=native[family&mask];other=v[family&mask]
            effects[fam][label]=dict(eligible=len(n),strict_saved=int(np.sum((n<2)&(other==2))),
                strict_lost=int(np.sum((n==2)&(other<2))),coarse_saved=int(np.sum((n==0)&(other>0))),
                coarse_lost=int(np.sum((n>0)&(other==0))))
    assert WTYPE.itemsize==WITNESS.size
    rows=np.fromfile(folder/(panel+".witness"),dtype=WTYPE)
    c=rows["code"]
    use=(rows["cell"]//2==0)&((c&3)<2)&(((c>>2)&3)==2)
    w=rows["v"][use]
    assert len(w)==len(linear)
    assert np.array_equal(rows["center"][use],linear["center"]) and np.array_equal(w[:,16],linear["ratio"])
    near_y,far_y=w[:,7],w[:,9]
    near_key,far_key=float_order(near_y),float_order(far_y)
    ulps=np.maximum(near_key,far_key)-np.minimum(near_key,far_key)
    intervals, multiplicity = np.unique(w[:,6:10], axis=0, return_counts=True)
    background_matches = sum(int(count) for (x0,y0,x1,y1),count in zip(intervals,multiplicity)
                             if y0 == 1.-math.exp(-x0*x0) and y1 == 1.-math.exp(-x1*x1))
    witnesses=dict(count=len(w),right=int(np.sum(w[:,8]>w[:,6])),outward_rise=int(np.sum(far_y>near_y)),
        distinct_paid_intervals=len(intervals),most_common_paid_interval=intervals[multiplicity.argmax()].tolist() if len(w) else None,
        matches_background_at_both_points=background_matches,
        observed_height_difference=quantiles(far_y-near_y),representable_float_steps=quantiles(ulps),
        measured_ratio=quantiles(w[:,16]),raw_coordinate_ratio=quantiles(w[:,17]),
        discrepancy_between_calculations=quantiles(np.abs(w[:,16]-w[:,17])))
    line_coordinates={tuple(wing) for wing in intervals.tolist()}
    harmful={}
    lost=((c&3)>=2)&(((c>>2)&3)<2) | (((c&3)>0)&(((c>>2)&3)==0))
    for j,fam in enumerate(design.FAMILIES[1:],1):
        samples=rows[(rows["cell"]//2==j)&lost]
        selected=samples[(samples["v"][:,16]>fine.edge(fine_rule.low))&(samples["v"][:,16]<=fine.edge(fine_rule.high))]
        candidates=selected["v"]
        same=np.array([tuple(x) in line_coordinates for x in candidates[:,6:10]],dtype=bool)
        harmful[fam]=dict(damaging_cases=len(selected),same_measured_interval_as_linear=int(same.sum()),
            normalized_ratio=quantiles(candidates[:,16]),raw_coordinate_ratio=quantiles(candidates[:,17]),
            same_interval_case_ids=[int(x) for x in selected["center"][same]],
            raw_ratios_on_same_interval=candidates[same,17].tolist())
    return dict(effects=effects,closest_harm_to_helpful_slope=closest,strict_linear_witnesses=witnesses,
                damaging_fine_choices=harmful)


def plot(development,confirmation,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.975,bottom=.155,top=.81,wspace=.16,hspace=.64)
    colors=("#12665d","#a44229","#78549a")
    edges=np.linspace(6.48,6.76,113)
    rule=lock.RULES["fine"]
    largest_bin=0
    for row,(phase,folder) in enumerate((("Development",development),("Confirmation",confirmation))):
        for col,p in enumerate(design.PANELS):
            ax=axes[row,col];a=records.rows(folder/(p+".slopes"))
            n=a["code"]&3;v=(a["code"]>>2)&3;scaled=a["ratio"]*1e15
            good=(a["cell"]//2==0)&(n<2)&(v==2)
            harm=((n==2)&(v<2))|((n>0)&(v==0))
            ax.axvspan(fine.edge(rule.low)*1e15,fine.edge(rule.high)*1e15,color="#e6c45f",alpha=.32)
            hist,_=np.histogram(scaled[good],edges)
            largest_bin=max(largest_bin,int(hist.max()))
            ax.stairs(hist,edges,fill=True,color=colors[0],alpha=.85)
            for fam,offset in ((1,-.09),(2,-.18)):
                s=scaled[(a["cell"]//2==fam)&harm]
                in_view=s[(s>=edges[0])&(s<=edges[-1])]
                ax.plot(in_view,np.full(len(in_view),offset),ls="none",marker="|",ms=9,
                        color=colors[fam],alpha=.75,transform=ax.get_xaxis_transform(),clip_on=False)
            ax.set_title(f"{phase} {chr(65+col)}  ·  {int(good.sum()):,} strict V opportunities",loc="left",fontsize=11)
            ax.set(xlim=(edges[0],edges[-1]))
            ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",color="#e2e8e7",lw=.55);ax.set_axisbelow(True)
            ax.tick_params(axis="x",pad=23,labelbottom=True)
            if col==0:ax.set_ylabel("Straight-V cases per bin")
    axes[0,0].set_ylim(0,max(1,largest_bin)*1.08)
    fig.supxlabel("Outward long-side slope / steepest inner slope   (× 10⁻¹⁵)",y=.025,fontsize=11)
    fig.suptitle("The small rise beyond the long shoulder",y=.975,fontweight="bold",fontsize=17)
    handles=[Patch(color=colors[0],label="Straight V reaches 0.001"),Patch(color="#ead69a",label="Frozen slope window"),
             Line2D([],[],ls="",marker="|",ms=10,color=colors[1],label="Quadratic loses a hit"),
             Line2D([],[],ls="",marker="|",ms=10,color=colors[2],label="Ripple loses a hit")]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.92),ncol=4,frameon=False,fontsize=9)
    fig.savefig(dest,dpi=155,facecolor="white",metadata={"Software":"spiral-opt"});plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--development",type=Path);p.add_argument("--figure",type=Path)
    args=p.parse_args()
    write_json(args.output,{panel:diagnostics(args.data,panel) for panel in design.PANELS})
    if args.figure:plot(args.development,args.data,args.figure)
