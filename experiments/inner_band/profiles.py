"""Describe the five paid points in every band case and plot representative development examples."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import write_json
from experiments.inner_band import design,lock
from experiments.inner_band.overlay import decode_row
from experiments.inner_band.training import rows


def check_inner_fraction(records):
    observed = records[records["shape"][:, -1] >= 0.]
    x = observed["points"][:, :, 0]
    y = observed["points"][:, :, 1]
    left = (y[:, 1] - y[:, 2]) / (x[:, 2] - x[:, 1])
    right = (y[:, 3] - y[:, 2]) / (x[:, 3] - x[:, 2])
    slope = np.maximum(left, right)
    rise = slope * (x[:, 3] - x[:, 1])
    shoulder = ((y[:, 0] - y[:, 2]) + (y[:, 4] - y[:, 2])) * .5
    depth = shoulder + slope * np.abs(observed["v_x"] - x[:, 2])
    fraction = rise / (rise + depth)
    saved = observed["shape"][:, -1]
    error = float(np.max(np.abs(fraction - saved), initial=0.))
    low, high = lock.INNER[0].bounds()
    assert error <= 32 * np.finfo(float).eps
    assert np.array_equal((low <= fraction) & (fraction < high), (low <= saved) & (saved < high))
    return dict(checked=len(observed), missing=len(records)-len(observed), max_absolute_error=error)


def summary(data):
    result={}
    for panel in design.PANELS:
        a=rows(data/(panel+".features"));pp=a["native_gap"];vv=a["v_gap"]
        inner=(a["shape"][:,-1]>=lock.INNER[0].low/2048)&(a["shape"][:,-1]<lock.INNER[0].high/2048)
        border=(a["span"]-6.5)/.5
        outer=(border>=lock.EXTERIOR[0].low/2048)&(border<lock.EXTERIOR[0].high/2048)
        strict=(pp>.001)&(vv<=.001);harm=((pp<=.001)&(vv>.001))|((pp<=.01)&(vv>.01))
        groups={}
        for i,f in enumerate(design.FAMILIES):
            domain=a["cell"]//2==i
            for key,mask in (("all",domain),("strict_gain_for_v",domain&strict),("either_loss_for_v",domain&harm)):
                x=a[mask];act=inner[mask];ext=outer[mask]
                def span(v):
                    return [float(v.min()),float(np.median(v)),float(v.max())] if len(v) else None
                groups[f+"/"+key]=dict(cases=len(x),inner_fraction_min_median_max=span(x["shape"][:,-1]),
                    exterior_span_min_median_max=span(x["span"]),both=int(np.count_nonzero(act&ext)),
                    inner_only=int(np.count_nonzero(act&~ext)),exterior_only=int(np.count_nonzero(~act&ext)),
                    neither=int(np.count_nonzero(~act&~ext)))
        linear=a["cell"]//2==0;ripple=a["cell"]//2==2
        examples={}
        for key,m in (("linear_inner_rescue",linear&strict&inner),("linear_exterior_only",linear&strict&outer&~inner),
                    ("ripple_parent_strict_wins",ripple&(pp<=.001)&(vv>.001)&~inner&~outer),
                    ("ripple_inner_loss",ripple&harm&inner),("ripple_exterior_loss",ripple&harm&outer)):
            ids=np.flatnonzero(m)
            if len(ids):examples[key]=decode_row(a[ids[0]].tobytes())
        result[panel]=dict(groups=groups,first_examples=examples,inner_formula_audit=check_inner_fraction(a))
    return result


def plot(development,report,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    fig=plt.figure(figsize=(10.3,7.6),layout="constrained")
    grid=fig.add_gridspec(2,2,height_ratios=(1.,1.22))
    colors=("#12665d","#a94d2b")
    examples=report["confirm-a"]["first_examples"]
    for i,(name,title) in enumerate((("linear_inner_rescue","Straight V"),("ripple_parent_strict_wins","Ripple decoy"))):
        ax=fig.add_subplot(grid[0,i]);r=examples[name];a=np.array(r["points"])
        x=(a[:,0]-a[2,0])/(a[3,0]-a[1,0]);y=(a[:,1]-a[2,1])/(.5*(a[0,1]+a[4,1])-a[2,1])
        apex=(r["v"]-a[2,0])/(a[3,0]-a[1,0]);m=max(y[1]/-x[1],y[3]/x[3])
        xx=np.sort(np.r_[np.linspace(min(x),max(x),250),apex])
        pred=np.minimum(np.where(xx<0,y[0],y[4]),m*(np.abs(xx-apex)-abs(apex)))
        ax.plot(xx,pred,ls="--",lw=1.5,color="#586a75",label="Fitted, capped V")
        ax.scatter(x,y,s=47,color=colors[i],edgecolor="white",linewidth=.7,zorder=3,label="Five paid observations")
        ax.scatter([apex],[-m*abs(apex)],marker="x",c="#252f31",s=45,zorder=4)
        ax.set_title(f"{title} · center {r['center']:,}",loc="left",fontweight="bold",fontsize=12)
        ax.set_xlabel("Position relative to best / inner bracket width")
        ax.set_ylabel("Height above best / shoulder rise")
        ax.text(.965,.105,f"Inner fraction  {r['shape'][-1]:.3f}",transform=ax.transAxes,ha="right",fontsize=10,color=colors[i],
                bbox=dict(facecolor="white",edgecolor="none",alpha=.85,pad=2))
        ax.xaxis.set_major_locator(MaxNLocator(7))
    ax=fig.add_subplot(grid[1,:])
    for panel in design.PANELS:
        a=rows(development/(panel+".features"));p,v=a["native_gap"],a["v_gap"]
        straight=(a["cell"]//2==0)&(p>.001)&(v<=.001)
        harm=(a["cell"]//2==2)&(((p<=.001)&(v>.001))|((p<=.01)&(v>.01)))
        for mask,color,alpha,size in ((straight,colors[0],.28,7),(harm,colors[1],.75,16)):
            ax.scatter(a["span"][mask],a["shape"][mask,-1],s=size,c=color,alpha=alpha,lw=0)
    ax.axhspan(.53125,.59375,color="#e8c756",alpha=.27,zorder=0)
    lo,hi=lock.EXTERIOR[0].bounds()
    ax.axvspan(6.5+.5*lo,6.5+.5*hi,color="#749ebf",alpha=.5,zorder=0)
    ax.set(xlabel="Short exterior span / its fitted V half-width",ylabel="Inner rise fraction",
           xlim=(6.485,7.015),ylim=(.421,.602))
    ax.set_title("Development A and B · cases where the final point changes success",loc="left",fontsize=12,fontweight="bold")
    ax.legend(handles=[Line2D([],[],ls="",marker="o",color=colors[0],label="Straight V reaches 0.001"),
             Line2D([],[],ls="",marker="o",color=colors[1],label="Ripple loses an earlier hit"),
             Patch(fc="#efe1a4",label="Selected inner window"),Patch(fc="#9db7cb",label="Selected exterior window")],
             loc="upper left",framealpha=.95,fontsize=8,ncol=2)
    for panel in fig.axes:
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="y",lw=.6,color="#dfe4e5");panel.set_axisbelow(True)
    fig.axes[0].legend(loc="center right",frameon=False,fontsize=8)
    fig.suptitle("Inside the valley at 256 evaluations",fontweight="bold",fontsize=16)
    fig.savefig(out,dpi=155,facecolor="white",metadata={"Software":"spiral-opt"})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--figure",type=Path)
    a=p.parse_args();record=summary(a.data);write_json(a.output,record)
    if a.figure:plot(a.data,record,a.figure)
