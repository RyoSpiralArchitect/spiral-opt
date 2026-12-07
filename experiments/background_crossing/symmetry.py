"""Describe the last-point height symmetry after evaluation, including paired interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
from experiments import valley_scale
from experiments.affine_finish.common import write_json
from experiments.background_crossing import data,design,geometry,run
from experiments.background_crossing.reference import measured
from experiments.three_valleys.prepare import PARAM


def case(job):
    center,slot,raw=job
    p=PARAM.unpack(raw);tick,f,w,regime=design.CELLS[slot]
    a,d=design.shape(p[0],regime)
    fun=design.objective(p,f,w,regime)
    opt,st=measured(run,"diagnostic",fun,tick/8)
    v,vt=measured(valley_scale.run,"v",fun,tick/8)
    assert st[:-16]==vt[:-16]
    decision=opt["decision"]
    incumbent,pt=measured(run,"parent",fun,tick/8)
    assert pt[:-16]==st[:-16]
    vx,vy=v["observations"][-1]
    points=dict(v["observations"][:-1]);xs=sorted(points);ys=[points[x] for x in xs]
    i=min(range(len(xs)),key=ys.__getitem__);b=xs[i];yb=ys[i]
    result=dict(center=center,slot=slot,regime=regime,actual_ratio=(1+d)/a,eligible=decision["eligible"],
                parent_hit=incumbent["fun"]+d<=.001,selected_hit=opt["fun"]+d<=.001,
                v_hit=v["fun"]+d<=.001,mid_error=None,bg_error=None,straddled=False)
    if i==0 or i+1==len(xs) or max(ys)==yb: return result
    amp,_=geometry.amplitudes(xs,ys,i)
    result["bg_error"]=abs(max(ys)-2*amp+d) if amp>0 else None
    offer=decision["previous"]["offer"]
    if vx==b or offer["vertex"]==offer["native"]: return result
    steep=max((ys[i-1]-yb)/(b-xs[i-1]),(ys[i+1]-yb)/(xs[i+1]-b))
    apex=yb-steep*abs(vx-b)
    result.update(mid_error=abs(.5*(apex+vy)+d),straddled=apex<=-d<=vy)
    return result


def summary(entries):
    def size(key):
        vals=[ex[key] for ex in entries if ex[key] is not None]
        return dict(count=len(vals),within_1e_12=sum(v<=1e-12 for v in vals),
                    min_median_max=[min(vals),median(vals),max(vals)] if vals else [])
    ratios=[e["actual_ratio"] for e in entries]
    return dict(cases=len(entries),ratio_range=[min(ratios),max(ratios)] if ratios else [],
                parent_hits=sum(e["parent_hit"] for e in entries),vertex_hits=sum(e["v_hit"] for e in entries),
                candidate_hits=sum(e["selected_hit"] for e in entries),straddled=sum(e["straddled"] for e in entries),
                midpoint=size("mid_error"),inferred_floor=size("bg_error"))


def inspect(work,folder,panel,workers):
    rows=data.read(folder/(panel+".rows"),54)
    witness=(rows["parent"]<2)&(rows["vertex"]>=2)
    target=rows[witness]
    populations={"primary":design.PRIMARY}
    for regime,name in enumerate(design.REGIMES):
        populations[name]=[s for s,(t,f,w,v) in enumerate(design.CELLS) if t==1 and f==0 and v==regime]
    samples={};popcounts={};requests=set()
    for name,slots in populations.items():
        cases=target[np.isin(target["slot"],slots)]
        popcounts[name]=len(cases)
        positions=range(len(cases)) if len(cases)<=256 else np.linspace(0,len(cases)-1,256,dtype=int)
        samples[name]=[(int(cases["center"][j]),int(cases["slot"][j])) for j in positions]
        requests.update(samples[name])
    # Keep the same nominal center/width when changing the landscape, including routing changes.
    paired={k:[] for k in design.REGIMES}
    for center,slot in samples["nominal"]:
        _,_,w,_=design.CELLS[slot]
        for v,name in enumerate(design.REGIMES):
            s=design.CELLS.index((1,0,w,v))
            paired[name].append((center,s));requests.add((center,s))
    jobs=[]
    with (work/(panel+".params")).open("rb") as src:
        for c,s in sorted(requests):
            src.seek(c*PARAM.size);jobs.append((c,s,src.read(PARAM.size)))
    with ProcessPoolExecutor(workers) as pool:
        results={(v["center"],v["slot"]):v for v in pool.map(case,jobs,chunksize=8)}
    groups={k:dict(eligible_old_v_residual=popcounts[k],**summary([results[x] for x in ls])) for k,ls in samples.items()}
    for k,z in groups.items():
        assert z["vertex_hits"]==z["cases"] and z["parent_hits"]==0
    out=dict(panel=panel,descriptive=True,unique_reruns=len(jobs),extra_callback_calls=3*256*len(jobs),
             sample="All affected old-V strict residuals up to 256 per population; otherwise 256 equally spaced ordered rows.",
             populations=groups,paired_from_nominal={k:summary([results[x] for x in ls]) for k,ls in paired.items()},
             examples={k:[results[x] for x in ls[:2]] for k,ls in samples.items()})
    write_json(work/(panel+"-symmetry.json"),out);print(panel,len(jobs),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path);p.add_argument("folder",type=Path)
    p.add_argument("panel");p.add_argument("--workers",type=int,default=2)
    o=p.parse_args();inspect(o.work,o.folder,o.panel,o.workers)
