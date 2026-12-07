"""Describe which paid intervals and inner slopes account for the linear opportunity at each phase."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import write_json
from experiments.phase_slope import analysis,design

def summarize(folder,panel):
    all_rows=analysis.rows(folder/(panel+".slopes"))
    parent=Path(__file__).resolve().parents[1]/"long_slope/results/fresh-details.json"
    old=json.loads(parent.read_text())["confirm-a"]["strict_linear_witnesses"]["most_common_paid_interval"]
    out={}
    for pi,tick in enumerate(design.PHASE_TICKS):
        s=all_rows[all_rows["phase"]==pi]
        native=s["code"]&3;v=(s["code"]>>2)&3
        linear=s[(s["cell"]//2==0)&(native<2)&(v==2)]
        wings,inverse,counts=np.unique(analysis.keyview(linear),return_inverse=True,return_counts=True)
        g=linear["g"]
        inner=np.maximum((g[:,3]-g[:,5])/(g[:,4]-g[:,2]),(g[:,7]-g[:,5])/(g[:,6]-g[:,4]))
        outer=(g[:,11]-g[:,9])/np.abs(g[:,10]-g[:,8])
        assert np.array_equal(outer/inner,g[:,1])
        dominant=[]
        for j in np.argsort(-counts,kind="stable")[:12]:
            select=inverse==j;interval=np.frombuffer(wings[j].tobytes(),dtype="<f8").tolist()
            x0,y0,x1,y1=interval
            dominant.append(dict(cases=int(counts[j]),observations=interval,
                agrees_with_common_background=(y0==1.-math.exp(-x0*x0) and y1==1.-math.exp(-x1*x1)),
                outer_slope=float(outer[select][0]),inner_slope=analysis.distribution(inner[select]),
                raw_ratios=analysis.distribution(g[select,1])))
        out[str(tick)]=dict(eligible_strict_linear_opportunities=len(linear),distinct_exterior_intervals=len(wings),
            matches_original_two_points=int(np.sum(np.all(g[:,8:12]==np.asarray(old),axis=1))),
            raw_inside_original_interval=int(np.sum((g[:,1]>=design.RAW_LOW)&(g[:,1]<=design.RAW_HIGH))),
            raw_inner_slope=analysis.distribution(inner),outer_slope=analysis.distribution(outer),
            most_frequent_intervals=dominant)
    write_json(folder/(panel+"-geometry.json"),out)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    a=p.parse_args();summarize(a.data,a.panel)
