"""Independent recount of dense endpoints, sparse additions, paired confidence and gate decisions."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.valley_scale import data, design

Z=NormalDist().inv_cdf(.995)
MAJOR=("selected","anchor","shoulder","integrated")

def masks(folder,panel,rows):
    path=Path(__file__).with_name("results")
    load=lambda name:json.loads((path/(name+".json")).read_text())
    s,ac,wc=(load(n) for n in ("selection","anchor-selection","shoulder-selection"))
    first=s["frozen_order"][s["primary"]]
    # The actual three historical selections have dedicated independent predicates.
    assert first["kind"]=="basin" and ac["estimators"]==["log"]
    support,j,edge=wc["rule"]
    primary=(rows["data"][:,4]!=-9.) & (np.abs(rows["data"][:,4]-s["calibration"]["basin"])<=first["limits"][0])
    anchor=np.fromfile(folder/(panel+".anchors"),dtype="<f8").reshape(len(rows),5)[:,2]<=ac["threshold"]
    wings=np.fromfile(folder/(panel+".wings"),dtype="<f8").reshape(len(rows),12)
    bound=np.minimum(wings[:,j],wings[:,6+j]) if support=="one" else np.maximum(wings[:,j],wings[:,6+j])
    wing=bound<=edge
    return {"selected":primary,"anchor":anchor,"shoulder":wing,"integrated":primary|(wc["integrate"]&wing)}


def audit(folder,panel):
    report=json.loads((folder/(panel+"-extended.json")).read_text())
    n=report["centers"];cells=design.panel_cells(panel);ns=len(cells)
    a=np.fromfile(folder/(panel+".features"),dtype=data.DTYPE)
    choice=masks(folder,panel,a)
    groups=n//64;stride=128*ns+32
    mm=np.memmap(folder/(panel+".ledger"),dtype="u1",mode="r",shape=(groups,stride))
    totals=np.zeros((ns,2,5),dtype="i8")
    distinct=0
    for start in range(0,groups,512):
        pair=mm[start:start+512,:-32].reshape(-1,ns,2)
        co,fl=pair[:,:,0],pair[:,:,1]
        nv=co%4;v=(co//4)%4
        base=np.where(fl%2==1,v,nv)
        curve=np.where(co&32,v,nv)
        distinct+=int(np.count_nonzero(co&16))
        for idx,k in enumerate((2,1)):
            for col,mask in enumerate((base>=k,nv>=k,v>=k,(curve>=k)&(base<k),((fl&2)>0)&(nv<k)&(v>=k))):
                totals[:,idx,col]+=mask.sum(axis=0)
    assert n*ns*256+distinct==report["shared_physical_calls"]
    nv=a["code"]%4;v=(a["code"]//4)%4
    proved=0
    phase_gates={}
    for block,br in report["blocks"].items():
        by_mode={m:True for m in MAJOR}
        for f,family in enumerate(design.FAMILIES):
            fam=br["families"][family]
            if block.startswith(("shoulder","deformed")): tick,depth=1,.25
            else: tick=int(block.split("known")[-1] if block.startswith("known") else block[3:]);depth=.4
            allslots=[j for j,(p,i,_,d) in enumerate(cells) if (p,i,d)==(tick,f,depth)]
            for slots,expected in [(allslots,fam)]+[([j],fam["widths"][str(cells[j][2])]) for j in allslots]:
                which=np.isin(a["slot"],slots);scale=len(slots)
                assert expected["eligible"]==int(which.sum()) and expected["cases"]==n*scale
                for idx,(level,k) in enumerate((("strict",2),("coarse",1))):
                    group=expected[level]
                    assert totals[slots,idx].sum(axis=0).tolist()==[group[t] for t in
                        ("parent_hits","native_hits","v_hits","curvature_residual","actionable")]
                    for mode in MAJOR:
                        pick=which&choice[mode]
                        good=pick&(nv<k)&(v>=k);bad=pick&(nv>=k)&(v<k)
                        gain=int(good.sum());loss=int(bad.sum());net=gain-loss
                        changes=Counter(map(int,a["center"][good]));changes.subtract(map(int,a["center"][bad]))
                        sq=sum(d*d for d in changes.values())
                        result=group["policies"][mode]
                        assert [gain,loss,sq,int(pick.sum()),group["parent_hits"]+net]==[result[t] for t in
                            ("saved","lost","center_squares","additional_V","hits")]
                        mean=net/(n*scale)
                        half=Z*math.sqrt(max(0.,(sq-net*net/n)/(n-1))/n)/scale
                        assert math.isclose(result["ci99"][0],mean-half,rel_tol=1e-10,abs_tol=1e-18)
                        assert math.isclose(result["ci99"][1],mean+half,rel_tol=1e-10,abs_tol=1e-18)
                        if len(slots)==len(allslots):
                            by_mode[mode] &= loss==0
                            if f==0 and k==2:
                                by_mode[mode] &= group["actionable"]>0 and gain>=.9*group["actionable"] and mean-half>0
                        proved+=1
        for m in MAJOR:assert bool(by_mode[m])==br["gates"][m]["passed"]
        phase_gates[block]={m:bool(v) for m,v in by_mode.items()}
    write_json(folder/(panel+"-audit.json"),dict(centers=n,cases=n*ns,eligible=len(a),verified_policy_threshold_groups=proved,
        independent_phase_gates=phase_gates,full_shared_physical_calls=n*ns*256+distinct,source_scores_sha256=sha(folder/(panel+"-extended.json"))))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("panel")
    args=p.parse_args();audit(args.folder,args.panel)
