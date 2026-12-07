"""Score the publicly fixed policies at both tolerances and the position diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.affine_finish.common import sha,write_json
from experiments.flank_gate.study import estimate
from experiments.background_crossing import HERE,data,design

LEVELS=(("coarse",1),("strict",2),("ultra",3))


def fixed():
    d=json.loads((HERE/"results/guard-selection.json").read_text())
    return {"parent":0,"candidate":d["candidate"],"diagnostic":d["diagnostic"],"matched_old_v":d["matched_old_v"],
            "best_old_v":d["best_old_v"],"midpoint":d["best_midpoint"],"unguarded":4,"unguarded_old_v":6}


def populations():
    out={"primary":list(design.PRIMARY)}
    for w in design.WIDTHS:
        out[str(w)]=[s for s in design.PRIMARY if design.CELLS[s][2]==w]
    for j,name in enumerate(design.REGIMES):
        out[name]=[s for s,(t,f,w,v) in enumerate(design.CELLS) if f==0 and v==j]
    return out


def tally(rows,cat,use):
    slot=rows["slot"];pc=rows["parent"]
    count=lambda mask:np.bincount(slot[mask],minlength=len(design.CELLS))
    result={"switches":count(use)}
    for name,k in LEVELS:
        result[name+"_saved"]=count((pc<k)&(cat>=k))
        result[name+"_lost"]=count((pc>=k)&(cat<k))
    witness=(pc<2)&(rows["vertex"]>=2)
    result["recovered"]=count(witness&(cat>=2))
    result["witness_ultra"]=count(witness&(cat>=3))
    return [{k:int(v[s]) for k,v in result.items()} for s in range(len(design.CELLS))]


def block(rows,cat,totals,slots,n):
    mask=np.isin(rows["slot"],slots)
    q=rows[mask];c=cat[mask];pc=q["parent"]
    out=dict(slots=slots,cases=n*len(slots),residual=int(totals[slots,3].sum()),
             recovered=int(((pc<2)&(q["vertex"]>=2)&(c>=2)).sum()),
             witness_ultra=int(((pc<2)&(q["vertex"]>=2)&(c>=3)).sum()))
    for name,k in LEVELS:
        d=(c>=k).astype("i2")-(pc>=k).astype("i2");idx=d!=0
        squares=0
        if idx.any():
            _,first=np.unique(q["center"][idx],return_index=True)
            by=np.add.reduceat(d[idx].astype("i8"),first)
            squares=int(by@by)
        saved=int((d>0).sum());lost=int((d<0).sum())
        hits=int(totals[slots,data.METRICS.index("parent_"+name)].sum())
        out[name]=dict(saved=saved,lost=lost,parent_hits=hits,hits=hits+saved-lost,center_squares=squares,
                       **estimate(saved-lost,squares,n,len(slots)))
    return out


def score(folder,panel,out):
    paths={ext:folder/(panel+"."+ext) for ext in ("groups","rows","guards")}
    groups=np.fromfile(paths["groups"],dtype=data.GROUP)
    rows=data.read(paths["rows"],len(design.CELLS));g=data.guard_values(paths["guards"],rows)
    n=len(groups)*design.GROUP
    raw=groups["counts"].astype("i8");totals=raw.sum(axis=0)
    assert len(groups) and np.all(raw[:,:,:6]<=design.GROUP)
    assert np.array_equal(np.bincount(rows["slot"],minlength=len(design.CELLS)),totals[:,4])
    assert not len(rows) or rows["center"][-1]<n
    rules=fixed();targets=populations();records={}
    for idx in set(rules.values()):
        cat,use=data.choose_id(rows,g,idx)
        cells=tally(rows,cat,use)
        blocks={k:block(rows,cat,totals,s,n) for k,s in targets.items()}
        pri=blocks["primary"]
        test=dict(protected=all(c["strict_lost"]==c["coarse_lost"]==0 for c in cells),
                  recovers_90=pri["residual"]>0 and 10*pri["recovered"]>=9*pri["residual"],
                  positive_nominal_ci=pri["strict"]["ci99"][0]>0,
                  positive_preserved=blocks["ratio_preserved"]["strict"]["gain"]>0,
                  positive_amplitude=blocks["amplitude"]["strict"]["gain"]>0,
                  positive_depth=blocks["depth"]["strict"]["gain"]>0,
                  positive_independent=blocks["independent"]["strict"]["gain"]>0)
        records[str(idx)]=dict(per_slot=cells,blocks=blocks,gates=test,passed=all(test.values()))
    candidate,_=data.choose_id(rows,g,rules["diagnostic"])
    old,_=data.choose_id(rows,g,rules["matched_old_v"])
    position={}
    for k,slots in targets.items():
        mask=np.isin(rows["slot"],slots)
        position[k]={name:dict(gained=int((mask&(old<goal)&(candidate>=goal)).sum()),
                               lost=int((mask&(old>=goal)&(candidate<goal)).sum())) for name,goal in LEVELS}
    checkpoints=[]
    for quarter in range(1,5):
        upto=len(groups)*quarter//4
        if not upto: continue
        end=upto*design.GROUP;keep=rows["center"]<end
        b=block(rows[keep],candidate[keep],raw[:upto].sum(axis=0),targets["primary"],end)
        checkpoints.append(dict(centers=end,recovered=b["recovered"],residual=b["residual"],strict=b["strict"]))
    report=dict(panel=panel,centers=n,cases=n*len(design.CELLS),budget=256,rules=rules,branches=records,
                position_vs_same_gate_v=position,checkpoints=checkpoints,eligible_rows=len(rows),
                shared_physical_calls=n*len(design.CELLS)*256+int(totals[:,5:].sum()),
                extra_crossing_calls=int(totals[:,6].sum()),group_count=len(groups),
                streams_sha256={k:sha(v) for k,v in paths.items()},
                ordered_groups_sha256=hashlib.sha256(groups["hash"].tobytes()).hexdigest(),
                base_by_slot=[dict(zip(data.METRICS,map(int,row))) for row in totals],
                selection_sha256=sha(HERE/"results/guard-selection.json"))
    write_json(out/(panel+".json"),report)
    print(panel,n,records[str(rules["diagnostic"])]["gates"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("panel");p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);score(a.folder,a.panel,a.out)
