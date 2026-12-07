"""Score each fixed branch on every slot, with paired intervals clustered at the center."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.affine_finish.common import sha,write_json
from experiments.flank_gate.study import estimate
from experiments.flank_reopen import audit,data,design

HERE=Path(__file__).resolve().parent
LEVELS=(("strict",2),("coarse",1))
WIDTHS=design.previous.WIDTHS[2:]
TICKS=design.previous.NEW_TICKS


def comparisons():
    primary=list(design.PRIMARY)
    out={"primary":primary}
    for w in WIDTHS:
        out[f"width-{w}"]=[s for s in primary if design.CELLS[s][2]==w]
    for p in TICKS:
        out[f"grid-{p}"]=[s for s in primary if design.CELLS[s][0]==p]
    for p in TICKS:
        for w in WIDTHS:
            out[f"cell-{p}-{w}"]=[s for s in primary if design.CELLS[s][:3]==(p,0,w)]
    out["shallow"]=[s for s,(_,f,_,d,alt) in enumerate(design.CELLS) if f==0 and d==.25 and not alt]
    out["deformed"]=[s for s,(_,f,_,_,alt) in enumerate(design.CELLS) if f==0 and alt]
    out["known"]=[s for s,(p,f,_,_,_) in enumerate(design.CELLS) if f==0 and p==2]
    return out


def block(rows,totals,slots,n):
    out=dict(slots=slots,cases=n*len(slots))
    part=rows[np.isin(rows["slot"],slots)]
    nv=part["code"]&3; v=(part["code"]>>2)&3
    for name,k in LEVELS:
        delta=(v>=k).astype("i2")-(nv>=k).astype("i2")
        nonzero=delta!=0
        squares=0
        if nonzero.any():
            _,starts=np.unique(part["center"][nonzero],return_index=True)
            by_center=np.add.reduceat(delta[nonzero].astype("i8"),starts)
            squares=int(by_center@by_center)
        gained=int((delta>0).sum());lost=int((delta<0).sum())
        baseline=int(totals[slots,data.METRICS.index("parent_"+name)].sum())
        residual=int(totals[slots,data.METRICS.index("curvature_residual_"+name)].sum())
        out[name]=dict(saved=gained,lost=lost,parent_hits=baseline,hits=baseline+gained-lost,
             residual=residual,center_squares=squares,**estimate(gained-lost,squares,n,len(slots)))
    return out


def score(folder,panel,out):
    lock=json.loads((HERE/"results/selection.json").read_text())
    rules={"parent":0,"selected":lock["winner"],**lock["champions"],"open_all":15}
    paths={e:folder/(panel+"."+e) for e in ("groups","rows","geometry")}
    groups=np.fromfile(paths["groups"],dtype=data.GROUP)
    r=data.read_rows(paths["rows"])
    diag=np.fromfile(paths["geometry"],dtype=data.GEOM)
    different=r[(r["code"]&3)!=((r["code"]>>2)&3)]
    for field in ("center","slot","code","status","pad"):
        assert np.array_equal(diag[field],different[field])
    assert np.isfinite(diag["spans"]).all()
    n=len(groups)*design.GROUP
    assert groups.size and n%4==0 and (not len(r) or r["center"][-1]<n)
    assert groups["totals"].max()<=design.GROUP
    raw=groups["totals"].astype("i8")
    totals=raw.sum(axis=0)
    assert np.array_equal(np.bincount(r["slot"],minlength=60),totals[:,7])
    masks,hist=data.histogram(r)
    targets=comparisons()
    result={}
    for key,idx in rules.items():
        rule=design.RULES[idx]
        cells=data.policy_counts(rule,masks,hist)
        records=[{k:int(values[s]) for k,values in cells.items()} for s in range(60)]
        part=different[data.choose(rule,different)]
        blocks={k:block(part,totals,slots,n) for k,slots in targets.items()}
        protected=all(v["strict_lost"]==0 and v["coarse_lost"]==0 for v in records)
        by_width=[blocks[f"width-{w}"]["strict"] for w in WIDTHS]
        gates=dict(protected=protected,each_width_90=all(v["residual"] and 10*v["saved"]>=9*v["residual"] for v in by_width),
              positive_ci_each_width=all(v["ci99"][0]>0 for v in by_width),
              positive_each_cell=all(blocks[f"cell-{p}-{w}"]["strict"]["gain"]>0 for p in TICKS for w in WIDTHS),
              positive_both_controls=all(blocks[k]["strict"]["gain"]>0 for k in ("shallow","deformed")))
        result[key]=dict(per_slot=records,blocks=blocks,gates=gates,passed=all(gates.values()))
    checkpoints=[]
    selected=different[data.choose(design.RULES[lock["winner"]],different)]
    for quarter in range(1,5):
        stop=len(groups)*quarter//4;end=stop*design.GROUP
        if not end: continue
        subtotal=raw[:stop].sum(axis=0)
        part=selected[selected["center"]<end]
        checkpoints.append(dict(centers=end,widths={str(w):block(part,subtotal,targets[f"width-{w}"],end)["strict"] for w in WIDTHS}))
    output=dict(panel=panel,centers=n,cases=n*60,budget=256,rules=rules,
         shared_physical_calls=n*60*256+int(totals[:,0].sum()),group_count=len(groups),
         selection_sha256=sha(HERE/"results/selection.json"),streams_sha256={k:sha(p) for k,p in paths.items()},
         ordered_groups_sha256=hashlib.sha256(groups["digest"].tobytes()).hexdigest(),
         sparse_rows=len(r),discordant_rows=len(diag),base_by_slot=[{k:int(x) for k,x in zip(data.METRICS,row)} for row in totals],
         checkpoints=checkpoints,branches=result)
    write_json(out/(panel+".json"),output)
    independent=audit.check_fresh(folder,panel,output)
    write_json(out/(panel+"-audit.json"),dict(**independent,score_sha256=sha(out/(panel+".json"))))
    print(panel,n,result["selected"]["passed"],result["selected"]["blocks"]["primary"]["strict"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("panel");p.add_argument("out",type=Path)
    o=p.parse_args();o.out.mkdir(parents=True,exist_ok=True);score(o.folder,o.panel,o.out)
