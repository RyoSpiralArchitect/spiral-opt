"""Convert exact paired counters and center-level squared changes into a fixed-panel report."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.flank_gate.study import estimate
from experiments.measured_v import HERE, data, design

ROLES=("prefix254","natural255","conditional255","parent","old_v","anchor604","return","alternative","diagnostic")
PAIRS=(("diagnostic","parent"),("return","parent"),("diagnostic","return"),("diagnostic","anchor604"),
       ("alternative","parent"),("conditional255","natural255"),("diagnostic","conditional255"))
EXTRAS=("reserved","corrected","residual","reserved_residual","recovered","witness_ultra")
COLS=len(ROLES)*4+len(PAIRS)*16+len(EXTRAS)


def unpack(raw):
    vals=np.frombuffer(raw,dtype="<u8")
    hist=vals[:data.SLOTS*COLS].reshape(data.SLOTS,COLS)
    off=data.SLOTS*COLS
    squares=vals[off:off+7*2*3].reshape(7,2,3)
    return hist,squares,vals[off+42:].reshape(4,5)


def summarize(hist, nslots,n, square=None):
    pos=0
    pop=n*nslots
    values={};comparison={}
    for role in ROLES:
        group=hist[pos:pos+4];pos+=4
        assert sum(map(int,group))==pop
        values[role]={name:int(group[level:].sum()) for name,level in data.LEVELS}
    for k,(new,base) in enumerate(PAIRS):
        box=hist[pos:pos+16].reshape(4,4);pos+=16
        assert int(box.sum())==pop
        key=new+"_vs_"+base
        table=comparison[key]={}
        for j,(name,threshold) in enumerate(data.LEVELS):
            gain=int(box[threshold:,:threshold].sum());loss=int(box[:threshold,threshold:].sum())
            net=gain-loss
            assert values[new][name]-values[base][name]==net
            table[name]=dict(gained=gain,lost=loss,net=net)
            if square is not None and k in (0,2):
                ss=int(square[int(k==2),j])
                table[name].update(center_squares=ss,**estimate(net,ss,n,nslots))
    counts=dict(zip(EXTRAS,map(int,hist[pos:])))
    return dict(cases=pop,hits=values,comparisons=comparison,**counts)


def report(folder,panel,counts,out):
    n=design.PANELS[panel][0]
    selection=json.loads((HERE/"results/selection.json").read_text())
    hist,squares,quarters=unpack(counts.read_bytes())
    gpath=folder/(panel+".groups");gr=np.fromfile(gpath,dtype=data.GROUP)
    assert len(gr)*design.GROUP==n
    by_slot=[summarize(row,1,n) for row in hist]
    pop=data.slots()
    blocks={name:summarize(hist[list(indices)].sum(axis=0),len(indices),n,squares[j]) for j,(name,indices) in enumerate(pop.items())}
    all_cases=summarize(hist.sum(axis=0),data.SLOTS,n)
    pri=blocks["primary"]
    comp=lambda name,other:blocks[name]["comparisons"]["diagnostic_vs_"+other]["strict"]
    trans=("amplitude","depth","independent")
    gates=dict(keeps_hits=all(all(s["comparisons"]["diagnostic_vs_parent"][l]["lost"]==0 for l in ("strict","coarse")) for s in by_slot),
               recovers_90=pri["residual"]>0 and 10*pri["recovered"]>=9*pri["residual"],
               positive_primary_ci=comp("primary","parent")["ci99"][0]>0,
               positive_primary_over_return=comp("primary","return")["net"]>0,
               positive_transfer_over_return=sum(comp(t,"return")["net"] for t in trans)>0)
    for t in (*trans,"ratio_preserved"): gates["positive_"+t]=comp(t,"parent")["net"]>0
    check=[]
    for i,(gain,lost,res,rec,sq) in enumerate(quarters.tolist(),1):
        cn=n*i//4
        check.append(dict(centers=cn,gained=gain,lost=lost,residual=res,recovered=rec,
                          **estimate(gain-lost,sq,cn,len(pop["primary"]))))
    assert check[-1]["gained"]==comp("primary","parent")["gained"] and check[-1]["recovered"]==pri["recovered"]
    group_calls={k:int(gr[k].sum()) for k in ("old_distinct","old_extra","probe_extra")}
    record=dict(panel=panel,centers=n,cases=n*data.SLOTS,budget=256,diagnostic=selection["diagnostic"],
                return_control=selection["return_control"],alternative=selection["alternative"],development_candidate=selection["candidate"],
                group_count=len(gr),stream_sha256={e:sha(folder/(panel+"."+e)) for e in ("codes","groups")},
                ordered_groups_sha256=hashlib.sha256(gr["digest"].tobytes()).hexdigest(),counter_sha256=sha(counts),
                selection_sha256=sha(HERE/"results/selection.json"),comparison_extra_calls=group_calls,
                shared_physical_calls=256*n*data.SLOTS+sum(group_calls.values()),all_cases=all_cases,
                blocks=blocks,per_slot=by_slot,checkpoints=check,gates=gates,confirmation_passed=all(gates.values()))
    write_json(out,record)
    print(panel,record["cases"],gates,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("panel");p.add_argument("counts",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();report(a.folder,a.panel,a.counts,a.out)
