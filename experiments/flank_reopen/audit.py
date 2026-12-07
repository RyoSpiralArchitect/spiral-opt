"""Independent recount of protected cases and center-paired gains."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from experiments.flank_reopen import design

ROOT=Path(__file__).with_name("results")
RECORD=struct.Struct("<IBBBBI")


def signatures(raw):
    keys=np.frombuffer(raw,dtype=[("center","<u4"),("tail","<u8")])["tail"]
    values,multiplicities=np.unique(keys,return_counts=True)
    return [(int(v)&255,(int(v)>>8)&255,(int(v)>>16)&255,int(v)>>32,int(n))
            for v,n in zip(values,multiplicities)]


def development(read_bytes,root=ROOT):
    lock=json.loads((root/"selection.json").read_text())
    result=json.loads((root/"development.json").read_text())
    panels=("confirm-a","confirm-b","challenge-a","challenge-b")
    tables=[]
    for panel in panels:
        name=panel+".rows"
        raw=read_bytes(name)
        assert hashlib.sha256(raw).hexdigest()==lock["input_sha256"][name]
        tables.append(signatures(raw))
    safe=[]
    for rec,rule in zip(result["candidates"],design.RULES):
        strict=Counter();losses=Counter();coarse=offers=0
        for panel,entries in zip(panels,tables):
            for slot,code,status,bits,count in entries:
                if status not in rule.statuses or not (bits>>rule.bit)&1: continue
                family=design.previous.FAMILIES[design.CELLS[slot][1]]
                native,vertex=code%4,(code//4)%4
                offers+=count
                if native<2 and vertex==2: strict[panel,slot]+=count
                if native==0 and vertex>=1 and family=="linear_well": coarse+=count
                if native==2 and vertex<2: losses[family,0]+=count
                if native>=1 and vertex==0: losses[family,1]+=count
        cells=[strict[p,s] for p in panels[:2] for s in design.PRIMARY]
        assert cells==rec["primary_saved"] and offers==rec["offers"] and coarse==rec["linear_coarse_all"]
        assert rec["losses"]=={f:[losses[f,0],losses[f,1]] for f in design.previous.FAMILIES}
        if not sum(losses.values()):
            safe.append((min(Fraction(x,y) for x,y in zip(cells,result["denominator"])),sum(cells),
                         coarse,-offers,-len(rule.statuses),-rec["id"]))
    winner=-max(safe)[-1] if max(safe)[1] else 0
    assert winner==lock["winner"] and len(result["candidates"])==len(design.RULES)
    return dict(compared_candidates=len(design.RULES),safe=len(safe),winner=winner,
                strict_recovered=result["candidates"][winner]["strict_total"],independent_integer_recount=True)


def check_fresh(folder,panel,report):
    rules={key:design.RULES[x] for key,x in report["rules"].items()}
    tallies={k:np.zeros((60,5),dtype="i8") for k in rules}
    blocks=report["branches"]["selected"]["blocks"]
    membership={s:[] for s in range(60)}
    for key,b in blocks.items():
        for s in b["slots"]: membership[s].append(key)
    squared=Counter();current=Counter();previous=None;closed=Counter()
    raw=(folder/(panel+".rows")).read_bytes()
    for center,slot,code,status,pad,bits in RECORD.iter_unpack(raw):
        assert pad==0 and status in design.STATUSES
        if center!=previous and current:
            for key,v in current.items(): squared[key]+=v*v
            current.clear()
        previous=center;closed[slot]+=1
        nv,v=code%4,(code//4)%4
        if nv==v: continue
        strict=int(v==2)-int(nv==2)
        coarse=int(v>=1)-int(nv>=1)
        for key,rule in rules.items():
            if status not in rule.statuses or not (bits>>rule.bit)&1: continue
            m=tallies[key][slot]
            if strict: m[1 if strict>0 else 2]+=1
            if coarse: m[3 if coarse>0 else 4]+=1
            if key=="selected":
                for k in membership[slot]:
                    current[k,"strict"]+=strict
                    current[k,"coarse"]+=coarse
    for key,v in current.items(): squared[key]+=v*v
    for slot,_,status,bits,n in signatures(raw):
        for k,rule in rules.items():
            if status in rule.statuses and (bits>>rule.bit)&1: tallies[k][slot,0]+=n
    for k,a in tallies.items():
        for slot,cell in enumerate(report["branches"][k]["per_slot"]):
            assert a[slot].tolist()==[cell[x] for x in ("offers","strict_saved","strict_lost","coarse_saved","coarse_lost")]
    for k,b in blocks.items():
        for level in ("strict","coarse"): assert squared[k,level]==b[level]["center_squares"]
    for s,row in enumerate(report["base_by_slot"]): assert closed[s]==row["closed"]
    return dict(panel=panel,counted_closed=sum(closed.values()),compared_policy_slots=len(rules)*60,
                verified_center_square_sums=2*len(blocks),independent_integer_recount=True)
