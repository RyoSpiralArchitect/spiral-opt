"""Audit every development score, the ranking and sampled physical development receipts."""
from bisect import insort
from collections import Counter
import csv
from functools import lru_cache
import gzip
import hashlib
from itertools import combinations
import json
import math
import operator
import struct

from experiments import affine_finish, flank_gate, gate_correction
from experiments.affine_finish import common as c
from experiments.flank_gate import development as dev, solver

need=c.require
COLS=("strict_familiar","strict_even","strict_odd","strict_cusp_a","strict_cusp_b",
      "coarse_familiar","coarse_even","coarse_odd","coarse_affine_a","coarse_affine_b")


def audit_sample(cohort, block, recorded, events):
    """Independently execute both public branches and rebuild the development digest."""
    base=hashlib.sha256(solver.finish.canonical([cohort,block]))
    replayed=paid=extra=discordant=0
    domain="affine" if cohort.startswith("affine") else "familiar"
    for j,cell in enumerate(c.expected_cells(domain)):
        family,width,budget=cell
        f,bounds,minimum,scale=c.make_case(block,family,width)
        p=gate_correction.run_locked(f,bounds,budget,capture=True)
        v=affine_finish.run_locked(f,bounds,budget,capture=True)
        # The earlier correction exposes its physical stream through the charge callback.
        vs=v["observations"]; ps=vs[:-1]+[(v["decision"]["native"],f(v["decision"]["native"]))]
        raw=b"".join(struct.pack(">dd",*xy) for xy in ps)
        need(len(ps)==budget and hashlib.sha256(raw).hexdigest()==p["evaluations_sha256"],"development parent replay")
        pg=max(0.,(p["fun"]-minimum)/scale); vg=max(0.,(v["fun"]-minimum)/scale)
        diffs=tuple(int(vg<=t)-int(pg<=t) for t in (.01,.001))
        if not any(diffs) and cohort!="expanded": continue
        case=hashlib.sha256(b"spiral-opt/flank-gate/development/v1\0"+hashlib.sha256(raw).digest()+bytes.fromhex(p["trace_sha256"]))
        case.update(struct.pack(">dd",*vs[-1]))
        if any(diffs):
            key=block["id"],family,width,budget
            row=events[key]
            shape=solver.valley(dict(ps[:-1]),bounds,budget)
            values={k:getattr(shape,k) for k in solver.GEOMETRY}
            case.update(solver.finish.canonical(values))
            need(tuple(int(row[k]) for k in ("coarse","strict"))==diffs and all(float(row[k])==v for k,v in values.items())
                 and row["case_sha256"]==case.hexdigest(),"development features, hit or digest mismatch")
            discordant+=1
        base.update(bytes([j])+case.digest())
        replayed+=1; paid+=budget; extra+=vs[-1][0]!=ps[-1][0]
    need((replayed,paid,extra,discordant,base.hexdigest())==
         (*(int(recorded[k]) for k in ("replayed","parent_paid","extra_calls","discordant")),recorded["sha256"]),
         "development block receipt mismatch")


def read(root):
    all_rows=[]; result={}; summaries={}
    for cohort in dev.COHORTS:
        folder=root/cohort
        m=json.loads((folder/"summary.json").read_text())
        old=dev.source(cohort); archived=json.loads((old/"summary.json").read_text())
        need(m["sources"]==c.source_hashes(dev.SOURCES) and m["raw_input_sha256"]==archived["raw_sha256"] and
             c.sha(old/"blocks.json.gz")==m["blocks_input_sha256"]==archived["blocks_sha256"] and
             all(c.sha(folder/k)==v for k,v in m["files"].items()),"development sources differ")
        summaries[cohort]=c.sha(folder/"summary.json")
        with gzip.open(folder/"differences.csv.gz","rt",newline="") as f: rows=list(csv.DictReader(f))
        by_key={(int(r["block"]),r["family"],float(r["width"]),int(r["budget"])):r for r in rows}
        freqs=Counter(k[0] for k in by_key)
        need(len(rows)==len(by_key)==m["counts"]["discordant"] and all(r["cohort"]==cohort for r in rows),"wrong discrepancy list")
        n=dev.COUNTS[cohort]; samples={(n-1)*i//16 for i in range(17)}
        phenomena=set()
        for (i,f,_,_),r in by_key.items():
            key=(f,r["coarse"],r["strict"])
            if key not in phenomena: samples.add(i); phenomena.add(key)
        params=c.read_json_gz(old/"blocks.json.gz")[m["domain"]]
        sums=Counter()
        with gzip.open(folder/"blocks.csv.gz","rt",newline="") as f:
            reader=csv.DictReader(f)
            for i in range(n):
                r=next(reader)
                need(int(r["block"])==i and int(r["discordant"])==freqs[i] and len(bytes.fromhex(r["sha256"]))==32,
                     "development block sequence")
                for k in ("replayed","parent_paid","extra_calls","discordant"): sums[k]+=int(r[k])
                if i in samples: audit_sample(cohort,params[i],r,by_key)
            need(next(reader,None) is None,"surplus development block")
        for q in ("strict","coarse"):
            sums[q+"_v_only"]=sum(int(r[q])==1 for r in rows)
            sums[q+"_p_only"]=sum(int(r[q])==-1 for r in rows)
        sums["cases"]=16*n
        need(all(sums[k]==v for k,v in m["counts"].items()),"development totals differ")
        result[cohort]=dict(cases=sums["cases"],discordant=len(rows),replayed_cases=sums["replayed"],
                            parent_calls=sums["parent_paid"],extra_calls=sums["extra_calls"],replayed_blocks=sorted(samples))
        all_rows.extend(rows)
    return all_rows,result,summaries


def ranking_key(values,whole,n,name):
    strict=(2*values[0],*values[1:3]); cusp=tuple(100*values[i]-99*whole[i] for i in (3,4))
    coarse=(2*values[5],*values[6:8],values[8]-whole[8]+157,values[9]-whole[9]+157)
    deficits=tuple(-min(0,*terms) for terms in (cusp,strict,coarse))
    return (any(deficits),*deficits,-min(strict),-sum(strict),-min(cusp),-sum(cusp),
            -sum(coarse[:3]),-sum(values[8:]),n,name)


def masks(rows):
    comparisons={"ge":operator.ge,"le":operator.le}
    def pack(flags):
        data=bytearray((len(rows)+7)//8)
        for j,b in enumerate(flags):
            if b: data[j//8]|=1<<(j%8)
        return int.from_bytes(data,"little")
    columns={f:[float(r[f]) for r in rows] for f in solver.GEOMETRY}
    atoms={name:pack(comparisons[op](x,threshold) for x in columns[f]) for name,(f,op,threshold) in solver.ATOMS.items()}
    effects=[]
    for attr in COLS:
        q,group=attr.split("_",1)
        def includes(r):
            if group in ("even","odd"):
                return r["cohort"]=="expanded" and int(r["block"])%2==int(group=="odd")
            if group=="familiar": return r["cohort"]=="familiar"
            return r["cohort"]=="affine-"+group[-1] and (group.startswith("affine") or r["family"]=="cusp")
        vals=[int(r[q]) if includes(r) else 0 for r in rows]
        effects.append((pack(v==1 for v in vals),pack(v==-1 for v in vals)))
    @lru_cache(maxsize=65536)
    def total(bits):
        return tuple((bits&p).bit_count()-(bits&n).bit_count() for p,n in effects)
    return atoms,total


def training(root,selection):
    rows,cohorts,summaries=read(root)
    atoms,score=masks(rows)
    allmask=(1<<len(rows))-1
    meta=json.loads((selection/"selection.json").read_text())
    need(c.sha(selection/"selection.json")==flank_gate.SELECTION_SHA256 and meta["winner"]==flank_gate.LOCKED_RULE and
         c.sha(selection/"scores.csv.gz")==meta["scores_sha256"] and c.sha(selection/"top.csv.gz")==meta["top_sha256"]
         and meta["cohort_summaries"]==summaries,"selection receipts differ")
    primary={a for a,(k,op,v) in solver.ATOMS.items() if k in {"support","anywhere"} and op=="ge" and v>=.75}
    names=sorted(atoms)
    def groups():
        for a in names: yield (a,)
        for a,b in combinations(names,2):
            ak,ao,av=solver.ATOMS[a]; bk,bo,bv=solver.ATOMS[b]
            if ak!=bk or (ao,bo)==("ge","le") and av<bv: yield a,b
    def expected():
        yield "native",0,0
        yield "always-v",0,allmask
        for group in groups():
            mask=atoms[group[0]] if len(group)==1 else atoms[group[0]]&atoms[group[1]]
            tail="&".join(group)
            yield tail,len(group),mask
            for first in solver.PRIMARY:
                if first in group or (len(group)==1 and group[0] in primary and first>=group[0]): continue
                yield first+"|"+tail,1+len(group),mask|atoms[first]
    top=[]; eligible=count=0; whole=score(allmask)
    need(set(solver.PRIMARY)==primary and len(primary)==14 and len(names)==278,"grid axes differ")
    with gzip.open(selection/"scores.csv.gz","rt",newline="") as f:
        data=csv.reader(f); need(next(data)==["rule","tests",*COLS],"score columns")
        for (name,size,mask),raw in zip(expected(),data,strict=True):
            scorevec=score(mask)
            need(raw[0]==name and int(raw[1])==size and tuple(map(int,raw[2:]))==scorevec,"score mismatch")
            k=ranking_key(scorevec,whole,size,name)
            eligible+=not k[0]; count+=1
            if len(top)<100 or k<top[-1][0]:
                insort(top,(k,scorevec)); del top[100:]
    with gzip.open(selection/"top.csv.gz","rt",newline="") as f:
        data=csv.reader(f); next(data)
        for i,((k,v),r) in enumerate(zip(top,data,strict=True),1):
            need(r==list(map(str,(i,k[-1],k[-2],*v))),"winner ranking differs")
    need(count==meta["candidates"]==549413 and eligible==meta["eligible"] and list(top[0][1])==meta["selected_effects"] and
         list(whole)==meta["unconditional_effects"] and top[0][0][-1]==meta["winner"],"winner or feasible count differs")
    details={}
    for r in rows:
        if float(r["anywhere"])>=1-2**-16 or (float(r["across"])<=.75 and float(r["outer_strength"])<=.49): action="v"
        else: action="p"
        for group in (r["family"],"all"):
            entry=details.setdefault(r["cohort"]+"/"+group,Counter())
            for level in ("strict","coarse"):
                v=int(r[level])
                if v: entry[f"{level}_{'v' if v>0 else 'p'}_only_used_{action}"]+=1
    need(details==meta["breakdown"],"historic losses and recoveries differ")
    return dict(verified_rules=count,eligible=eligible,winner=meta["winner"],development_cases=sum(c["cases"] for c in cohorts.values()),
                discordant_cases=len(rows),cohorts=cohorts)
