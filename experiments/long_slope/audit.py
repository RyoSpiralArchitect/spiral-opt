"""Independently verify all commitments, role scores and paired center-level effects."""
import argparse
import hashlib
import math
from pathlib import Path
from statistics import NormalDist
import struct
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.short_flank.audit import scores as old_scores
from experiments.long_slope import design, lock, records

MODES=("exterior","all","window","cap","fine")
COMPARISONS=tuple((m,"exterior") for m in MODES[1:])+(("fine","window"),("window","cap"))
Z=NormalDist().inv_cdf(.995)


def aggregate(values,centers):
    keep=values!=0
    if not keep.any():return (0,0,0)
    _,inv=np.unique(centers[keep],return_inverse=True)
    total=np.bincount(inv,weights=values[keep]).astype(np.int64)
    return int(total.sum()),int(total@total),int(np.count_nonzero(total))


def check_interval(row,n,width,total,squares,nonzero):
    assert (row["net"],row["squares"],row["nonzero_centers"])==(total,squares,nonzero)
    gain=total/(n*width)
    variance=(squares-total*total/n)/(n-1)
    se=math.sqrt(max(0.,variance)/n)/width
    for actual,expected in zip((row["gain"],*row["ci99"]),(gain,gain-Z*se,gain+Z*se),strict=True):
        assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-19)


def complete(data,panel,a):
    manifest=records.read(data/(panel+"-ledger.json"));n=manifest["centers"]
    source=data/(panel+".ledger")
    assert source.stat().st_size==1120*(n//64)
    path=data/(panel+".slopes")
    assert sha(path)==manifest["slopes_sha256"]
    raw_hash=hashlib.sha256();parent_hash=hashlib.sha256();ext_hash=hashlib.sha256()
    commits=hashlib.sha256()
    votes={mode:np.fromiter((lock.RULES[mode].accepts(float(s)) for s in a["ratio"]),bool,len(a)) for mode in MODES[1:]}
    hist=np.zeros((6,32768),np.int64)
    missing={(col,lev):[] for col in range(6) for lev in (1,2)}
    centers=np.ascontiguousarray(a["center"]);rows=memoryview(a).cast("B")
    head=b"spiral-opt/long-slope/group/v1\0"+bytes.fromhex(lock.DIGEST)+panel.encode()+b"\0"
    with source.open("rb") as stream:
        for first in range(0,n//64,512):
            size=min(512,n//64-first);buf=stream.read(size*1120);raw_hash.update(buf)
            groups=np.frombuffer(buf,dtype="u1").reshape(size,1120)
            parent_hash.update(groups[:,:848].tobytes());ext_hash.update(groups[:,848:896].tobytes())
            ix=centers.searchsorted(np.arange(first,first+size+1)*64)
            for k,raw in enumerate(groups):
                lo,hi=int(ix[k]),int(ix[k+1]);bits=[0]*4
                for j in range(lo,hi):
                    row=a[j];pos=(int(row["center"])%64)*6+int(row["cell"])
                    assert raw[pos]==row["code"] and not raw[432+pos]
                    assert not (int(raw[384+pos//8])>>(pos%8)&1) and not (int(raw[848+pos//8])>>(pos%8)&1)
                    for h,mode in enumerate(MODES[1:]):
                        if votes[mode][j]:bits[h]|=1<<pos
                assert all(int.from_bytes(raw[896+j*48:944+j*48],"little")==b for j,b in enumerate(bits))
                digest=hashlib.sha256(head+struct.pack("<Q",64*(first+k))+raw[816:1088].tobytes())
                digest.update(rows[lo*a.itemsize:hi*a.itemsize])
                assert digest.digest()==raw[1088:].tobytes();commits.update(digest.digest())
            keys=groups[:,:384].astype("u2")
            masks=[np.unpackbits(groups[:,off:off+48],axis=1,bitorder="little") for off in (384,848,896,944,992,1040)]
            keys+=masks[0].astype("u2")*256
            keys+=(groups[:,432:816]!=0).astype("u2")*512
            for j,mask in enumerate(masks[1:]):keys+=mask.astype("u2")*(1024<<j)
            keys=keys.reshape(-1,6)
            for col in range(6):
                b=keys[:,col]
                hist[col]+=np.bincount(b,minlength=32768)
                c=(b&32)!=0
                e=c & (((b&64)==0)|((b&(128|256|512|1024))!=0))
                native,alt=b&3,(b>>2)&3
                for level in (1,2):
                    mask=c & ~e & (alt>=level) & (native<level)
                    missing[col,level].append(np.flatnonzero(mask)+first*64)
        assert not stream.read(1)
    assert (raw_hash.hexdigest(),parent_hash.hexdigest(),ext_hash.hexdigest())==(manifest["ledger_sha256"],manifest["parent_sha256"],manifest["exterior_sha256"])
    return n,hist,{key:np.concatenate(v) for key,v in missing.items()},votes,commits.hexdigest()


def decode(code):
    previous=old_scores(code&1023)
    v=previous[1];exterior=v if code&1024 else previous[-1]
    result=dict(native=previous[0],v=v,curvature=previous[2],veto=previous[3],short_flank=previous[-1],exterior=exterior)
    for j,k in enumerate(MODES[1:]):result[k]=v if code&(2048<<j) else exterior
    return result


def compare(group,columns,n,hist,residuals,a,votes):
    width=len(columns);counts=hist[columns].sum(axis=0)
    keys=np.flatnonzero(counts)
    cat={k:[] for k in group["strict"]["hits"]}
    for code in keys:
        for k,v in decode(int(code)).items():cat[k].append(v)
    cat={k:np.array(v) for k,v in cat.items()}
    mult=counts[keys]
    def count(mask):return int(mult@mask)
    scope=np.isin(a["cell"],columns);rows=a[scope];centers=rows["center"].astype(np.int64)
    native,v=rows["code"]&3,(rows["code"]>>2)&3
    assert group["cases"]==n*width==int(mult.sum())
    assert group["choices"]=={k:count((keys&(1024<<j))!=0) for j,k in enumerate(MODES)}
    for level,threshold in (("strict",2),("coarse",1)):
        z=group[level];hits={k:v>=threshold for k,v in cat.items()}
        assert z["hits"]=={k:count(mask) for k,mask in hits.items()}
        c,b,e=hits["curvature"],hits["veto"],hits["exterior"]
        orig,rem,priorwins=c&~b,c&~e,b&~c
        old=orig&e
        assert [z[k] for k in ("original_losses","previous_rescues","remaining","previous_veto_wins")]==[count(m) for m in (orig,old,rem,priorwins)]
        missed_ids=np.concatenate([residuals[col,threshold] for col in columns]);assert len(missed_ids)==z["remaining"]
        start=(native>=threshold).astype("i2");alt=(v>=threshold).astype("i2")
        sparse={"exterior":start,**{k:np.where(vote[scope],alt,start) for k,vote in votes.items()}}
        for m,base in COMPARISONS:
            effect=z["comparisons"][m+"_vs_"+base];delta=sparse[m]-sparse[base]
            assert effect["saved"]==count(hits[m]&~hits[base])==int((delta>0).sum())
            assert effect["lost"]==count(hits[base]&~hits[m])==int((delta<0).sum())
            check_interval(effect,n,width,*aggregate(delta,centers))
        for mode in MODES[1:]:
            p=z["policies"][mode];h=hits[mode]
            assert [p[k] for k in ("additional","still_missed","cumulative","prior_rescues_retained","veto_wins_retained")]==[count(m) for m in (rem&h,rem&~h,orig&h,old&h,priorwins&h)]
            d=sparse[mode]-start;changed=d!=0
            ids=np.r_[centers[changed],missed_ids]
            for q in (50,90,95):
                values=np.r_[100*d[changed],np.full(len(missed_ids),-q)]
                check_interval(p["stretch"][str(q)],n,width*100,*aggregate(values,ids))


def audit(data,panel):
    result=records.read(data/(panel+".json"));a=records.rows(data/(panel+".slopes"))
    n,hist,rem,votes,digest=complete(data,panel,a)
    gs=result["groups"];assert result["centers"]==n
    for j,f in enumerate(design.FAMILIES):
        compare(gs[f],[2*j,2*j+1],n,hist,rem,a,votes)
        for k,w in enumerate((.015,.06)):compare(gs[f]["widths"][str(w)],[2*j+k],n,hist,rem,a,votes)
    for mode,s in result["gates"].items():
        edge=mode+"_vs_exterior";l=gs["linear_well"]["strict"];p=l["policies"][mode]
        losses={f:{lev:g[lev]["comparisons"][edge]["lost"]==0 for lev in design.LEVELS} for f,g in gs.items()}
        kept={f:gs[f]["strict"]["policies"][mode]["veto_wins_retained"]==gs[f]["strict"]["previous_veto_wins"] for f in design.FAMILIES[1:]}
        criterion=dict(positive_strict_linear=l["comparisons"][edge]["ci99"][0]>0,
            all_prior_linear_rescues=p["prior_rescues_retained"]==l["previous_rescues"],zero_lost=losses,veto_wins_kept=kept)
        assert s["criteria"]==criterion
        assert s["passed"]==(criterion["positive_strict_linear"] and criterion["all_prior_linear_rescues"] and all(all(x.values()) for x in losses.values()) and all(kept.values()))
        assert s["stretch"]=={**{k:l["remaining"]>0 and v["ci99"][0]>=0 for k,v in p["stretch"].items()},"full":l["remaining"]>0 and p["still_missed"]==0}
    for edge,stated in result["direct"].items():
        gain=gs["linear_well"]["strict"]["comparisons"][edge]["ci99"][0]>0
        kept=all(g[l]["comparisons"][edge]["lost"]==0 for g in gs.values() for l in design.LEVELS)
        assert stated==dict(strict_linear_positive=gain,zero_gross_losses=kept,passed=gain and kept)
    write_json(data/(panel+"-audit.json"),dict(cases=n*6,group_hashes_sha256=digest,slope_rows=len(a),
        all_group_commitments_verified=True,all_paired_counts_cis_and_gates_verified=True,selection_sha256=lock.DIGEST))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    args=p.parse_args();audit(args.data,args.panel)
