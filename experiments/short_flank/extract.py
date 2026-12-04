"""Rebuild every historical target disagreement to which short-side extension can apply."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path
import struct
from experiments import affine_finish,plateau_finish
from experiments.affine_finish.common import sha,write_json
from experiments.plateau_finish import design as prior_design
from experiments.three_valleys.prepare import PARAM,unpack_block
from experiments.three_valleys.replay import PAIR,recorded
from experiments.short_flank import geometry as g,design

NAMES=tuple(prior_design.PANELS)
HEADER=struct.Struct("<BIBB32sBB4d")
VALUES=struct.Struct("<96d")
ARCHIVE=Path(plateau_finish.__file__).with_name("results")


def events(folder,panel):
    old=json.loads((ARCHIVE/(panel+".json")).read_text())
    raw=folder/(panel+".bin"); params=folder/(panel+".params")
    assert sha(raw)==old["raw_sha256"] and sha(params)==old["parameter_sha256"]
    assert raw.stat().st_size==old["centers"]//64*464
    relevant=bytes(int(bool(b&64) and (b&3)!=((b>>2)&3)) for b in range(256))
    ids=[]; centers=0
    counts=[[[0]*4 for _ in range(2)] for _ in design.FAMILIES]
    with raw.open("rb") as f:
        while chunk:=f.read(4096*464):
            for pos in range(0,len(chunk),464):
                codes=chunk[pos:pos+384]
                active=codes.translate(relevant)
                flags=int.from_bytes(chunk[pos+384:pos+432],"little")
                k=active.find(b"\1")
                while k!=-1:
                    idx,col=divmod(k,6)
                    code=codes[k]; native=code&3; v=(code>>2)&3
                    kept=bool(code&128 or flags&(1<<k))
                    if not kept: ids.append((centers+idx,col,code))
                    for i,lev in enumerate((2,1)):
                        t=counts[col//2][i]
                        if v>=lev>native:
                            t[0]+=1;t[1]+=kept
                        if native>=lev>v:
                            t[2]+=1;t[3]+=not kept
                    k=active.find(b"\1",k+1)
                centers+=64
    assert centers==old["centers"]
    for fam,ct in zip(design.FAMILIES,counts,strict=True):
        for key,vals in zip(("strict","coarse"),ct,strict=True):
            r=old["groups"][fam][key]
            assert vals==[r[k] for k in ("original_veto_losses","cumulative_recovered","original_veto_wins","original_veto_wins_kept")]
    q=old["groups"]["linear_well"]["strict"]
    return ids,dict(cases=6*centers,disagreements=len(ids),raw_sha256=old["raw_sha256"],parameters_sha256=old["parameter_sha256"],
                    previous_cumulative_recovery=q["cumulative_recovered"],remaining_strict_linear=q["still_missed"])


def records(folder,panel,ids):
    out=bytearray()
    with (folder/(NAMES[panel]+".params")).open("rb") as pf:
        for idx,col,code in ids:
            pf.seek(idx*PARAM.size)
            block=unpack_block(PARAM.unpack(pf.read(PARAM.size)),"familiar")
            family,width,budget=design.CELLS[col];obj,bounds,minimum,scale=design.objective(block,family,width)
            old,raw=recorded(plateau_finish.run_locked,obj,bounds,budget)
            vv,vr=recorded(affine_finish.run_locked,obj,bounds,budget)
            e=old["decision"]["final_offer"]
            assert e["veto_requested"] and not e["bilateral_protected"] and not e["plateau_protected"]
            assert raw[:-16]==vr[:-16] and raw[-16:]!=vr[-16:]
            assert PAIR.unpack(raw[-16:])[0]==old["decision"]["native"] and PAIR.unpack(vr[-16:])[0]==e["curvature_pick"]
            def cat(s):
                gap=max(0.,(s["fun"]-minimum)/scale)
                return int(gap<=.001)+int(gap<=.01)
            assert code==(112|cat(old)|(cat(vv)<<2))
            prefix=raw[:-16]
            digest=hashlib.sha256(prefix).digest()
            assert digest.hex()==old["decision"]["prefix_sha256"]
            p=g.profile(dict(PAIR.iter_unpack(prefix)),e["curvature_pick"],e["plateau_features"])
            out.extend(HEADER.pack(panel,idx,col,code,digest,p.status,p.long_side,p.long_span,p.short_span,p.long_slope,p.short_slope))
            runs=p.runs if p.status==4 else (g.MISSING,)*g.MAX_DEPTH
            out.extend(VALUES.pack(*(v for row in runs for v in row)))
    return out


def extract(folder,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    manifest={};tmp=out/"features.bin.pending"
    with tmp.open("wb") as f,ProcessPoolExecutor(max_workers=workers) as pool:
        for i,panel in enumerate(NAMES):
            ids,manifest[panel]=events(folder,panel)
            chunks=[ids[a:a+128] for a in range(0,len(ids),128)]
            for part in pool.map(records,repeat(folder),repeat(i),chunks): f.write(part)
            print(panel,len(ids),flush=True)
    tmp.replace(out/"features.bin")
    write_json(out/"extraction.json",dict(panels=manifest,features_sha256=sha(out/"features.bin"),record_bytes=HEADER.size+VALUES.size))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("old",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=12)
    a=p.parse_args();extract(a.old,a.output,a.workers)
