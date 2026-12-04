"""Replay every old hit disagreement still eligible for the plateau override."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path
import struct
from experiments import affine_finish, bilateral_finish
from experiments.affine_finish.common import sha,write_json
from experiments.bilateral_finish import design as previous
from experiments.three_valleys.prepare import PARAM,unpack_block
from experiments.three_valleys.replay import PAIR,recorded
from experiments.plateau_finish import design,geometry

PANEL_NAMES=tuple(previous.PANELS)
HEADER=struct.Struct("<BIBB32s")
VALUES=struct.Struct("<102d")
SIZE=HEADER.size+VALUES.size
OLD=Path(bilateral_finish.__file__).with_name("results")


def events(folder,name):
    report=json.loads((OLD/(name+".json")).read_text())
    raw=folder/(name+".bin")
    params=folder/(name+".params")
    assert sha(raw)==report["raw_sha256"] and sha(params)==report["parameters_sha256"]
    mark=bytes(int((b&240)==112 and (b&3)!=((b>>2)&3)) for b in range(256))
    ids=[]
    counts=[Counter() for _ in design.CELLS]
    centers=0
    with raw.open("rb") as f:
        while data:=f.read(4096*416):
            assert len(data)%416==0
            codes=b"".join(data[i:i+384] for i in range(0,len(data),416))
            indicator=codes.translate(mark)
            pos=indicator.find(b"\1")
            while pos!=-1:
                idx,col=divmod(pos,6)
                ids.append((centers+idx,col,codes[pos]))
                pos=indicator.find(b"\1",pos+1)
            for j,c in enumerate(counts): c.update(codes[j::6])
            centers+=len(codes)//6
    assert centers==report["centers"]
    for fi,family in enumerate(design.FAMILIES):
        for label,level in (("strict",2),("coarse",1)):
            kept=missed=given=0
            for byte,freq in (counts[2*fi]+counts[2*fi+1]).items():
                p=(byte&3)>=level
                v=((byte>>2)&3)>=level
                if byte&64:
                    if v and not p:
                        if byte&128: kept+=freq
                        else: missed+=freq
                    if p and not v and byte&128: given+=freq
            row=report["groups"][family][label]
            assert (kept,missed,given)==(row["rescued"],row["missed"],row["given_back"])
    return ids,dict(cases=6*centers,eligible_disagreements=len(ids),parameters_sha256=sha(params),
                    old_raw_sha256=report["raw_sha256"],previous_linear_strict_rescues=report["groups"]["linear_well"]["strict"]["rescued"],
                    remaining_linear_strict=report["groups"]["linear_well"]["strict"]["missed"])


def records(folder,panel,chunk):
    name=PANEL_NAMES[panel]
    results=bytearray()
    with (folder/(name+".params")).open("rb") as pf:
        for idx,col,code in chunk:
            pf.seek(idx*PARAM.size)
            block=unpack_block(PARAM.unpack(pf.read(PARAM.size)),"familiar")
            family,width,budget=design.CELLS[col]
            obj,bounds,minimum,scale=design.objective(block,family,width)
            r,raw=recorded(bilateral_finish.run_locked,obj,bounds,budget)
            v,vr=recorded(affine_finish.run_locked,obj,bounds,budget)
            offer=r["decision"]["final_offer"]
            assert offer["veto_requested"] and not offer["retain_v"]
            assert raw[:-16]==vr[:-16] and raw[-16:]!=vr[-16:]
            assert PAIR.unpack(raw[-16:])[0]==r["decision"]["native"]
            apex=PAIR.unpack(vr[-16:])[0]
            assert apex==offer["curvature_pick"]
            def cat(state):
                g=max(0.,(state["fun"]-minimum)/scale)
                return int(g<=.01)+int(g<=.001)
            assert code==(112|cat(r)|(cat(v)<<2))
            prefix=raw[:-16]
            digest=hashlib.sha256(prefix).digest()
            assert digest.hex()==r["decision"]["prefix_sha256"]
            features=geometry.features(dict(PAIR.iter_unpack(prefix)),apex)
            results.extend(HEADER.pack(panel,idx,col,code,digest))
            results.extend(VALUES.pack(*(x for row in features for x in row)))
    return results


def extract(folder,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    summary={}
    pending=out/"features.bin.pending"
    with pending.open("wb") as f,ProcessPoolExecutor(max_workers=workers) as pool:
        for i,name in enumerate(PANEL_NAMES):
            ids,summary[name]=events(folder,name)
            chunks=[ids[j:j+128] for j in range(0,len(ids),128)]
            for data in pool.map(records,repeat(folder),repeat(i),chunks):
                f.write(data)
            print(name,len(ids),flush=True)
    pending.replace(out/"features.bin")
    write_json(out/"extraction.json",dict(panels=summary,features_sha256=sha(out/"features.bin"),record_bytes=SIZE))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=10)
    args=p.parse_args()
    extract(args.old,args.out,args.workers)
