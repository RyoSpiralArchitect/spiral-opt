"""Check ten public callbacks on audit groups and three additional callbacks on every band case."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from itertools import repeat
import json
from pathlib import Path
from experiments.affine_finish.common import gap,write_json
from experiments.inner_band import design,lock,run
from experiments.inner_band.evidence import ROW
from experiments.inner_band.overlay import decode_row,votes
from experiments.short_flank import replay as parent
from experiments.three_valleys.prepare import PARAM,unpack_block
from experiments.three_valleys.replay import PAIR,recorded


def params_at(stream,idx):
    stream.seek(idx*PARAM.size);raw=stream.read(PARAM.size)
    return raw,unpack_block(PARAM.unpack(raw),"familiar")


def verify_offer(result,raw,row,mode):
    e=result["decision"]["final_offer"]
    choices=votes(row)
    assert e["selection_sha256"]==lock.DIGEST and e["band_mode"]==mode and e["inner_band"]
    assert e["band_votes"]==choices and e["inner_shape"]==row["shape"]
    assert result["decision"]["prefix_sha256"]==row["prefix"]
    expected=(row["v"],row["v_y"]) if choices[mode] else (row["native"],row["native_y"])
    assert PAIR.unpack(raw[-16:])==expected


def sparse_chunk(data,panel,chunk):
    traces=hashlib.sha256()
    with (data/(panel+".params")).open("rb") as params:
        for item in chunk:
            row=decode_row(item);_,block=params_at(params,row["center"])
            fam,w,k=design.CELLS[row["cell"]]
            obj,bounds,minimum,scale=design.objective(block,fam,w)
            for mode in design.ROLES[-3:]:
                state,raw=recorded(partial(run,mode),obj,bounds,k)
                verify_offer(state,raw,row,mode)
                expected=row["v_gap"] if votes(row)[mode] else row["native_gap"]
                assert gap(state["fun"],minimum,scale)==expected
                traces.update(bytes.fromhex(state["trace_sha256"]))
    return traces.digest()


def group(data,panel,number,requests,sparse):
    first=64*number
    with (data/(panel+".combined")).open("rb") as f:
        f.seek(number*1024);record=f.read(1024)
    masks=[int.from_bytes(record[i:i+48],"little") for i in (848,896,944)]
    original=hashlib.sha256(parent.header("group",panel,first))
    traces=hashlib.sha256();examples={}
    with (data/(panel+".params")).open("rb") as params:
        for idx in range(first,first+64):
            packed,block=params_at(params,idx)
            center=hashlib.sha256(parent.header("center",panel,idx)+packed)
            for col,cell in enumerate(design.CELLS):
                pos=6*(idx-first)+col;labels=requests.get((idx,col),())
                code,plateau,depth,events,oldtrace,info=parent.public_case(block,cell,bool(labels))
                assert (code,plateau,depth)==(record[pos],bool(record[384+pos//8]>>(pos%8)&1),record[432+pos])
                center.update(events);traces.update(oldtrace)
                native=events[:256*16];v=native[:-16]+events[256*16:257*16]
                use_v=bool(code&32) and (not code&64 or bool(code&128) or plateau or depth>0)
                prior=v if use_v else native
                fam,w,k=cell;obj,bounds,minimum,scale=design.objective(block,fam,w)
                row=sparse.get((idx,col));active=tuple(bool(m>>pos&1) for m in masks)
                assert bool(row)==active[0]
                for j,mode in enumerate(design.ROLES[-3:]):
                    state,raw=recorded(partial(run,mode),obj,bounds,k)
                    e=state["decision"]["final_offer"]
                    assert e["inner_band"]==active[0] and e["band_votes"][mode]==active[j]
                    assert raw==(v if active[j] else prior)
                    if row: verify_offer(state,raw,row,mode)
                    traces.update(bytes.fromhex(state["trace_sha256"]))
                    if labels:info["gaps"][mode]=gap(state["fun"],minimum,scale)
                if labels:
                    info.update(in_band=active[0],exterior_accept=active[1],inner_accept=active[2],inner_measurements=row)
                    for label in labels:examples[label]=dict(center=idx,cell=col,panel=panel,**info)
            original.update(center.digest())
    assert original.digest()==record[816:848]
    return traces.digest(),examples


def replay(data,panel,workers):
    s=json.loads((data/(panel+".json")).read_text());groups=s["audit_groups"]
    requests={}
    for label,(idx,col) in s["example_ids"].items():requests.setdefault((idx,col),[]).append(label)
    with (data/(panel+".features")).open("rb") as f:
        items=list(iter(lambda:f.read(ROW.size),b""))
    selected=set(groups);by_group={}
    for raw in items:
        idx,col=ROW.unpack(raw)[:2]
        if idx//64 in selected:by_group.setdefault(idx//64,{})[idx,col]=decode_row(raw)
    all_traces=hashlib.sha256();band_traces=hashlib.sha256();examples={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        task=(by_group.get(number,{}) for number in groups)
        for h,ex in pool.map(group,repeat(data),repeat(panel),groups,repeat(requests),task):
            all_traces.update(h);examples.update(ex)
        chunks=(items[i:i+128] for i in range(0,len(items),128))
        for h in pool.map(sparse_chunk,repeat(data),repeat(panel),chunks):band_traces.update(h)
    assert set(examples)==set(s["example_ids"])
    cases=384*len(groups)
    write_json(data/(panel+"-examples.json"),examples)
    write_json(data/(panel+"-replay.json"),dict(groups=len(groups),centers=64*len(groups),group_cases=cases,
               group_public_runs=10*cases,group_evaluations=10*256*cases,group_traces_sha256=all_traces.hexdigest(),
               all_band_cases=len(items),band_public_runs=3*len(items),band_evaluations=3*256*len(items),
               band_traces_sha256=band_traces.hexdigest()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    p.add_argument("--workers",type=int,default=12)
    a=p.parse_args();replay(a.data,a.panel,a.workers)
