"""Verify exact ordered callbacks, non-leaking final choices and native case commitments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from pathlib import Path
import struct

from experiments import phase_slope
from experiments.affine_finish.common import write_json
from experiments.affine_finish.solver import PAIR
from experiments.three_valleys.prepare import PARAM
from experiments.valley_scale import design, run

ROW = struct.Struct("<IBBBB12d")
GROUP = 64
STRIDE = 2 * GROUP * len(design.CELLS) + 32


def case(p, index, slot, all_modes=False, panel="", extended=False):
    tick, family, width, depth = design.panel_cells(panel)[slot]
    obj = design.objective(p, family, width, depth, panel.startswith("challenge-"))
    def apply(mode):
        result = run(mode, obj, (-16.,16.), 256, tick/8, capture=True)
        assert result["logical"] == result["physical"] == 256
        trace = b"".join(PAIR.pack(*pair) for pair in result["observations"])
        assert hashlib.sha256(trace).hexdigest() == result["evaluations_sha256"]
        return result, trace
    native,nt = apply("native")
    v,vt = apply("v")
    assert nt[:-16] == vt[:-16]
    d = v["decision"]["offer"]
    cat = lambda result: int(result["fun"]+1 <= .01) + int(result["fun"]+1 <= .001)
    distinct = nt[-16:] != vt[-16:]
    code = cat(native) | cat(v)<<2 | int(distinct)<<4 | int(d["curvature"])<<5 | int(d["veto"])<<6 | int(d["bilateral"])<<7
    flags = int(d["exterior"]) | int(d["eligible"])<<1 | int(d["fine_add"])<<2 | int(d["raw_add"])<<3
    evidence = b""
    if d["eligible"]:
        dec = v["decision"]
        g = d["geometry"]
        evidence = ROW.pack(index,slot,code,flags,0,*dec["features"],dec["predicted_floor"],g[1],*g[8:12])
    checks = 0
    modes = ("selected","slope","shape","basin","midpoint","union","intersection","exterior","raw") if all_modes else ("selected",)
    extras=b""
    if extended:
        modes += ("anchor","integrated")
    for mode in modes:
        result, trace = apply(mode)
        assert trace == (vt if result["decision"]["use_v"] else nt)
        if extended and d["eligible"] and mode in ("anchor","integrated"):
            name="anchor_errors" if mode=="anchor" else "shoulder_errors"
            values=result["decision"][name]
            extras+=struct.pack("<"+"d"*len(values),*values)
        checks += 1
    if all_modes and tick == 2 and depth == .4:
        previous = phase_slope.run("exterior",obj,(-16.,16.),256,tick/8,capture=True)
        old = b"".join(PAIR.pack(*pt) for pt in previous["observations"])
        assert old == (vt if flags&1 else nt)
        checks += 1
    return bytes((code,flags)), nt+vt[-16:], evidence, checks+2,extras


def one_center(job):
    packed, index, all_modes, panel, extended = job
    h = hashlib.sha256(b"spiral-opt/valley-scale/center/v1\0"+packed)
    codes = bytearray()
    calls = 0
    for slot in range(len(design.panel_cells(panel))):
        pair, trace, evidence, n,_ = case(PARAM.unpack(packed),index,slot,all_modes,panel,extended)
        codes += pair
        h.update(bytes((slot,))+pair+trace+evidence)
        calls += n
    return codes,h.digest(),calls


def groups(folder,panel,params,chosen,workers,extended=False):
    entries = []
    total = 0
    with params.open("rb") as source,(folder/(panel+".ledger")).open("rb") as ledger,ProcessPoolExecutor(workers) as pool:
        for g in chosen:
            first = 64*g
            stride=2*64*len(design.panel_cells(panel))+32
            ledger.seek(g*stride)
            expected = ledger.read(stride)
            source.seek(first*PARAM.size)
            jobs=[(source.read(PARAM.size),first+i,i==0,panel,extended) for i in range(64)]
            h=hashlib.sha256(b"spiral-opt/valley-scale/group/v1\0"+panel.encode()+b"\0"+struct.pack("<Q",first))
            for i,(codes,commit,n) in enumerate(pool.map(one_center,jobs,chunksize=2)):
                assert expected[i*len(codes):(i+1)*len(codes)] == codes,(g,i,"decisions")
                h.update(commit)
                total += n
            assert expected[-32:] == h.digest(),(g,"ordered observations")
            entries.append(dict(group=g,sha256=h.hexdigest()))
    return dict(groups=entries,case_visits=len(chosen)*64*len(design.panel_cells(panel)),public_runs=total,paid_calls=total*256)


def example_chunk(params,panel,extended,chunk):
    h=hashlib.sha256()
    count=0
    with params.open("rb") as f:
        for row,additional in chunk:
            idx,slot,code,flags,_pad,*_ = ROW.unpack(row)
            f.seek(idx*PARAM.size)
            pair,trace,evidence,n,extra = case(PARAM.unpack(f.read(PARAM.size)),idx,slot,False,panel,extended)
            assert pair == bytes((code,flags)) and evidence == row and extra==additional,(panel,idx,slot)
            h.update(evidence+hashlib.sha256(trace).digest()); count+=n
    return len(chunk),count,h.digest()


def examples(folder,panel,params,workers,extended=False):
    from experiments.valley_scale import data, rules
    cells=design.panel_cells(panel)
    a=data.rows(folder/(panel+".features"),len(cells))
    native=a["code"]&3; v=(a["code"]>>2)&3
    first = a["slot"].copy()
    for j,(_,family,_,_) in enumerate(cells):
        first[a["slot"]==j]=family
    chosen=(first==0)&(native<2)&(v==2)
    for name in rules.KINDS:
        rule,cal=rules.locked(name)
        chosen |= data.picks(rule,a,cal)&(native!=v)
    if extended:
        from experiments.valley_scale import anchor_select, score, shoulder_select
        base=score.choices(a,cells)
        for pick in score.extended_choices(folder,panel,a,base).values():
            chosen |= pick & (native!=v)
        ex=anchor_select.extra(folder/(panel+".anchors"),len(a))
        sh=shoulder_select.extra(folder/(panel+".wings"),len(a))
    chosen[::4096]=True
    rows=[(a[j].tobytes(),ex[j].tobytes()+sh[j].tobytes() if extended else b"") for j in chosen.nonzero()[0]]
    chunks=[rows[i:i+64] for i in range(0,len(rows),64)]
    h=hashlib.sha256();count=calls=0
    with ProcessPoolExecutor(workers) as pool:
        for n,r,digest in pool.map(partial(example_chunk,params,panel,extended),chunks):
            count+=n;calls+=r;h.update(digest)
    return dict(cases=count,public_runs=calls,paid_calls=calls*256,ordered_sha256=h.hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path);parser.add_argument("panel");parser.add_argument("params",type=Path)
    parser.add_argument("groups",type=int,nargs="*");parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--examples",action="store_true")
    parser.add_argument("--extended",action="store_true")
    args=parser.parse_args()
    result=(examples(args.folder,args.panel,args.params,args.workers,args.extended) if args.examples
            else groups(args.folder,args.panel,args.params,args.groups,args.workers,args.extended))
    suffix="-examples.json" if args.examples else "-reference.json"
    if args.extended: suffix="-extended"+suffix
    write_json(args.folder/(args.panel+suffix),result)
