"""Direct public callbacks on every remaining threshold disagreement and sampled ties."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from itertools import repeat
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from experiments import affine_finish, inner_band, short_flank
from experiments.affine_finish.common import gap, sha, write_json
from experiments.inner_band.evidence import jobs
from experiments.long_slope import design, geometry, lock, run
from experiments.short_flank.geometry import Profile
from experiments.three_valleys.prepare import PARAM, unpack_block
from experiments.three_valleys.replay import PAIR, recorded

# Index, cell, category byte, 255-call prefix hash; raw points at best and adjacent neighbors,
# near/far long-side points, native/V endpoints and attained gaps, normalized and raw-coordinate ratios.
WITNESS = struct.Struct("<IBB32s18d")
PUBLIC = ("exterior","all","window","cap","fine")


def wanted(data,panel):
    base = jobs(data/(panel+".bin"), data/(panel+".ext"))
    tasks = {(i,c):[i,c,code,ext,None,[]] for i,c,code,ext in base}
    examples = set()
    with (data/(panel+".slopes")).open("rb") as stream:
        for index, row in enumerate(iter(lambda:stream.read(design.ROW.size),b"")):
            i,c,code,side,_,s,long,short = design.ROW.unpack(row)
            native,v=code&3,(code>>2)&3
            mode=lock.RULES["fine"].accepts(s)
            coarse=lock.RULES["window"].accepts(s)
            labels=[]
            fam,width,_=design.CELLS[c]
            patterns={"strict_gain":native<2==v,"strict_loss":v<2==native,
                "fine_strict_gain":mode and native<2==v,"fine_strict_loss":mode and v<2==native,
                "fine_coarse_loss":mode and native>0==v,"window_strict_gain":coarse and native<2==v,
                "window_strict_loss":coarse and v<2==native,"positive_tiny_harm":0<s<2.**-47 and (v<2==native or native>0==v)}
            for name, flag in patterns.items():
                label=f"{fam}/{width}/{name}"
                if flag and label not in examples:
                    examples.add(label);labels.append(label)
            if (i,c) in tasks or index%257==0 or labels:
                task=tasks.setdefault((i,c),[i,c,code,False,None,[]])
                assert task[2]==code and not task[3]
                task[4]=(side,s,long,short);task[5]=labels
    return [tasks[key] for key in sorted(tasks)]


def batch(params_path,tasks):
    counts=Counter()
    traces=hashlib.sha256()
    witnesses=bytearray()
    examples={}
    with params_path.open("rb") as params:
        for idx,col,code,exterior,expected,labels in tasks:
            params.seek(idx*PARAM.size)
            block=unpack_block(PARAM.unpack(params.read(PARAM.size)),"familiar")
            family,width,k=design.CELLS[col]
            obj,bounds,minimum,scale=design.objective(block,family,width)
            native,raw=recorded(short_flank.run_locked,obj,bounds,k)
            alternate,vraw=recorded(affine_finish.run_locked,obj,bounds,k)
            assert raw[:-16]==vraw[:-16] and raw[-16:]!=vraw[-16:]
            nx,ny=PAIR.unpack(raw[-16:]);vx,vy=PAIR.unpack(vraw[-16:])
            ng,vg=gap(native["fun"],minimum,scale),gap(alternate["fun"],minimum,scale)
            def category(value):
                return int(value<=.001)+int(value<=.01)
            assert code==(112|category(ng)|(category(vg)<<2))
            e=native["decision"]["final_offer"]
            assert e["veto_requested"] and not e["bilateral_protected"] and not e["plateau_protected"] and not e["short_flank_depth"]
            profile=Profile(**e["short_flank_profile"])
            assert (profile.status==3)==(expected is not None)
            points=dict(PAIR.iter_unpack(raw[:-16]))
            observed=geometry.observed(points,vx,profile)
            if expected:
                ratio,near,y0,far,y1=observed
                side=1 if far>near else -1
                assert (side,ratio,profile.long_span,profile.short_span)==expected
                xs=sorted(points);best=min(range(len(xs)),key=lambda i:points[xs[i]])
                central=[(x,points[x]) for x in xs[best-1:best+2]]
                (xl,yl),(xb,yb),(xr,yr)=central
                inner=max((yl-yb)/(xb-xl),(yr-yb)/(xr-xb))
                physical=(y1-y0)/abs(far-near)/inner
                witnesses.extend(WITNESS.pack(idx,col,code,bytes.fromhex(native["decision"]["prefix_sha256"]),
                    xl,yl,xb,yb,xr,yr,near,y0,far,y1,nx,ny,vx,vy,ng,vg,ratio,physical))
                if labels:
                    example=dict(center=idx,cell=col,points=central,long_interval=[[near,y0],[far,y1]],
                         normalized_slope=ratio,raw_coordinate_ratio=physical,initial_long_span=profile.long_span,
                         initial_short_span=profile.short_span,native=[nx,ny,ng],v=[vx,vy,vg],
                         prefix_sha256=native["decision"]["prefix_sha256"])
                    for label in labels: examples[label]=example
                counts["witness_rows"]+=1
                if category(ng)!=category(vg):counts["nonflat_disagreements"]+=1
            if category(ng)!=category(vg):counts["all_disagreements"]+=1
            for state in (native,alternate):
                traces.update(bytes.fromhex(state["trace_sha256"]))
            for mode in PUBLIC:
                solver=partial(inner_band.run,"exterior_window") if mode=="exterior" else partial(run,mode)
                state,history=recorded(solver,obj,bounds,k)
                final=state["decision"]["final_offer"]
                assert final["band_votes"]["exterior_window"]==exterior
                take_v=exterior
                if mode!="exterior":
                    added=expected is not None and lock.RULES[mode].accepts(expected[1])
                    assert final["selection_sha256"]==lock.DIGEST
                    assert final["signed_long_interval"]==observed and final["slope_added_v"]==added
                    take_v |= added
                assert history==(vraw if take_v else raw)
                assert gap(state["fun"],minimum,scale)==(vg if take_v else ng)
                traces.update(bytes.fromhex(state["trace_sha256"]))
            counts["checked"]+=1
    return counts,traces.digest(),witnesses,examples


def verify(data,panel,workers):
    lock.verify()
    tasks=wanted(data,panel);counts=Counter();traces=hashlib.sha256();examples={}
    with TemporaryDirectory(dir=data) as temp:
        path=Path(temp)/(panel+".witness")
        with path.open("wb") as stream, ProcessPoolExecutor(max_workers=workers) as pool:
            chunks=(tasks[i:i+128] for i in range(0,len(tasks),128))
            for ct,h,rows,ex in pool.map(batch,repeat(data/(panel+".params")),chunks):
                counts.update(ct);traces.update(h);stream.write(rows);examples.update(ex)
        assert counts["checked"]==len(tasks) and path.stat().st_size==counts["witness_rows"]*WITNESS.size
        target=data/path.name;path.replace(target)
        write_json(data/(panel+"-examples.json"),examples)
        write_json(data/(panel+"-replay.json"),dict(counts=dict(counts),public_runs=7*len(tasks),physical_evaluations=7*256*len(tasks),
              ordered_callback_traces_sha256=traces.hexdigest(),witness_sha256=sha(target),row_bytes=WITNESS.size,
              parameters_sha256=sha(data/(panel+".params")),parent_sha256=sha(data/(panel+".bin"))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    p.add_argument("--workers",type=int,default=10)
    args=p.parse_args();verify(args.data,args.panel,args.workers)
