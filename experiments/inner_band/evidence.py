"""Public-callback measurement of every band case and every unresolved score disagreement."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path
import struct

from experiments import affine_finish, short_flank
from experiments.affine_finish.common import gap, sha, write_json
from experiments.inner_band import design, geometry
from experiments.short_flank.geometry import Profile, STATUS
from experiments.short_flank.replay import STRIDE
from experiments.three_valleys.prepare import PARAM, unpack_block
from experiments.three_valleys.replay import PAIR, recorded

ROW = struct.Struct("<IBB32s19d10d")
PREVIOUS = Path(short_flank.__file__).with_name("results")
UNEQUAL = bytes(int(b&240 == 112 and (b&3) != (b>>2&3)) for b in range(256))


def indices(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length()-1
        bits ^= bit


def jobs(raw, mask):
    result = []
    center = 0
    with raw.open("rb") as f,mask.open("rb") as b:
        while chunk := f.read(2048*STRIDE):
            size = len(chunk)//STRIDE
            bits = b.read(size*48)
            assert len(chunk) == size*STRIDE and len(bits) == size*48
            for group in range(size):
                p = group*STRIDE
                band = int.from_bytes(bits[group*48:group*48+48],"little")
                parent_kept = int.from_bytes(chunk[p+384:p+432],"little")
                codes = chunk[p:p+384]
                diffs = codes.translate(UNEQUAL)
                keys = set(indices(band))
                j = diffs.find(b"\1")
                while j != -1:
                    if not ((parent_kept>>j)&1) and not chunk[p+432+j]:
                        keys.add(j)
                    j = diffs.find(b"\1",j+1)
                for j in sorted(keys):
                    assert codes[j]&240 == 112 and not(parent_kept>>j&1) and not chunk[p+432+j]
                    result.append((center+j//6,j%6,codes[j],bool(band>>j&1)))
                center += 64
        assert b.read(1) == b""
    return result


def batch(params, tasks):
    out = bytearray()
    counts = Counter()
    with params.open("rb") as f:
        for idx,col,code,flag in tasks:
            f.seek(PARAM.size*idx)
            block = unpack_block(PARAM.unpack(f.read(PARAM.size)), "familiar")
            fam,width,k = design.CELLS[col]
            obj,bounds,minimum,scale = design.objective(block,fam,width)
            old,prev = recorded(short_flank.run_locked,obj,bounds,k)
            vv,other = recorded(affine_finish.run_locked,obj,bounds,k)
            e = old["decision"]["final_offer"]
            assert e["veto_requested"] and not e["bilateral_protected"] and not e["plateau_protected"] and e["short_flank_depth"]==0
            assert prev[:-16]==other[:-16] and prev[-16:]!=other[-16:]
            nx,ny = PAIR.unpack(prev[-16:])
            vx,vy = PAIR.unpack(other[-16:])
            assert nx==old["decision"]["native"] and vx==e["curvature_pick"]
            a,b = gap(old["fun"],minimum,scale),gap(vv["fun"],minimum,scale)
            def cat(g):
                return int(g<=.001)+int(g<=.01)
            assert code==(112|cat(a)|(cat(b)<<2))
            profile = Profile(**e["short_flank_profile"])
            assert flag == geometry.in_band(profile),(idx,col,flag,profile)
            counts["replayed"] += 1
            if cat(a)!=cat(b):
                counts["threshold_disagreements"] += 1
            if fam=="linear_well" and b<=.001<a:
                reason="in_band" if flag else STATUS[profile.status] if profile.status!=4 else "outside_short_band"
                counts["linear_residual/"+reason] += 1
            if not flag:
                continue
            points = dict(PAIR.iter_unpack(prev[:-16]))
            xs = sorted(points)
            i = min(range(len(xs)),key=lambda j:points[xs[j]])
            window = [(x,points[x]) for x in xs[i-2:i+3]]
            values = geometry.shape(points,vx)
            assert values == geometry.shape(dict(window),vx)
            local = [v for pair in window for v in pair]
            out.extend(ROW.pack(idx,col,code,bytes.fromhex(old["decision"]["prefix_sha256"]),*local,nx,vx,ny,vy,a,b,
                                profile.short_span,profile.long_span,profile.runs[1][0],
                                *(values if values is not None else (-1.,)*len(geometry.FIELDS))))
            counts["band"] += 1
    return out,counts


def extract(source, target, panel, historical, workers):
    raw,params = (source/(panel+s) for s in (".bin",".params"))
    mask = target/(panel+".band")
    raw_hash, par_hash = sha(raw),sha(params)
    if historical:
        expected = json.loads((PREVIOUS/(panel+".json")).read_text())
        n=expected["centers"]
        assert (raw_hash,par_hash)==(expected["raw_sha256"],expected["parameter_sha256"])
    else:
        par=json.loads((source/"parameters.json").read_text())["panels"][panel]
        n,seed=design.PANELS[panel]
        assert (n,seed,par_hash)==(par["centers"],par["seed"],par["sha256"])
    assert raw.stat().st_size==n//64*STRIDE and params.stat().st_size==n*PARAM.size and mask.stat().st_size==n//64*48
    ids=jobs(raw,mask)
    counts=Counter()
    temp=target/(panel+".features.pending")
    with temp.open("wb") as out, ProcessPoolExecutor(max_workers=workers) as pool:
        chunks=(ids[i:i+128] for i in range(0,len(ids),128))
        for buf,ct in pool.map(batch,repeat(params),chunks,chunksize=1):
            out.write(buf)
            counts.update(ct)
    features=target/(panel+".features")
    temp.replace(features)
    assert counts["replayed"]==len(ids) and counts["band"]*ROW.size==features.stat().st_size
    if historical:
        strict=expected["groups"]["linear_well"]["strict"]
        residuals=json.loads((PREVIOUS/"residuals.json").read_text())[panel]
        assert sum(v for k,v in counts.items() if k.startswith("linear_residual/"))==strict["still_missed"]
        assert counts["linear_residual/in_band"]==residuals["eligible_descriptors"]["flat_crosses_6.5_half_widths"]
    info=dict(centers=n,cases=6*n,counts=dict(sorted(counts.items())),public_evaluations=2*256*len(ids),
              raw_sha256=raw_hash,parameters_sha256=par_hash,band_sha256=sha(mask),features_sha256=sha(features),row_bytes=ROW.size)
    write_json(target/(panel+"-evidence.json"),info)
    print(panel,info["counts"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("output",type=Path)
    p.add_argument("panel",choices=tuple(design.PANELS))
    p.add_argument("--historical",action="store_true");p.add_argument("--workers",type=int,default=12)
    a=p.parse_args();extract(a.source,a.output,a.panel,a.historical,a.workers)
