"""Follow the same 5,946 rescued V wells and seven ripple losses through all four phases."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import struct
from experiments.affine_finish.common import sha, write_json
from experiments.long_slope import lock as previous
from experiments.long_slope.replay import WITNESS
from experiments.phase_slope import design

PARAM_BYTES = 104
TRACE_BYTES = 178
HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"long_slope/results"

def extract(old, out):
    selected = []
    inputs = bytearray()
    counts = Counter()
    for panel in design.PANELS:
        manifest = json.loads((OLD/(panel+"-replay.json")).read_text())
        assert sha(old/(panel+".witness")) == manifest["witness_sha256"]
        assert sha(old/(panel+".params")) == manifest["parameters_sha256"]
        with (old/(panel+".params")).open("rb") as params:
            rows = WITNESS.iter_unpack((old/(panel+".witness")).read_bytes())
            for index,cell,code,prefix,*v in rows:
                native, vertex = code&3,(code>>2)&3
                if not previous.RULES["fine"].accepts(v[16]): continue
                if cell//2==0 and native<2 and vertex==2: group="linear"
                elif cell//2==2 and native>vertex: group="ripple"
                else: continue
                counts[(panel,group)] += 1
                params.seek(PARAM_BYTES*index)
                packed = params.read(PARAM_BYTES)
                assert len(packed)==PARAM_BYTES
                inputs.extend(bytes([cell])+packed)
                selected.append(dict(panel=panel,index=index,cell=cell,group=group,code=code,
                                     prefix=prefix.hex(),values=v))
    assert [counts[(p,g)] for p in design.PANELS for g in ("linear","ripple")]==[2956,3,2990,4]
    (out/"historical.input").write_bytes(inputs)
    (out/"historical-identity.jsonl").write_text("".join(json.dumps(x)+"\n" for x in selected))

def audit(out):
    groups = {str(t):{name:Counter() for name in ("linear","ripple")} for t in design.PHASE_TICKS}
    source = (out/"historical.trace").read_bytes()
    selected = list(map(json.loads,(out/"historical-identity.jsonl").read_text().splitlines()))
    assert len(source)==len(selected)*4*TRACE_BYTES
    with (out/"historical-cases.csv").open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["old_panel","old_center","cell","old_group","phase","case_code","decision_flags","prefix_sha256",
                         "native_gap","v_gap","signed_normalized","raw","outer_near_x","outer_near_y","outer_far_x","outer_far_y"])
        for j,row in enumerate(selected):
            for k,tick in enumerate(design.PHASE_TICKS):
                i=(4*j+k)*TRACE_BYTES
                code,flags=source[i:i+2]
                prefix=source[i+2:i+34].hex()
                v=struct.unpack_from("<12d",source,i+34)
                final=struct.unpack_from(">4d",source,i+130)
                ng,vg=struct.unpack_from("<2d",source,i+162)
                old=row["values"]
                if tick==0:
                    assert code==row["code"] and prefix==row["prefix"] and list(final)==old[10:14]
                    assert [ng,vg]==old[14:16] and [*v[:2]]==old[16:18] and list(v[2:])==old[:10]
                    assert flags&4 and bool(flags&8)==(row["group"]=="linear")
                assert (ng<=.001)+(ng<=.01)==(code&3) and (vg<=.001)+(vg<=.01)==((code>>2)&3)
                native,vertex=code&3,(code>>2)&3
                g=groups[str(tick)][row["group"]]
                g["cases"]+=1;g["unchanged_prefix"]+=int(prefix==row["prefix"])
                g["eligible"]+=bool(flags&2);g["fine_add"]+=bool(flags&4);g["raw_add"]+=bool(flags&8)
                g["same_outer_interval"]+=bool(flags&2) and list(v[8:12])==old[6:10]
                for lev,name in ((2,"strict"),(1,"coarse")):
                    parent=vertex if flags&1 else native
                    raw=vertex if flags&9 else native
                    normalized=vertex if flags&5 else native
                    for mode,value in (("native",native),("v",vertex),("exterior",parent),("raw",raw),("fine",normalized)):
                        g[mode+"_"+name+"_hits"]+=value>=lev
                    g[name+"_raw_saved"]+=raw>=lev>parent
                    g[name+"_raw_lost"]+=raw<lev<=parent
                    g[name+"_unresolved_v_opportunities"]+=bool(code&32) and vertex>=lev>parent
                writer.writerow([row["panel"],row["index"],row["cell"],row["group"],tick/4,code,flags,prefix,
                                 ng,vg,*(v[:2]+v[8:12] if flags&2 else ("",)*6)])
    write_json(out/"historical.json",dict(cases=len(selected),phase_specific_cases=len(selected)*4,
        old_prefix_endpoints_and_gaps_verified=len(selected),input_sha256=sha(out/"historical.input"),
        trace_sha256=sha(out/"historical.trace"),rows_sha256=sha(out/"historical-cases.csv"),by_phase_ticks=groups))

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--extract",type=Path)
    args=p.parse_args()
    if args.extract: extract(args.extract,args.output)
    else: audit(args.output)
