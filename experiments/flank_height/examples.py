"""Extract the first strict native-only and V-only witnesses from the frozen case order."""
import argparse
import csv
import gzip
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments import affine_finish, flank_height, gate_correction
from experiments.flank_height import verify

def examples(root):
    results={}
    for stage,wanted in (("familiar-a",{"native","v"}),("affine-a",{"v"})):
        domain=stage.split("-")[0]
        blocks=verify.c.read_json_gz(root/stage/"blocks.json.gz")[domain]
        with gzip.open(root/stage/"cases.csv.gz","rt",newline="") as f:
            for row in csv.DictReader(f):
                if domain=="affine" and row["family"]!="cusp": continue
                _,native,apex,vote,_,gaps=verify.first.decode(row)
                if gaps["gate"]>.001 or (gaps["parent"]<=.001)==(gaps["v"]<=.001):continue
                arm="v" if vote else "native"
                if arm not in wanted: continue
                i=int(row["block"]);w=float(row["width"]);B=int(row["budget"])
                fun,bounds,mn,scale=verify.c.make_case(blocks[i],row["family"],w)
                g=flank_height.run_locked(fun,bounds,B,capture=True)
                vals=g["decision"]["valley"]; prefix=dict(g["observations"][:-1]); xs=sorted(prefix); j=xs.index(vals["bottom"])
                for key,engine in (("parent",gate_correction),("v",affine_finish)):
                    r=engine.run_locked(fun,bounds,B)
                    verify.need(gaps[key]==verify.c.gap(r["fun"],mn,scale),"illustrated control differs")
                verify.need(verify.c.gap(g["fun"],mn,scale)==gaps["gate"] and g["physical"]==B and
                            g["decision"]["picked"]==(apex if vote else native),"illustrated gate differs")
                evidence={k:vals[k] for k in verify.FEATURES}
                results[stage+"/"+arm]=dict(block=i,family=row["family"],width=w,budget=B,native=native,v_last=apex,
                    picked=g["decision"]["picked"],physical=g["physical"],prefix_best=vals["bottom"],
                    neighbors=[[xs[j+offset],prefix[xs[j+offset]]] if 0<=j+offset<len(xs) else None for offset in (-2,-1,0,1,2)],
                    features=evidence,height_test=evidence["edge_height"]<=.97 and evidence["outer_strength"]<=.75,
                    radius_test=evidence["radius"]>=.45 and evidence["across"]>=.8,gaps=gaps,
                    prefix_sha256=g["decision"]["prefix_sha256"],trace_sha256=g["trace_sha256"])
                wanted.remove(arm)
                if not wanted:break
        verify.need(not wanted,"missing prescribed witness")
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("results",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();verify.c.write_json(a.output,examples(a.results))
