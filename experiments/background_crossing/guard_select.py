"""Choose on the two old panels and retain a diagnostic when the protection gate fails."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from experiments.affine_finish.common import sha,write_json
from experiments.background_crossing import data,design,guards
from experiments.background_crossing.develop import rank


def select(work):
    table={};digests={}
    for p in design.PANELS:
        base=work/"guard-dev"/p
        r=data.read(base.with_suffix(".rows"),60)
        geom=data.guard_values(base.with_suffix(".guards"),r)
        assert sha(base.with_suffix(".rows"))==sha(work/"dev"/(p+".rows"))
        table[p]=(r,geom,np.isin(r["slot"],design.parent.PRIMARY))
        digests[p]=sha(base.with_suffix(".guards"))
    records=[]
    offset=len(design.RULES)-1
    for n,g in enumerate(guards.RULES):
        idx=n+offset if n else 0
        vals={p:data.summarize(r,*data.choose_id(r,f,idx),mask) for p,(r,f,mask) in table.items()}
        loss=sum(v["strict_lost"]+v["coarse_lost"] for v in vals.values())
        records.append(dict(id=idx,rule=asdict(g) if g else None,safe=loss==0,losses=loss,panels=vals))
    def best(points):
        pool=[r for r in records if r["safe"] and r["rule"] and r["rule"]["point"] in points and
              all(v["recovered"] for v in r["panels"].values())]
        return max(pool,key=rank) if pool else records[0]
    candidate=best((0,1))
    crossings=[r for r in records if r["rule"] and r["rule"]["point"]==0]
    high=[r for r in crossings if all(10*v["recovered"]>=9*v["witness"] for v in r["panels"].values())]
    diagnostic=candidate if candidate["id"] else max(high or crossings,key=lambda r:
                    (0 if high else rank(r)[0],-r["losses"],*rank(r)))
    matched=diagnostic["id"]+2-diagnostic["rule"]["point"]
    write_json(work/"guard-development.json",dict(guards_sha256=digests,candidates=records))
    result=dict(candidate=candidate["id"],diagnostic=diagnostic["id"],matched_old_v=matched,
                best_old_v=best((2,))["id"],best_crossing=best((0,))["id"],best_midpoint=best((1,))["id"],
                diagnostic_record=diagnostic,safe_position_rules=sum(r["safe"] for r in records if r["rule"] and r["rule"]["point"]<2),
                safe_with_parent=sum(r["safe"] for r in records),first_sweep_sha256=sha(work/"selection.json"),
                development_sha256=sha(work/"guard-development.json"))
    write_json(work/"guard-selection.json",result);print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path)
    select(p.parse_args().work)
