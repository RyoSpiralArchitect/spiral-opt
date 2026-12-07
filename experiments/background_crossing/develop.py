"""Rank the frozen crossing candidates on all prior affected cases."""
import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from experiments.affine_finish.common import sha,write_json
from experiments.background_crossing import data,design


def rank(record):
    vals=list(record["panels"].values())
    return (min(Fraction(v["recovered"],v["witness"]) for v in vals),
            sum(v["primary_strict"] for v in vals),sum(v["witness_ultra"] for v in vals),
            sum(v["all_coarse"] for v in vals),-sum(v["switches"] for v in vals),-record["id"])


def select(work):
    tables={}
    hashes={}
    for panel in design.PANELS:
        path=work/"dev"/(panel+".rows")
        r=data.read(path,60)
        hist=json.loads((work/(panel+"-history.json")).read_text())
        assert len(r)==hist["eligible"]
        mask=np.isin(r["slot"],design.parent.PRIMARY)
        assert data.observations(r,None,mask)["witness"]==hist["witnesses"]
        tables[panel]=(r,mask)
        hashes[panel]=sha(path)
    records=[]
    for idx,rule in enumerate(design.RULES):
        vals={p:data.observations(rows,rule,mask) for p,(rows,mask) in tables.items()}
        safe=all(v["strict_lost"]==v["coarse_lost"]==0 for v in vals.values())
        records.append(dict(id=idx,rule=asdict(rule) if rule else None,safe=safe,panels=vals))
    def best(points):
        pool=[v for v in records if v["safe"] and v["rule"] and v["rule"]["point"] in points and
              all(p["recovered"]>0 for p in v["panels"].values())]
        return max(pool,key=rank)["id"] if pool else 0
    winner=best((0,1))
    matched=winner+(2-design.RULES[winner].point) if winner else 0
    write_json(work/"development.json",dict(raw_sha256=hashes,candidates=records))
    selected=dict(winner=winner,rule=records[winner]["rule"],best_old_v=best((2,)),matched_old_v=matched,
                  best_midpoint=best((1,)),best_crossing=best((0,)),
                  safe=sum(v["safe"] for v in records),safe_position_rules=sum(v["safe"] for v in records if v["rule"] and v["rule"]["point"]<2),
                  development_sha256=sha(work/"development.json"),witnesses=records[winner]["panels"])
    write_json(work/"selection.json",selected)
    print(json.dumps(selected),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path)
    select(p.parse_args().work)
