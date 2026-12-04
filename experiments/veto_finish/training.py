"""Replay every target-changing development case, then score the registered vetoes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction
import gzip
import hashlib
import json
import mmap
from pathlib import Path

from experiments.affine_finish.common import compressed, sha, write_json
from experiments.local_ripple import replay
from experiments.local_ripple.design import PANELS
from experiments.three_valleys import prepare
from experiments.veto_finish import geometry

OLD = Path(replay.__file__).with_name("results")
LEVELS = ("strict", "coarse")


def changes(flags):
    native = (flags >> 2 if flags & 64 else flags) & 3
    v = (flags >> 4) & 3
    return tuple(int(native >= level) - int(v >= level) for level in (2, 1))


def extract_panel(job):
    name, data = job
    domain = name.split("-")[0]
    grid = replay.design.cells(domain)
    n, _ = PANELS[name]
    stride = 3*len(grid)+32
    raw, params = data/(name+".bin"), data/(name+".params")
    prior = json.loads((OLD/(name+".json")).read_text())
    if (sha(raw), sha(params), raw.stat().st_size) != (prior["raw_sha256"], prior["parameters_sha256"], n*stride):
        raise ValueError("wrong development archive "+name)
    rows = []
    with params.open("rb") as pf, raw.open("rb") as rf, mmap.mmap(rf.fileno(), 0, access=mmap.ACCESS_READ) as records:
        for j, cell in enumerate(grid):
            if cell[2] != 256:
                continue
            # The upper flag byte is sufficient to screen curvature switches with distinct endpoints.
            top = records[3*j+1::stride]
            low = records[3*j::stride]
            for idx, high in enumerate(top):
                if high & 10 != 10:
                    continue
                flags = low[idx] | (high << 8)
                ds, dc = changes(flags)
                if not (ds or dc):
                    continue
                pf.seek(idx*prepare.PARAM.size)
                block = prepare.unpack_block(prepare.PARAM.unpack(pf.read(prepare.PARAM.size)), domain)
                code, ledger, _, info = replay.public_case(block,cell)
                pos = stride*idx+3*j
                assert records[pos:pos+3] == code and info["checked"] and info["mask"] and info["picked_v"]
                prefix = ledger[:16*252]
                start = 16*252 + (64 if flags & 64 else 0)
                prefix += ledger[start:start+48]
                assert hashlib.sha256(prefix).hexdigest() == info["prefix_sha256"]
                evidence = geometry.features(dict(replay.base.PAIR.iter_unpack(prefix)), info["native"], info["v"])
                rows.append((name,idx,j,ds,dc,info["prefix_sha256"],*evidence))
    rows.sort(key=lambda row:row[1:3])
    for k,level in enumerate(LEVELS,3):
        ref = prior["groups"]["256"][level]["against"]["budget"]
        assert sum(row[k]==1 for row in rows)==ref["lost"] and sum(row[k]==-1 for row in rows)==ref["saved"]
    print(name,len(rows),flush=True)
    return rows


def fit(out):
    with gzip.open(out/"features.csv.gz","rt") as f:
        rows = list(csv.DictReader(f))
    def bits(indices):
        return sum(1 << i for i in indices)
    groups = {name: [bits(i for i,row in enumerate(rows) if row["panel"]==name and int(row[level])==direction)
                     for level in LEVELS for direction in (1,-1)] for name in PANELS}
    atoms = {(metric,op,t): bits(i for i,row in enumerate(rows)
               if (float(row[metric]) <= t if op=="le" else float(row[metric]) >= t))
             for metric in geometry.METRICS for t in geometry.LEVELS for op in ("le","ge")}
    scores = []
    for terms in geometry.rules():
        chosen = atoms[terms[0]] if terms else 0
        for atom in terms[1:]:
            chosen &= atoms[atom]
        effects = []
        missed = harm = strict = coarse = 0
        fractions = []
        for name, masks in groups.items():
            s,l,c,k = ((chosen & b).bit_count() for b in masks)
            effects.extend((s,l,c,k))
            if name.startswith("familiar"):
                fractions.append(Fraction(s-l,masks[0].bit_count()))
                strict += s-l
                coarse += c-k
                missed += int(s<=l)+int(c<k)
            else:
                missed += int(l>0)+int(k>0)
                harm += l+k
        rule = geometry.label(terms)
        rank = (missed,harm,-min(fractions),-strict,-coarse,len(terms),rule)
        scores.append((rank,(rule,missed,harm,str(min(fractions)),strict,coarse,*effects),terms))
    scores.sort(key=lambda row:row[0])
    with compressed(out/"scores.csv.gz") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["rule","missed","control_losses","worst_fraction","net_strict","net_coarse",
                         *(f"{name}/{k}" for name in PANELS for k in ("strict_saved","strict_lost","coarse_saved","coarse_lost"))])
        writer.writerows(row for _,row,_ in scores)
    rank, row, terms = scores[0]
    report = dict(rule=row[0],terms=terms,qualified=rank[0]==0,qualified_rules=sum(s[0][0]==0 for s in scores),
                  rules=len(scores),development_cases=sum(json.loads((OLD/(name+".json")).read_text())["cases"] for name in PANELS),
                  replayed_disagreements=len(rows),worst_net_fraction=row[3],
                  panels={name:dict(opportunity=groups[name][0].bit_count(),strict_saved=row[6+4*i],strict_lost=row[7+4*i],
                                     coarse_saved=row[8+4*i],coarse_lost=row[9+4*i]) for i,name in enumerate(PANELS)},
                  files={name:sha(out/name) for name in ("features.csv.gz","scores.csv.gz")},
                  sources={name:sha(Path(__file__).with_name(name)) for name in ("geometry.py","design.py","PROTOCOL.md","training.py")})
    write_json(out/"selection.json",report)
    print(report["rule"],report["qualified_rules"],report["worst_net_fraction"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--extract",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.extract:
        with ProcessPoolExecutor(max_workers=6) as pool, compressed(args.output/"features.csv.gz") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(["panel","center","cell","strict","coarse","prefix_sha256",*geometry.METRICS])
            for block in pool.map(extract_panel,[(name,args.extract) for name in PANELS]):
                writer.writerows(block)
    fit(args.output)
