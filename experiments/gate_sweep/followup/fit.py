"""Select one observation-only gate from the previous study's fully observed two-action outcomes."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.gate_sweep import study as previous
from experiments.gate_sweep.followup import policy


SEEDS = {"familiar": (65536, 202612049201), "affine": (32768, 202612049202)}
DOMAINS = tuple(SEEDS)
# Cases per development domain: 36,864 familiar blocks and 20,480 affine blocks.
DENOM = {"familiar": 589824, "affine": 327680}
RATE_WEIGHT = {"familiar": 5, "affine": 9}
FIELDS = ("stage", "domain", "block", "family", "width", "budget", "coarse", "strict", "features")
SOURCES = (*previous.SOURCES, "experiments/gate_sweep/followup/policy.py", "experiments/gate_sweep/followup/fit.py")
PRIOR = ROOT / "experiments/gate_sweep/results"
sha = previous.common.sha


def extract(source, target):
    counts = {d: 0 for d in DOMAINS}
    with previous.common.compressed(target) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for stage in ("screen", "confirm", "transfer"):
            folder = source / stage
            expected = json.loads((PRIOR/stage/"summary.json").read_text())
            path = folder / "cases.csv.gz"
            if sha(path) != expected["raw_sha256"]:
                raise ValueError(f"{stage} first-study data hash mismatch")
            n = 0
            with gzip.open(path, "rt", newline="") as raw:
                for row in csv.DictReader(raw):
                    t2, t4 = float(row["t2_gap"]), float(row["t4_gap"])
                    delta = [(t4<=q) - (t2<=q) for q in (0.01,0.001)]
                    counts[row["domain"]] += 1
                    n += 1
                    if any(delta):
                        item = {key: row[key] for key in ("domain","block","family","width","budget","features")}
                        writer.writerow(dict(stage=stage, coarse=delta[0], strict=delta[1], **item))
            if n != expected["matched_cases"]:
                raise ValueError("incomplete development stage")
    if counts != DENOM:
        raise ValueError("unexpected development population")


def evaluate(rows):
    region_masks = dict.fromkeys(policy.REGIONS, 0)
    # A bit marks a case. A gate is the union of the masks for its enabled regions.
    masks = {(domain, fold, k, sign): 0 for domain in DOMAINS for fold in range(4)
             for k in ("coarse","strict") for sign in (-1,1)}
    for index, row in enumerate(rows):
        bit = 1 << index
        domain, fold = row["domain"], int(row["block"])%4
        values = json.loads(row["features"])
        for name, clauses in policy.REGIONS.items():
            if policy.in_region(clauses,values):
                region_masks[name] |= bit
        for k in ("coarse","strict"):
            sign = int(row[k])
            if sign:
                masks[domain,fold,k,sign] |= bit

    def net(chosen, domain, fold, level):
        return ((chosen & masks[domain,fold,level,1]).bit_count()
                - (chosen & masks[domain,fold,level,-1]).bit_count())

    table = []
    for regions in policy.candidates():
        group = region_masks[regions[0]]
        if len(regions) == 2:
            group |= region_masks[regions[1]]
        folds, totals, coarse = [], [], []
        for domain in DOMAINS:
            ds = [net(group,domain,f,"strict") for f in range(4)]
            folds.extend(RATE_WEIGHT[domain]*v for v in ds)
            totals.append(RATE_WEIGHT[domain]*sum(ds))
            coarse.append(sum(net(group,domain,f,"coarse") for f in range(4)))
        num_clauses = sum(len(policy.REGIONS[name]) for name in regions)
        rule = "__or__".join(regions)
        key = (min(coarse)<0,-min(folds),-min(totals),-sum(totals),num_clauses,rule)
        table.append((key,coarse,folds))
    table.sort(key=lambda row:row[0])
    return table


def fit(differences, output):
    with gzip.open(differences, "rt", newline="") as raw:
        rows = list(csv.DictReader(raw))
    ranked = evaluate(rows)
    (fails, _, _, _, _, winner), coarse, folds = ranked[0]
    if fails or min(folds) <= 0:
        raise ValueError("no policy achieved the prospective development checks")
    output.mkdir(parents=True,exist_ok=False)
    ranking = output/"ranking.csv.gz"
    with previous.common.compressed(ranking) as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(("rank","rule","coarse_eligible","conditions","familiar_delta_01","affine_delta_01",
                         *(f"{d}_fold{j}_delta_001" for d in DOMAINS for j in range(4))))
        for i,(key,coarse_gains,fold_gains) in enumerate(ranked,1):
            strict = [v//RATE_WEIGHT[DOMAINS[j//4]] for j,v in enumerate(fold_gains)]
            writer.writerow((i,key[-1],int(not key[0]),key[-2],*coarse_gains,*strict))
    result = dict(winner=winner,clauses=policy.clauses_for(winner),policies=len(ranked),
                  coarse_eligible=sum(not c[0][0] for c in ranked), development_cases=DENOM,
                  differing_rows=len(rows),coarse_gain=dict(zip(DOMAINS,coarse)),
                  strict_gain_by_fold={d:[x//RATE_WEIGHT[d] for x in folds[4*i:4*i+4]]
                                       for i,d in enumerate(DOMAINS)},
                  differences_sha256=sha(differences),ranking_sha256=sha(ranking),
                  source_sha256={p:sha(ROOT/p) for p in SOURCES},
                  previous_raw_sha256={s:json.loads((PRIOR/s/"summary.json").read_text())["raw_sha256"]
                                       for s in ("screen","confirm","transfer")})
    with (output/"selection.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(winner,result["strict_gain_by_fold"],flush=True)


def load_lock(path, expected_hash):
    if sha(path) != expected_hash:
        raise ValueError("wrong locked rule digest")
    data = json.loads(path.read_text())
    if (data["source_sha256"] != {p:sha(ROOT/p) for p in SOURCES} or
            data["clauses"] != json.loads(json.dumps(policy.clauses_for(data["winner"])))):
        raise ValueError("locked solver, development source or rule mismatch")
    return data["winner"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    for name in ("extract","fit"):
        p = commands.add_parser(name)
        p.add_argument("input",type=Path)
        p.add_argument("output",type=Path)
    args = parser.parse_args()
    (extract if args.mode=="extract" else fit)(args.input,args.output)
