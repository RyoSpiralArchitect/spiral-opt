"""Execute the single locked geometry-and-progress gate and four fixed controls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.gate_sweep import study as first
from experiments.gate_sweep.followup import fit, policy


DOMAINS = {"confirm":"familiar","transfer":"affine"}
ROLES = (*first.FIXED, "winner")
FEATURES = policy.original.FEATURE_NAMES
LEVELS = (("primary",.01),("strict",.001))
Z = 2.5758293035489004
SOURCES = (*fit.SOURCES,"experiments/gate_sweep/followup/study.py")
FIELDS = ("block","family","width","budget","cutoff",*FEATURES,
          *(f"{r}_{k}" for r in ROLES for k in ("x","fun","gap","physical")), "case_sha256")


def draw(domain):
    n, seed = fit.SEEDS[domain]
    kind = "confirm" if domain == "familiar" else "transfer"
    cases = first.common.cases
    with patch.dict(cases.SIZES,{kind:n}), patch.dict(cases.SPLIT_SEEDS,{kind:seed}):
        return cases.make_blocks(kind)


def compact(row, winner):
    """Keep final outcomes and commit every arm's ordered evaluation and decision hashes."""
    out = {k:row[k] for k in ("block","family","width","budget")}
    out["cutoff"] = row["selected_cutoff"]
    out.update(json.loads(row["features"]))
    header = [row["domain"],row["block"],row["family"],row["width"],row["budget"],winner,out["cutoff"]]
    h = hashlib.sha256(b"spiral-opt/gate-followup/case/v1\0"+first.canonical(header).encode()+b"\0")
    for k in ("scout_sha256","prefix_sha256","decision_sha256","branch_trace_sha256"):
        h.update(bytes.fromhex(row[k]))
    for r in ROLES:
        for k in ("x","fun","gap","physical"):
            out[f"{r}_{k}"] = row[f"{r}_{k}"]
        h.update(struct.pack(">dddI", *(out[f"{r}_{k}"] for k in ("x","fun","gap","physical"))))
        for k in ("eval_sha256","trace_sha256"):
            value = row[f"{r}_{k}"]
            h.update(bytes.fromhex(value) if value else bytes(32))
    out["case_sha256"] = h.hexdigest()
    return out


def execute(job):
    domain, block, winner = job
    # The worker has a private interpreter. Reuse the first study's per-arm
    # accounting and full-history comparison with the new decision function.
    with patch.object(first,"solver",policy):
        rows, example = first.execute((domain,block,winner))
    return [compact(r,winner) for r in rows], example


def interval(deltas):
    n, total = len(deltas), sum(deltas)
    mean = total/(n*16)
    se = math.sqrt((n*sum(d*d for d in deltas)-total**2)/(n*n*(n-1)))/16
    return dict(gain=mean,ci99=[mean-Z*se,mean+Z*se],nonzero_blocks=sum(d!=0 for d in deltas))


def group(bucket):
    return {k:bucket[k] for k in ("cases","early","rescues","losses","t4_only","t2_only")}


class Counts:
    def __init__(self,domain):
        self.paid = self.rows = 0
        self.hits = {r:dict.fromkeys((k for k,_ in LEVELS),0) for r in ROLES}
        self.families = {f:Counter() for f,_,_ in first.terminal.cells_for(domain)}
        self.overall = Counter()
        self.vectors = {(r,k):[] for r in first.FIXED for k,_ in LEVELS}

    def block(self,rows):
        sums = Counter()
        for row in rows:
            hits = {r:{k:row[f"{r}_gap"]<=t for k,t in LEVELS} for r in ROLES}
            for r in ROLES:
                for k,_ in LEVELS:
                    self.hits[r][k] += hits[r][k]
                    if r != "winner":
                        sums[r,k] += int(hits["winner"][k])-int(hits[r][k])
            early = row["cutoff"] == 4
            difference = int(hits["t4"]["strict"]) - int(hits["t2"]["strict"])
            for table in (self.overall,self.families[row["family"]]):
                table.update(cases=1,early=early,rescues=early and difference>0,losses=early and difference<0,
                             t4_only=difference>0,t2_only=difference<0)
            self.paid += sum(row[f"{r}_physical"] for r in ROLES)
            self.rows += 1
        for pair, vector in self.vectors.items():
            vector.append(sums[pair])

    def report(self):
        paired = {r:{k:interval(self.vectors[r,k]) for k,_ in LEVELS} for r in first.FIXED}
        checks = dict(strict_lower_positive_vs_t2=paired["t2"]["strict"]["ci99"][0]>0,
                      coarse_lower_positive_vs_legacy=paired["legacy"]["primary"]["ci99"][0]>0,
                      coarse_point_at_least_parent=paired["parent"]["primary"]["gain"]>=0,
                      coarse_lower_above_margin_vs_t2=paired["t2"]["primary"]["ci99"][0]>-.0005)
        return dict(matched_cases=self.rows,physical_runs=self.rows*len(ROLES),paid_objective_calls=self.paid,
                    hits=self.hits,paired=paired,routing=group(self.overall),
                    families={f:group(t) for f,t in self.families.items()},checks=checks,passed=all(checks.values()))


def run(stage,output,workers,selection,expected):
    if workers < 1:
        raise ValueError("workers must be positive")
    winner = fit.load_lock(selection,expected)
    domain = DOMAINS[stage]
    blocks = draw(domain)
    output.mkdir(parents=True,exist_ok=False)
    archive = first.canonical({domain:blocks})
    with first.common.compressed(output/"blocks.json.gz") as f:
        f.write(archive)
    counts = Counts(domain)
    raw = output/"cases.csv.gz"
    design = first.terminal.cells_for(domain)
    examples = []
    window = max(16,workers*8)
    with first.common.compressed(raw) as f, ProcessPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(f,FIELDS,lineterminator="\n")
        writer.writeheader()
        for offset in range(0,len(blocks),window):
            batch = blocks[offset:offset+window]
            jobs = ((domain,b,winner) for b in batch)
            for b,(rows,example) in zip(batch,pool.map(execute,jobs)):
                if len(rows)!=16 or any((r["block"],r["family"],r["width"],r["budget"]) != (b["id"],*cell)
                                        for r,cell in zip(rows,design)):
                    raise ValueError("wrong matched case sequence")
                writer.writerows(rows)
                counts.block(rows)
                if example:
                    examples.append(example)
            if offset//window % max(1,len(blocks)//(12*window))==0:
                print(f"{stage}: {counts.rows} matched cases",flush=True)
    if counts.rows!=len(blocks)*16 or len(examples)!=1:
        raise ValueError("incomplete stage")
    with first.common.compressed(output/"examples.json.gz") as f:
        f.write(first.canonical(examples))
    summary = dict(stage=stage, domain=domain, blocks=len(blocks),seed=fit.SEEDS[domain][1],
                   winner=winner,selection_sha256=expected,errors=0,
                   blocks_sha256=hashlib.sha256(archive.encode()).hexdigest(),raw_sha256=fit.sha(raw),
                   examples_sha256=fit.sha(output/"examples.json.gz"),source_sha256={p:fit.sha(ROOT/p) for p in SOURCES},
                   python=platform.python_version(),platform=platform.platform(),workers=workers,**counts.report())
    with (output/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print(f"{stage} complete: {counts.rows} matched cases, {counts.paid} paid calls",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=DOMAINS)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--selection",type=Path,required=True)
    p.add_argument("--selection-sha256",required=True)
    a=p.parse_args()
    run(a.stage,a.output,a.workers,a.selection,a.selection_sha256)
