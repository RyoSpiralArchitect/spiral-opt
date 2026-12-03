"""Audit the frozen T1-T4 neighbors and paired block inference on the measurement host."""
import argparse
from array import array
import csv
import gzip
import hashlib
from itertools import groupby, product
import json
import math
from pathlib import Path
import platform
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.terminal_sweep import verify as main
from experiments.allocation_sweep import verify as old
from experiments.refinement_sweep import cases

CONTROLS = main.CONTROLS
T2 = "t2-vertex"
CUT = {f"t{k}-vertex":k for k in range(1,5)}
ARMS = (*CONTROLS,*CUT)
SPEC = {"confirm":("familiar",4096,202612048201), "transfer":("affine",2048,202612048202)}
SEED = 202612048211
DRAW_COUNT = 5000
require = old.require


def prior_panels(root):
    seen = main.historical_centers()
    for stage in main.DESIGN:
        folder = root / stage
        summary = json.loads((folder/"summary.json").read_text())
        main.panels(stage,folder,seen,summary)
    lock = root/"screen"/"summary.json"
    require(json.loads(lock.read_text())["winner"] == T2 and len(seen)==36800, "unexpected original screen or cohorts")
    return seen, old.file_hash(lock)


def numerical(row, block, cell, prefixes):
    from experiments.terminal_sweep import neighbors, solver
    arm, (family,width,budget) = row["arm"], cell
    fn,bounds,_,_ = cases.make_case(block,family,width)
    paid = bytearray()
    def counted(x):
        y = fn(x)
        paid.extend(old.PAIR.pack(x,y))
        return y
    if arm == main.BASE:
        result = main.run_schedule(arm,counted,bounds,budget)
    elif arm == main.PARENT:
        result = main.relief.run_rule(arm,counted,bounds,budget,capture=True)
    elif arm in solver.RULES:
        # T2 and T4 are also witnessed directly with the original frozen registry.
        result = solver.run_rule(arm,counted,bounds,budget,capture=True)
    else:
        result = neighbors.run_vertex(CUT[arm],counted,bounds,budget,capture=True)
    require(result["physical"] == int(row["physical"]) == len(paid)//16 and
            old.PAIR.pack(result["x"],result["fun"]) == old.PAIR.pack(float(row["x"]),float(row["fun"])) and
            hashlib.sha256(paid).hexdigest() == row["evaluations_sha256"], "numerical replay mismatch")
    if arm != main.BASE:
        kernel = main.relief if arm == main.PARENT else solver
        require(kernel.trace_digest(arm,bounds,budget,result["trace"]) == row["trace_sha256"],
                "numerical decision replay mismatch")
    for k, dig in (prefixes.items() if arm == main.PARENT else [(CUT[arm],row["prefix_sha256"])] if arm in CUT else []):
        require(hashlib.sha256(paid[:(budget-k)*16]).hexdigest()==dig, "numerical cutoff replay mismatch")


def interval(ordered,p):
    def q(level):
        i = level*(len(ordered)-1)
        a,b = math.floor(i), math.ceil(i)
        return ordered[a] + (i-a)*(ordered[b]-ordered[a])
    return [q(p),q(1-p)]


def inference(records,n,cells,saved):
    contrasts = [(a,r) for a in CUT for r in (*CONTROLS,T2) if a!=r]
    columns, draws, clean = {}, {}, {}
    for arm,ref in contrasts:
        levels = {}
        clean.setdefault(arm,{})[ref] = levels
        for key,threshold in old.LEVELS:
            changes = [int(x<=threshold)-int(y<=threshold) for x,y in zip(records[arm].gaps,records[ref].gaps)]
            col = tuple(sum(changes[i:i+cells]) for i in range(0,len(changes),cells))
            columns[arm,ref,key] = col
            draws[arm,ref,key] = []
            levels[key] = dict(gain=sum(changes)/(n*cells),wins=changes.count(1),losses=changes.count(-1))
    rng = random.Random(SEED)
    # Each contrast sees exactly the same bootstrap draw of entire case blocks.
    for _ in range(DRAW_COUNT):
        picks = [rng.randrange(n) for i in range(n)]
        for key,col in columns.items():
            draws[key].append(sum(col[i] for i in picks)/(n*cells))
    for (arm,ref,key),values in draws.items():
        values.sort()
        item = clean[arm][ref][key]
        item["ci95"] = interval(values,.025)
        if ref == T2 and key == "strict":
            item["ci_bonferroni"] = interval(values,.05/12)
        published = saved[arm][ref][key]
        require(math.isclose(published["gain"],item["gain"],abs_tol=1e-13) and
                all(len(published[k])==2 and all(math.isclose(a,b,abs_tol=1e-13)
                    for a,b in zip(item[k],published[k])) for k in item if k.startswith("ci")), "wrong bootstrap contrast")
    return clean


def compare_metrics(records, tails, ids, expected, arm):
    result = old.check_metrics(records,ids,expected)
    for k,count in (("target_rate","primary_hits"),("strict_rate","strict_hits")):
        require(expected[k] == result[count]/len(ids), "incorrect rate")
    if arm in CUT:
        for k,col in zip(("terminal_explore","terminal_polish","parent_terminal_explore"),tails):
            require(math.isclose(expected[f"mean_{k}_calls"],sum(col[i] for i in ids)/len(ids),abs_tol=1e-13),
                    "bad terminal allocation summary")


def stage_audit(folder,stage,seen,lock):
    from experiments.terminal_sweep import solver
    domain,n,seed = SPEC[stage]
    summary_path = folder/"summary.json"
    s = json.loads(summary_path.read_text())
    require(s["stage"]==stage and s["winner"]==T2 and s["selection_sha256"]==lock and s["domain_blocks"]=={domain:n} and
            s["seeds"]=={domain:seed} and s["blocks"]==n and not s["errors"] and not s["interrupted"] and
            s["bootstrap_seed"]==SEED and s["bootstrap_draws"]==DRAW_COUNT and s["neighbor_contrasts_in_family"]==6 and
            s["strict_neighbor_quantiles"]==[.05/12,1-.05/12] and
            (s["primary"],s["strict"])==(.01,.001), "invalid stage manifest or selection link")
    require(s["raw_sha256"]==old.file_hash(folder/"trials.csv.gz") and
            s["examples_sha256"]==old.file_hash(folder/"examples.json.gz"), "archive hash mismatch")
    required = {"experiments/terminal_sweep/solver.py","experiments/terminal_sweep/study.py",
                "experiments/terminal_sweep/neighbors.py","experiments/allocation_sweep/relief.py",
                "experiments/allocation_sweep/solver.py","experiments/refinement_sweep/cases.py",
                "spiral_refine.py","spiral_refine_schedule.py","experiments/strategy_sweep/panel.py"}
    require(required <= s["source_sha256"].keys() and all(old.file_hash(ROOT/f)==h for f,h in s["source_sha256"].items()),
            "changed measurement source")
    block_data = gzip.decompress((folder/"blocks.json.gz").read_bytes())
    blocks = old.archived_draws(n,seed,stage)
    require(hashlib.sha256(block_data).hexdigest()==s["blocks_sha256"] and json.loads(block_data)=={domain:blocks},
            "native blocks differ from archive")
    centers = {x["center"] for x in blocks}
    require(len(centers)==n and seen.isdisjoint(centers), "reused centers")
    seen.update(centers)
    families = old.NOVEL if stage=="transfer" else old.KNOWN
    cells = list(product(families,(.015,.06),(256,512)))
    nc = len(cells)
    size = n*nc
    records = {a:old.Records(n,cells) for a in ARMS}
    tails = {a:[array("B",[0])*size for _ in range(3)] for a in CUT}
    examples = json.loads(gzip.decompress((folder/"examples.json.gz").read_bytes()))
    require(set(examples)=={domain} and set(examples[domain])==set(ARMS),"missing recorded decision examples")
    groups = paid = replays = 0
    keys = lambda r:(r["domain"],int(r["block"]),r["family"],float(r["width"]),int(r["budget"]))
    with gzip.open(folder/"trials.csv.gz","rt") as stream:
        for (d,b,f,w,budget),rows in groupby(csv.DictReader(stream),keys):
            batch = list(rows)
            group = {r["arm"]:r for r in batch}
            cell = (f,w,budget)
            require(d==domain and 0<=b<n and len(batch)==len(ARMS) and set(group)==set(ARMS),"incomplete paired case")
            i = b*nc+cells.index(cell)
            base, parent = (group[a] for a in CONTROLS)
            fields = parent["parent_prefixes"].split("|")
            prefixes = {int(k):h for k,h in (v.split("=") for v in fields)}
            require(len(fields)==4 and set(prefixes)==set(CUT.values()) and all(old.check_digest(h) for h in prefixes.values()),
                    "incomplete cutoff evidence from parent")
            for a,r in group.items():
                records[a].add(i,r,blocks[b],cell)
                require(r["physical"]==base["physical"] and r["scout_sha256"]==base["scout_sha256"] and
                        r["scout_gap"]==base["scout_gap"], "different cost or common scout")
                paid += int(r["physical"])
                if a in CUT:
                    k = CUT[a]
                    x,y,z = (int(r[k]) for k in ("terminal_explore_calls","terminal_polish_calls","parent_terminal_explore_calls"))
                    require(int(r["cutoff"])==k and r["prefix_sha256"]==prefixes[k] and 0<=x<=int(r["explore_calls"])
                            and 0<=y<=int(r["polish_calls"]) and x+y==max(0,int(r["physical"])-(budget-k)) and 0<=z<=x+y,
                            "bad terminal window or changed pre-cutoff observation")
                    for col,v in zip(tails[a],(x,y,z)):
                        col[i]=v
                if i==0:
                    ex = examples[domain][a]
                    data = b"".join(old.PAIR.pack(*p) for p in ex["evaluations"])
                    require((ex["block"],ex["family"],ex["width"],ex["budget"])==(b,f,w,budget) and
                            hashlib.sha256(data).hexdigest()==ex["evaluations_sha256"]==r["evaluations_sha256"]
                            and ex["trace_sha256"]==r["trace_sha256"],"bad recorded observations")
                    if a!=main.BASE:
                        kernel = main.relief if a==main.PARENT else solver
                        _,bounds,_,_ = cases.make_case(blocks[b],f,w)
                        require(kernel.trace_digest(a,bounds,budget,ex["decisions"])==r["trace_sha256"] and
                                data==b"".join(old.PAIR.pack(*e[-2:]) for e in ex["decisions"]), "bad decision archive")
                if b in (0,n-1) and cell in (cells[0],cells[-1]):
                    numerical(r,blocks[b],cell,prefixes)
                    replays += 1
            groups += 1
    require(groups==size and s["rows"]==groups*len(ARMS) and s["paid_objective_calls"]==paid and
            s["exact_prefix_checks"]==size*len(CUT) and s["paired_cost_mismatches"]=={a:0 for a in ARMS if a!=main.BASE},
            "incorrect coverage, cost or prefix totals")
    for a,rec in records.items():
        require(all(rec.calls),"missing case")
        for overall in (s["overall"],s["domains"][domain]):
            compare_metrics(rec,tails.get(a),range(size),overall[a],a)
        for j,(f,w,budget) in enumerate(cells):
            compare_metrics(rec,tails.get(a),range(j,size,nc),s["cells"][f"{f}/{w}/{budget}"][a],a)
        for f in families:
            ids = [i for i in range(size) if cells[i%nc][0]==f]
            compare_metrics(rec,tails.get(a),ids,s["families"][f][a],a)
    paired = inference(records,n,nc,s["paired"])
    legacy,parent = (paired[T2][ref] for ref in CONTROLS)
    checks = dict(equal_cost_each_pair=True, primary_positive_vs_legacy=legacy["primary"]["gain"]>0,
                  primary_lower_positive_vs_legacy=legacy["primary"]["ci95"][0]>0,
                  primary_within_quarter_point_of_parent=(400*(s["overall"][T2]["primary_hits"] -
                                                              s["overall"][main.PARENT]["primary_hits"])>=-size),
                  strict_positive_vs_legacy=legacy["strict"]["gain"]>0,strict_lower_positive_vs_legacy=legacy["strict"]["ci95"][0]>0)
    require(s["legacy_gate"]==dict(checks=checks,passed=all(checks.values())), "wrong legacy gate")
    checks.update(strict_positive_vs_parent=parent["strict"]["gain"]>0,
                  strict_lower_positive_vs_parent=parent["strict"]["ci95"][0]>0)
    require(s["gate"]==dict(checks=checks,passed=all(checks.values())), "wrong joint gate")
    return dict(stage=stage,domain=domain,blocks=n,rows=s["rows"],physical_calls=paid,matched_case_groups=groups,
                prefix_checks=size*len(CUT),numerical_witnesses=replays,summary_sha256=old.file_hash(summary_path),
                raw_sha256=s["raw_sha256"],blocks_sha256=s["blocks_sha256"],examples_sha256=s["examples_sha256"],
                source_sha256=s["source_sha256"],selection_sha256=lock,paired=paired,gate=s["gate"]["passed"],
                legacy_gate=s["legacy_gate"]["passed"])


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("main_results",type=Path)
    p.add_argument("neighbor_results",type=Path)
    p.add_argument("--write",type=Path,help="create a new JSON audit")
    args = p.parse_args()
    seen,lock = prior_panels(args.main_results)
    before = len(seen)
    stages = [stage_audit(args.neighbor_results/stage,stage,seen,lock) for stage in SPEC]
    result = dict(python=platform.python_version(),platform=platform.platform(),prior_centers=before,
                  new_centers=len(seen)-before,stages=stages,verification_source_sha256=old.file_hash(Path(__file__)))
    output = json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.write:
        with args.write.open("x") as f:
            f.write(output)
    print(output,end="")


if __name__=="__main__":
    run()
