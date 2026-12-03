"""Independently score the archived cutoff decisions, raw paid cases and block contrasts."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import product
import json
import math
from operator import ge, gt, le, lt
from pathlib import Path
import platform
import statistics
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.allocation_sweep import relief
from experiments.allocation_sweep import verify as old
from experiments.refinement_sweep import cases
from experiments.terminal_sweep import solver as fixed
from experiments.terminal_sweep import verify_neighbors as previous
from spiral_refine_schedule import run_schedule

PAST = ROOT / "experiments/terminal_sweep/results"
DESIGN = {"screen": {"familiar": (4096, 202612049101), "affine": (4096, 202612049102)},
          "confirm": {"familiar": (32768, 202612049103)},
          "transfer": {"affine": (16384, 202612049104)}}
ROLES = {"legacy": "p12-interleave", "parent": "r-spread-steep-off",
         "t2": "t2-vertex", "t4": "t4-vertex"}
LEVELS = (("primary", 0.01), ("strict", 0.001))
Z95 = 1.959963984540054
require = old.require
OPS = {"ge":ge,"gt":gt,"le":le,"lt":lt}


def decompress_json(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def historical_centers():
    seen, _ = previous.prior_panels(PAST)
    for stage, (domain, count, seed) in previous.SPEC.items():
        blocks = decompress_json(PAST/"neighbors"/stage/"blocks.json.gz")[domain]
        require(blocks == old.archived_draws(count, seed, stage), "prior neighboring panel differs")
        centers = {b["center"] for b in blocks}
        require(len(centers) == count and centers.isdisjoint(seen), "overlapping prior centers")
        seen.update(centers)
    require(len(seen) == 42944, "unexpected historical dataset size")
    return seen


def read_blocks(folder, stage, seen):
    archive = decompress_json(folder/"blocks.json.gz")
    require(set(archive) == set(DESIGN[stage]), "unexpected domains in block manifest")
    for domain, (count, seed) in DESIGN[stage].items():
        split = "confirm" if domain == "familiar" else "transfer"
        require(archive[domain] == old.archived_draws(count,seed,split), "different generated parameters")
        centers = {p["center"] for p in archive[domain]}
        require(len(centers) == count and centers.isdisjoint(seen), "repeated parameter center")
        seen.update(centers)
    return archive


def expected_cells(domain):
    families = old.KNOWN if domain == "familiar" else old.NOVEL
    return list(product(families, (0.015, 0.06), (256, 512)))


def check_numeric(row, role, objective, bounds, minimum, scale):
    x, y, gap = (float(row[f"{role}_{key}"]) for key in ("x","fun","gap"))
    require(all(math.isfinite(v) for v in (x,y,gap)) and bounds[0] <= x <= bounds[1],
            f"invalid returned observation for {role}")
    normalized = (y-minimum)/scale
    require(y == objective(x) and normalized >= -1e-11 and gap == max(0.0, normalized),
            f"returned value or normalized gap mismatch for {role}")
    require(int(row[role+"_physical"]) == int(row["budget"]) and old.check_digest(row[role+"_eval_sha256"]),
            f"cost or evaluation hash mismatch for {role}")
    trace = row[role+"_trace_sha256"]
    require(old.check_digest(trace) if role != "legacy" else not trace, f"bad trace for {role}")
    return [int(gap <= threshold) for _,threshold in LEVELS]


def replay(row, role, rule, objective, bounds, budget, witnesses, feature_values):
    """Run the real independent solver, logging actual callbacks through its normal interface."""
    from experiments.gate_sweep import solver
    paid = []
    def counted(x):
        y = objective(x)
        paid.append((x,y))
        return y
    role_id = rule if role == "winner" else ROLES[role]
    if role == "legacy":
        result = run_schedule(role_id,counted,bounds,budget)
    elif role == "winner":
        result = solver.run_rule(role_id,counted,bounds,budget,capture=True)
    else:
        engine = relief if role == "parent" else fixed
        result = engine.run_rule(role_id,counted,bounds,budget,capture=True)
    data = b"".join(old.PAIR.pack(x,y) for x,y in paid)
    require(result["physical"] == len(paid) == budget and
            old.PAIR.pack(result["x"],result["fun"]) == old.PAIR.pack(float(row[role+"_x"]),float(row[role+"_fun"]))
            and hashlib.sha256(data).hexdigest() == row[role+"_eval_sha256"], f"replay failed for {role_id}")
    require(hashlib.sha256(data[:(budget-48)*16]).hexdigest() == row["scout_sha256"], "common scout failed replay")
    if role != "legacy":
        require(hashlib.sha256(data[:(budget-4)*16]).hexdigest() == row["prefix_sha256"] and
                solver.features(paid[:-4],bounds) == feature_values and result["trace_sha256"] == row[role+"_trace_sha256"],
                f"prefix or trace mismatch for {role_id}")
    if role == "winner":
        require(result["decision_sha256"] == row["decision_sha256"] and
                result["branch_trace_sha256"] == row["branch_trace_sha256"] and
                result["chosen_cutoff"] == int(row["selected_cutoff"]), "gated witness chose a different branch")
    if witnesses is not None:
        witness = witnesses[role]
        equal_record(witness,dict(arm=role_id,x=float(row[role+"_x"]),fun=float(row[role+"_fun"]),
                                  gap=float(row[role+"_gap"]),physical=budget,eval_sha256=row[role+"_eval_sha256"],
                                  trace_sha256=row[role+"_trace_sha256"]),role_id+"/saved example")
        require(witness["observations"] == [list(pair) for pair in paid], f"wrong saved observation stream for {role_id}")
        if role != "legacy":
            require(witness["decisions"] == [list(event) for event in result["trace"]],
                    f"saved decisions differ from replay for {role_id}")


def screen_ranking(tables, rule_ids):
    # All denominators match. Compare exact integer shortfalls with a 1/2000 tolerance.
    def key(arm):
        shortfall = 0
        strict, coarse = [], []
        for records in tables.values():
            me,t2 = records[arm],records[ROLES["t2"]]
            n = me["rows"]
            shortfall = max(shortfall, 2000*(records[ROLES["legacy"]]["primary_hits"]-me["primary_hits"]),
                            2000*(records[ROLES["parent"]]["primary_hits"]-me["primary_hits"]),
                            2000*(t2["primary_hits"]-me["primary_hits"])-n)
            strict.append(me["strict_hits"] - t2["strict_hits"])
            coarse.append(me["primary_hits"] - t2["primary_hits"])
        return shortfall,-min(strict),-sum(strict),-sum(coarse),arm
    possible,eligible = [],[]
    for arm in rule_ids:
        early = sum(records[arm]["early_choices"] for records in tables.values())
        size = sum(records[arm]["rows"] for records in tables.values())
        if 0 < early < size:
            possible.append(arm)
    ranked = sorted(possible,key=key)
    eligible = [arm for arm in ranked if key(arm)[0] == 0]
    require(ranked, "all policies are empirically constant")
    return ranked,eligible


def paired_interval(deltas):
    # Each input integer is net extra successes across the 16 matched conditions in one block.
    average = statistics.mean(deltas)/16
    half = Z95*statistics.stdev(deltas)/(16*math.sqrt(len(deltas)))
    return dict(gain=average,ci95=[average-half,average+half],
                nonzero_blocks=sum(v != 0 for v in deltas))


def equal_record(actual, expected, context):
    if isinstance(expected,dict):
        for k,v in expected.items():
            equal_record(actual[k],v,f"{context}/{k}")
    elif isinstance(expected,list):
        require(len(actual)==len(expected),f"list length differs at {context}")
        for a,v in zip(actual,expected):
            equal_record(a,v,context)
    elif isinstance(expected,float):
        require(math.isclose(actual,expected,rel_tol=1e-11,abs_tol=1e-14),f"number differs at {context}")
    else:
        require(actual==expected,f"different value at {context}")


class BlockContrasts:
    """Retain matched differences per block; family counts and directional discordances are descriptive."""
    def __init__(self):
        self.blocks = defaultdict(list)
        self.current = Counter()
        self.discordant = defaultdict(Counter)
        self.families = defaultdict(Counter)
        self.family_choices = defaultdict(Counter)

    def observe(self,hits,family,cutoff):
        self.family_choices[family][str(cutoff)] += 1
        for level,(name,_) in enumerate(LEVELS):
            for role,arm in ROLES.items():
                delta = hits["winner"][level] - hits[role][level]
                self.current[arm,name] += delta
                self.discordant[arm,name][delta] += 1
                self.families[family][arm,name] += delta

    def end_block(self):
        for k,v in self.current.items():
            self.blocks[k].append(v)
        self.current.clear()

    def report(self):
        return {arm:{name:dict(**paired_interval(self.blocks[arm,name]),
                              wins=self.discordant[arm,name][1],losses=self.discordant[arm,name][-1])
                     for name,_ in LEVELS} for arm in ROLES.values()}

    def strata(self):
        return {f:dict(early_choices=dict(self.family_choices[f]),
                       net_hits_vs_controls={arm:{name:scores[arm,name] for name,_ in LEVELS}
                                             for arm in ROLES.values()}) for f,scores in self.families.items()}


def computed_early(features, clauses):
    return all(OPS[op](features[key],value) for key,op,value in clauses)


def rejected_rules(features, rules):
    # Rules share atomic predicates. Evaluate each distinct test once on this row.
    failed = 0
    for (key,op,value), members in rules.items():
        if not OPS[op](features[key],value):
            failed |= members
    return failed


class ScreenTable:
    """Aggregate equal binary outcomes by action mask before applying the rules."""
    def __init__(self):
        self.choices = Counter()
        self.extra = [Counter(),Counter()]

    def observe(self,mask,hits):
        self.choices[mask] += 1
        for i in (0,1):
            self.extra[i][mask] += hits["t4"][i]-hits["t2"][i]

    def finish(self,table,rules):
        two = table[ROLES["t2"]]
        for i,r in enumerate(rules):
            bit = 1 << i
            table[r] = dict(rows=two["rows"],early_choices=sum(v for m,v in self.choices.items() if m&bit))
            for j,(level,_) in enumerate(LEVELS):
                k = level+"_hits"
                table[r][k] = two[k] + sum(v for m,v in self.extra[j].items() if m&bit)


def register_hits(table,arm,hits,early):
    if arm not in table:
        table[arm] = dict(rows=0,primary_hits=0,strict_hits=0,early_choices=0)
    r = table[arm]
    r["rows"] += 1
    r["primary_hits"] += hits[0]
    r["strict_hits"] += hits[1]
    r["early_choices"] += early


def validate_choice(row,rule,cutoff,feature_values):
    from experiments.gate_sweep import solver
    require(int(row["selected_cutoff"]) == cutoff,"stored decision does not follow frozen predicates")
    branch = f"t{cutoff}"
    for field in ("x","fun","gap","physical","eval_sha256"):
        require(row["winner_"+field] == row[branch+"_"+field], f"gated / fixed arm differ in {field}")
    tags = b"".join(key.encode("ascii")+b"\0"+struct.pack(">d",feature_values[key]) for key in solver.FEATURE_NAMES)
    packet = (b"spiral-opt/gate-sweep/decision/v1\0"+rule.encode("ascii")+b"\0"+
              bytes.fromhex(row["prefix_sha256"])+bytes([cutoff])+tags)
    dec = hashlib.sha256(packet).digest()
    branch_trace = row[branch+"_trace_sha256"]
    combined = hashlib.sha256(b"spiral-opt/gate-sweep/trace/v1\0"+dec+bytes.fromhex(branch_trace)).hexdigest()
    require(dec.hex()==row["decision_sha256"] and row["branch_trace_sha256"]==branch_trace and
            row["winner_trace_sha256"]==combined, "decision hash or selected branch trace differs")


def inspect_domain(rows, blocks, domain, rule, candidate_ids, witness, predicates):
    from experiments.gate_sweep import solver
    cells = expected_cells(domain)
    measured = [*ROLES,"winner"] if rule else list(ROLES)
    summary,groups = {},Counter()
    family_tables = defaultdict(dict)
    family_screens = defaultdict(ScreenTable)
    opportunity = dict(strict_t4_only=0,strict_t2_only=0)
    switches = {f:dict(selected_rescues=0,selected_losses=0) for f in ("overall", *(c[0] for c in cells))}
    screen = ScreenTable()
    comparisons = BlockContrasts()
    replayed_choices = set()
    replays = physical = restore_reads = 0
    for b,block in enumerate(blocks):
        for j,(family,width,budget) in enumerate(cells):
            row = next(rows,None)
            require(row and (row["domain"],int(row["block"]),row["family"],float(row["width"]),int(row["budget"])) ==
                    (domain,b,family,width,budget),f"absent, duplicated or reordered case {domain}/{b}/{j}")
            require(old.check_digest(row["prefix_sha256"]) and old.check_digest(row["scout_sha256"]), "missing paid prefix commitment")
            f = json.loads(row["features"])
            require(set(f)==set(solver.FEATURE_NAMES) and all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in f.values())
                    and f["gain4"]<=f["gain12"]<=f["gain24"]<=1, "invalid observable features")
            objective,bounds,minimum,scale = cases.make_case(block,family,width)
            hits = {r:check_numeric(row,r,objective,bounds,minimum,scale) for r in measured}
            for r in measured:
                arm = rule if r == "winner" else ROLES[r]
                early = r == "t4" or (r=="winner" and int(row["selected_cutoff"])==4)
                for counts in (summary,family_tables[family]):
                    register_hits(counts,arm,hits[r],int(early))
            physical += len(measured)*budget
            change = hits["t4"][1]-hits["t2"][1]
            if change:
                opportunity["strict_t4_only" if change>0 else "strict_t2_only"] += 1
            cut = None
            if rule:
                cut = 4 if computed_early(f,solver.RULES[rule]) else 2
                validate_choice(row,rule,cut,f)
                restore_reads += (budget-4) if cut==4 else 0
                require(not row["early_mask"],"unlocked policies present on holdout")
                comparisons.observe(hits,family,cut)
                if cut==4 and change:
                    key = "selected_rescues" if change>0 else "selected_losses"
                    switches["overall"][key] += 1
                    switches[family][key] += 1
            else:
                mask = int(row["early_mask"],16)
                require(0<=mask<1<<len(candidate_ids) and not any(row[field] for field in
                        ("selected_cutoff","decision_sha256","branch_trace_sha256")),"unexpected screen decision")
                failed = rejected_rules(f,predicates)
                require(mask == ((1<<len(candidate_ids))-1)^failed, "wrong screen rule mask")
                screen.observe(mask,hits)
                family_screens[family].observe(mask,hits)
            captured = b == 0 and j == 0
            if captured or (b in (0,len(blocks)-1) and j in (0,5,10,15)) or (rule and cut not in replayed_choices):
                for r in measured:
                    replay(row,r,rule,objective,bounds,budget,witness["arms"] if captured else None,f)
                    replays += 1
                replayed_choices.add(cut)
            groups[family] += 1
        if rule:
            comparisons.end_block()
    if not rule:
        screen.finish(summary,candidate_ids)
        for family, table in family_tables.items():
            family_screens[family].finish(table,candidate_ids)
    return summary, family_tables, comparisons, switches, opportunity, dict(cases=sum(groups.values()),paid_calls=physical,measured_roles=measured,
                                     numerical_replays=replays,observed_restore_reads=restore_reads)


def check_table(published, computed):
    require(set(computed) == set(published),"different scored policies")
    for arm, metrics in computed.items():
        rows = metrics["rows"]
        equal_record(published[arm],dict(**metrics,target_rate=metrics["primary_hits"]/rows,
                                        strict_rate=metrics["strict_hits"]/rows),arm)


def audit_stage(folder,stage,seen,selection):
    from experiments.gate_sweep import solver
    summary_path = folder/"summary.json"
    summary = json.loads(summary_path.read_text())
    new = read_blocks(folder,stage,seen)
    raw, examples_path = folder/"cases.csv.gz", folder/"examples.json.gz"
    compressed = (folder/"blocks.json.gz").read_bytes()
    require(summary["raw_sha256"] == old.file_hash(raw) and
            summary["blocks_sha256"] == hashlib.sha256(gzip.decompress(compressed)).hexdigest() and
            summary["examples_sha256"] == old.file_hash(examples_path), "archive checksum mismatch")
    source = summary["source_sha256"]
    required = {"experiments/gate_sweep/solver.py","experiments/gate_sweep/study.py",
                "experiments/allocation_sweep/relief.py","experiments/allocation_sweep/solver.py",
                "experiments/allocation_sweep/study.py","experiments/refinement_sweep/cases.py",
                "experiments/strategy_sweep/panel.py","experiments/terminal_sweep/solver.py",
                "experiments/terminal_sweep/study.py","spiral_refine.py","spiral_refine_schedule.py"}
    require(set(source)>=required and all(old.file_hash(ROOT/f)==digest for f,digest in source.items()),
            "unexpected measured source hashes")
    rule_ids = sorted(solver.RULES)
    rule = None if selection is None else selection["winner"]
    need_lock = None if selection is None else selection["summary_sha256"]
    expected = dict(stage=stage, blocks=sum(len(blocks) for blocks in new.values()),
                    domain_blocks={d:len(b) for d,b in new.items()},
                    seeds={d:seed for d,(_,seed) in DESIGN[stage].items()}, selection_sha256=need_lock,
                    rule_ids=rule_ids,primary=.01,strict=.001,errors=0,interrupted=None)
    equal_record(summary,expected,"manifest")
    examples = decompress_json(examples_path)
    require(set(examples)==set(new) and set(summary["domains"])==set(new),"unexpected domains")
    preds = defaultdict(int)
    for i,arm in enumerate(rule_ids):
        for test in solver.RULES[arm]:
            preds[test] |= 1 << i
    tables = {}
    audits = {}
    with gzip.open(raw,"rt") as stream:
        rows = csv.DictReader(stream)
        for domain in DESIGN[stage]:
            family, width, budget = expected_cells(domain)[0]
            witness = examples[domain]
            equal_record(witness,dict(domain=domain,block=0,family=family,width=width,budget=budget),"witness")
            require(set(witness["arms"])==set(ROLES)|({"winner"} if rule else set()), "wrong witness arms")
            table,families,contrasts,switches,opportunity,meta = inspect_domain(
                rows,new[domain],domain,rule,rule_ids,witness,preds)
            tables[domain] = table
            check_table(summary["domains"][domain],table)
            for f,values in families.items():
                check_table(summary["families"][f],values)
            equal_record(summary["strict_opportunities"][domain],opportunity,domain+"/opportunities")
            audits[domain] = dict(**meta,strict_opportunities=opportunity)
            if rule:
                paired = contrasts.report()
                for arm,levels in paired.items():
                    for key,item in levels.items():
                        clean = {k:item[k] for k in ("gain","ci95","nonzero_blocks")}
                        equal_record(summary["paired"][arm][key],clean,domain+"/"+arm+"/"+key)
                equal_record(summary["strict_switches"],switches,domain+"/strict switches")
                checks = dict(equal_cost_and_trace=True,
                              strict_lower_positive_vs_t2=paired[ROLES["t2"]]["strict"]["ci95"][0]>0,
                              primary_lower_positive_vs_legacy=paired[ROLES["legacy"]]["primary"]["ci95"][0]>0,
                              primary_at_least_parent=table[rule]["primary_hits"]>=table[ROLES["parent"]]["primary_hits"],
                              primary_lower_above_margin_vs_t2=paired[ROLES["t2"]]["primary"]["ci95"][0]>-.0005)
                gate = dict(checks=checks,passed=all(checks.values()))
                equal_record(summary["gate"],gate,domain+"/gate")
                audits[domain].update(paired=paired,gate=gate,family_differences=contrasts.strata())
        require(next(rows,None) is None,"unpaired trailing rows")
    if not rule:
        ranked,eligible = screen_ranking(tables,rule_ids)
        equal_record(summary,dict(winner=ranked[0],ranked=ranked,eligible=eligible,fallback=not eligible,
                                  constant_rules=sorted(set(rule_ids)-set(ranked))),"selection")
    else:
        require(summary["winner"]==rule,"selected a different holdout winner")
    n = sum(meta["cases"] for meta in audits.values())
    total_calls = sum(meta["paid_calls"] for meta in audits.values())
    equal_record(summary,dict(matched_cases=n, physical_runs=(5 if rule else 4)*n,paid_objective_calls=total_calls,
                              offline_policy_scores=0 if rule else n*len(rule_ids),common_prefix_case_checks=n,
                              deployed_identity_checks=n if rule else 0),"accounting")
    return dict(stage=stage,winner=summary["winner"],selection_sha256=need_lock,summary_sha256=old.file_hash(summary_path),
                raw_sha256=summary["raw_sha256"],blocks_sha256=summary["blocks_sha256"],examples_sha256=summary["examples_sha256"],
                domains=audits,matched_cases=n,physical_runs=summary["physical_runs"],paid_calls=total_calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path,help="root containing screen, confirm and transfer stage directories")
    parser.add_argument("--through",choices=DESIGN,default="transfer",help="last stage to audit")
    parser.add_argument("--write",type=Path,help="create a new machine-readable verification record")
    args = parser.parse_args()
    seen = historical_centers()
    reports = []
    for stage in DESIGN:
        result = audit_stage(args.results/stage,stage,seen,None if stage=="screen" else reports[0])
        reports.append(result)
        if stage==args.through:
            break
    output = json.dumps(dict(python=platform.python_version(),platform=platform.platform(),prior_centers=42944,
                             new_centers=len(seen)-42944,stages=reports,
                             verifier_sha256=old.file_hash(Path(__file__))),indent=2,allow_nan=False)+"\n"
    if args.write:
        with args.write.open("x") as f:
            f.write(output)
    print(output,end="")


if __name__ == "__main__":
    main()
