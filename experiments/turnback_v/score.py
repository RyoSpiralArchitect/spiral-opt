"""Recount all fresh comparisons from group counters and ordered actionable rows."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct

from experiments.affine_finish.common import sha, write_json
from experiments.flank_gate.study import estimate
from experiments.turnback_v import HERE, contrast, design, ledger

DETAIL = struct.Struct("<IBBBB6d")
RESULTS = HERE/"results"
CONTROLS = ("negative","lower_neighbor","left","symmetric","right","upper_neighbor","response","guarded")


def keep(name, r, flags, z, candidate):
    a, b = design.TARGET, 16./8192.
    if name == "negative":
        return True
    if name == "lower_neighbor":
        return a-3*b <= r < a-b
    if name == "left":
        return a-b <= r <= a
    if name == "symmetric":
        return a-b <= r <= a+b
    if name == "right":
        return a <= r <= a+b
    if name == "upper_neighbor":
        return a+b < r <= a+3*b
    if name == "response":
        return design.use(contrast.BASE,r,flags)
    if name == "guarded":
        return contrast.accepts(candidate,r,flags,None if z == -1. else z)
    raise ValueError(name)


def read(folder, panel, n):
    assert n % design.GROUP == 0
    inputs = {ext:folder/(panel+"."+ext) for ext in ("groups","rows")}
    rows = list(DETAIL.iter_unpack(inputs["rows"].read_bytes()))
    by_group = Counter()
    previous = (-1,-1)
    for i, s, pc, vc, flags, r, pred, drop, pg, vg, z in rows:
        assert previous < (i,s) and i < n and s < ledger.SLOTS and flags in (1,3,7,15)
        assert all(map(math.isfinite,(r,pred,drop,pg,vg,z))) and r < 0 and drop > 0 and (z >= 0 or z == -1.)
        assert (ledger.grade(pg),ledger.grade(vg)) == (pc,vc)
        by_group[i//design.GROUP,s] += 1
        previous = i,s
    ordered = hashlib.sha256()
    totals = [[0]*ledger.METRICS for _ in range(ledger.SLOTS)]
    with inputs["groups"].open("rb") as stream:
        for i in range(n//design.GROUP):
            h,*c = ledger.GROUP.unpack(stream.read(ledger.GROUP.size))
            ordered.update(h)
            for s,record in enumerate(totals):
                a = s*ledger.METRICS
                slot = c[a:a+ledger.METRICS]
                assert sum(slot[:4]) == design.GROUP and slot[4] <= sum(slot[:2])
                assert slot[5] == by_group[i,s] and max(slot[4:6]) <= slot[6] <= design.GROUP
                for j,v in enumerate(slot):
                    record[j] += v
        assert not stream.read(1)
    return rows, totals, ordered.hexdigest(), {k:sha(path) for k,path in inputs.items()}


def summarize(rows, slots, totals, n):
    baseline = [sum(totals[s][j] for s in slots) for j in range(ledger.METRICS)]
    domain = [(i,p,v) for i,s,p,v,*_ in rows if s in slots]
    hits = {}
    for name,k in ledger.LEVELS:
        gained = lost = 0
        by_center = Counter()
        for i,p,v in domain:
            if p < k <= v:
                gained += 1
                by_center[i] += 1
            if v < k <= p:
                lost += 1
                by_center[i] -= 1
        net = gained-lost
        sq = sum(x*x for x in by_center.values())
        parent = sum(baseline[k:4])
        hits[name] = dict(parent=parent, hits=parent+net, gained=gained, lost=lost, net=net,
                          squared_center_sum=sq, **estimate(net,sq,n,len(slots)))
    assert hits["strict"]["gained"] <= baseline[4]
    return dict(cases=n*len(slots), targets=baseline[4], changed=len(domain),
                grade_changes=sum(p!=v for _,p,v in domain), **hits)


def gates(primary, all_cases):
    return dict(nonzero_targets=primary["targets"] > 0,
                recovery=10*primary["strict"]["gained"] >= 9*primary["targets"],
                positive_bound=primary["strict"]["ci99"][0] > 0,
                coarse_preserved=all_cases["coarse"]["lost"] == 0,
                strict_preserved=all_cases["strict"]["lost"] == 0)


def score(folder, panel, n):
    lock = RESULTS/"guard-selection.json"
    frozen = json.loads(lock.read_text())
    rule = frozen["diagnostic"]
    assert frozen["base"] == contrast.BASE and frozen["first_selection_sha256"] == sha(RESULTS/"selection.json")
    rows, totals, ordered, hashes = read(folder,panel,n)
    groups = ledger.populations()
    policies = {}
    per_slot = {}
    for name in CONTROLS:
        used = [row for row in rows if keep(name,row[5],row[4],row[-1],rule)]
        policies[name] = {key:summarize(used,slots,totals,n) for key,slots in groups.items()}
        if name == "guarded":
            assert all(keep("response",r[5],r[4],r[-1],rule) for r in used)
        if name in ("response","guarded"):
            by_slot = [[] for _ in totals]
            for row in used:
                by_slot[row[1]].append(row)
            per_slot[name] = [summarize(slot,(s,),totals,n) for s,slot in enumerate(by_slot)]
    before, after = policies["response"], policies["guarded"]
    tradeoff = {}
    for key in groups:
        tradeoff[key] = {k:dict(losses_prevented=before[key][k]["lost"]-after[key][k]["lost"],
                                gains_forgone=before[key][k]["gained"]-after[key][k]["gained"]) for k,_ in ledger.LEVELS}
    checks = gates(after["primary"],after["all"])
    cases, extras = n*ledger.SLOTS, sum(x[6] for x in totals)
    return dict(panel=panel,centers=n,cases=cases,selection_sha256=sha(lock),diagnostic=rule,
                groups=n//design.GROUP,ordered_groups_sha256=ordered,stream_sha256=hashes,
                single_policy_calls=cases*256,extra_comparison_calls=extras,shared_physical_calls=cases*256+extras,
                negative_actions=len(rows),gates=checks,policies=policies,tradeoff=tradeoff,
                per_slot=[dict(slot=i,cell=list(cell),parent_grades=totals[i][:4],distinct=totals[i][6],
                               negative_actions=totals[i][5],response=per_slot["response"][i],
                               guarded=per_slot["guarded"][i]) for i,cell in enumerate(design.CELLS)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("panel",choices=tuple(design.PANELS))
    p.add_argument("out",type=Path)
    a = p.parse_args()
    result = score(a.folder,a.panel,design.PANELS[a.panel][0])
    write_json(a.out,result)
    print(a.panel,result["gates"],result["policies"]["guarded"]["primary"],flush=True)
