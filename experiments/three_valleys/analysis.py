"""Read every compact paired case, pair by center, and select independent public replays."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.affine_finish.common import sha, write_json
from experiments.flank_gate.study import estimate
from experiments.three_valleys.design import cells, PANELS

ROLES = ("t2", "t4", "parent", "v", "height", "three")
TARGETS = (("coarse", 1), ("strict", 2))


def bounds_check(groups, domain):
    def pair(group, target, ref):
        return groups[group][target]["against"][ref]
    def lo(group, target, ref):
        return pair(group, target, ref)["ci99"][0]
    if domain == "smooth":
        return {"smooth_strict_vs_height": lo("all", "strict", "height") > 0}
    checks = dict(coarse_net_vs_t2=pair("all", "coarse", "t2")["net"] > 0,
                  coarse_vs_height=lo("all", "coarse", "height") > -.0001)
    if domain == "familiar":
        checks.update(strict_vs_height=lo("all","strict","height") > 0,
                      strict_vs_v=lo("all","strict","v") > 0,
                      strict_vs_parent=lo("all","strict","parent") >= 0,
                      coarse_vs_parent=lo("all","coarse","parent") > -.0001)
    else:
        checks.update(cusp_strict_vs_parent=lo("cusp","strict","parent") > 0,
                      cusp_strict_vs_t4=lo("cusp","strict","t4") > 0,
                      cusp_retains_99pct_v=groups["cusp"]["strict"]["retention"]["ci99"][0] >= 0,
                      strict_vs_t4=lo("all","strict","t4") > 0,
                      coarse_vs_v=lo("all","coarse","v") > -.0001)
    return checks


def series(deltas, width, scale=1):
    per_center = np.sum(deltas, axis=1, dtype=np.int64)
    net = int(np.sum(per_center))
    squares = int(np.dot(per_center, per_center))
    return dict(net=net, sum_squared_center_differences=squares,
                nonzero_centers=int(np.count_nonzero(per_center)),
                **estimate(net,squares,len(per_center),width*scale))


def summarize(data, name, parameters):
    domain = name.split("-")[0]
    n, seed = PANELS[name]
    grid = cells(domain)
    m = len(grid)
    raw = data/(name+".bin")
    if raw.stat().st_size != n*(3*m+32) or sha(data/(name+".params")) != parameters["sha256"]:
        raise ValueError("incomplete table or wrong parameters")
    records = np.memmap(raw, mode="r", dtype=np.uint8, shape=(n, 3*m+32))
    octets = records[:, :3*m].reshape(n,m,3)
    flags = octets[:,:,0].astype(np.uint16) | octets[:,:,1].astype(np.uint16)<<8
    count = octets[:,:,2]
    votes = {k: (flags & (1<<i)) != 0 for k,i in (("four",6),("height",7),("three",8),("distinct",9))}
    scores = {k: ((flags>>(2*j))&3).astype(np.int8) for j,k in enumerate(("t2","t4","v"))}
    for k in scores:
        if np.any(scores[k]>2):
            raise ValueError("invalid nested success thresholds")
    scores["parent"] = np.where(votes["four"],scores["t4"],scores["t2"])
    scores["height"] = np.where(votes["height"],scores["v"],scores["parent"])
    scores["three"] = np.where(votes["three"],scores["v"],scores["parent"])
    if (np.any(flags>>10) or np.any(votes["three"] != (votes["height"] | (count>=3))) or
            np.any((~votes["distinct"]) & (scores["v"] != scores["parent"]))):
        raise ValueError("invalid choice or shared endpoint")
    switch = (~votes["height"]) & votes["three"] & votes["distinct"]
    reps = set((n-1)*i//32 for i in range(33))
    def sample(indices, limit):
        if len(indices):
            reps.update(int(indices[i]) for i in np.linspace(0,len(indices)-1,min(len(indices),limit),dtype=int))
    for j in range(m):
        sample(np.flatnonzero(switch[:,j]),3)
        for target,level in TARGETS:
            g=scores["three"][:,j]>=level
            for role in ("parent","height","v"):
                ref=scores[role][:,j]>=level
                limit=32 if role=="height" else 2
                sample(np.flatnonzero(g & ~ref),limit)
                sample(np.flatnonzero(ref & ~g),limit)
    grouping = defaultdict(list)
    for i,(family,width,budget) in enumerate(grid):
        for key in ("all",family,str(budget),str(width),f"{family}/{width}/{budget}"):
            grouping[key].append(i)
    groups = {}
    for key, use in grouping.items():
        width = len(use)
        group = {"cases":n*width,"height_v_votes":int(votes["height"][:,use].sum()),
                 "additional_v_votes":int((votes["three"][:,use] & ~votes["height"][:,use]).sum()),
                 "distinct_v_offers":int(votes["distinct"][:,use].sum()),
                 "additional_distinct_v_calls":int(switch[:,use].sum())}
        for target,level in TARGETS:
            hit = {k:(scores[k][:,use]>=level).astype(np.int8) for k in ROLES}
            against = {}
            for k in ROLES[:-1]:
                delta=hit["three"]-hit[k]
                against[k]=dict(saved=int((delta>0).sum()),lost=int((delta<0).sum()),**series(delta,width))
            gmp=hit["three"].astype(np.int16)-hit["parent"]
            vmp=hit["v"].astype(np.int16)-hit["parent"]
            retention = series(100*gmp-99*vmp,width,100)
            vnet=int(vmp.sum())
            retention.update(v_minus_parent=vnet, three_minus_parent=int(gmp.sum()),
                             observed_fraction=float(gmp.sum()/vnet) if vnet>0 else None)
            group[target] = dict(hits={k:int(h.sum()) for k,h in hit.items()},against=against,retention=retention)
        groups[key]=group
    budget_each = n*sum(b for _,_,b in grid)
    actual = budget_each+4*n*m+groups["all"]["distinct_v_offers"]
    checks=bounds_check(groups,domain)
    return (dict(panel=name,centers=n,seed=seed,cases=n*m,calls_per_individual_arm=budget_each,
                 six_arm_calls_without_sharing=6*budget_each,physical_fork_calls=actual,
                 raw_sha256=sha(raw),parameters_sha256=parameters["sha256"],groups=groups,
                 checks=checks,passed=all(checks.values())),sorted(reps))


def analyze(data,out):
    out.mkdir(parents=True,exist_ok=True)
    blocks={}
    params=json.loads((data/"parameters.json").read_text())
    for name in PANELS:
        result,blocks[name]=summarize(data,name,params["panels"][name])
        write_json(out/(name+".json"),result)
        print(name,result["cases"],flush=True)
    write_json(out/"audit-blocks.json",blocks)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    analyze(args.data,args.output)
