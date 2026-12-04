"""Score the registered budget route from fresh measured endpoints and paired center sums."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import betaincinv

from experiments.affine_finish.common import sha, write_json
from experiments.budget_three_valleys.design import PANELS, ROLES, ROUTES_TAG, checks
from experiments.three_valleys.analysis import series, TARGETS
from experiments.three_valleys.design import cells


def upper_harm(losses, n):
    """One-sided 99% Clopper–Pearson upper endpoint for centers with any lost hit."""
    if losses == 0:
        return -math.expm1(math.log(.01)/n)
    if losses == n:
        return 1.
    return float(betaincinv(losses+1, n-losses, .99))


def audit_ids(indices, limit):
    n = len(indices)
    if n <= limit:
        return map(int, indices)
    return (int(indices[i*(n-1)//(limit-1)]) for i in range(limit))


def routes_sha(name, parameter_sha, physical_digests, selected_v):
    digest = hashlib.sha256(ROUTES_TAG + name.encode() + b"\0" + bytes.fromhex(parameter_sha))
    for start in range(0, len(physical_digests), 8192):
        sl = slice(start, start+8192)
        codes = np.packbits(selected_v[sl], axis=1, bitorder="little")
        chunk = np.zeros((len(codes),34), np.uint8)
        chunk[:, :32] = physical_digests[sl]
        chunk[:, 32:32+codes.shape[1]] = codes
        digest.update(chunk.tobytes())
    return digest.hexdigest()


def measure_panel(data, name, registered):
    domain = name.split("-")[0]
    grid = cells(domain)
    n, seed = PANELS[name]
    m = len(grid)
    raw = data/(name+".bin")
    if (raw.stat().st_size != n*(3*m+32) or (n,seed)!=(registered["centers"],registered["seed"])
            or sha(data/(name+".params"))!=registered["sha256"]):
        raise ValueError("raw size or parameter mismatch for "+name)
    records = np.memmap(raw, dtype=np.uint8, mode="r", shape=(n,3*m+32))
    rows = records[:, :3*m].reshape(n,m,3)
    flags = rows[:,:,0].astype(np.uint16) | rows[:,:,1].astype(np.uint16)<<8
    higher_budget = np.array([budget==512 for _,_,budget in grid])
    t4, h, g, distinct = ((flags&(1<<b))!=0 for b in (6,7,8,9))
    q = np.where(higher_budget,g,h)
    scores = {k:((flags>>(2*i))&3).astype(np.int8) for i,k in enumerate(("t2","t4","v"))}
    scores["parent"] = np.where(t4,scores["t4"],scores["t2"])
    for key, vote in (("height",h),("three",g),("budget",q)):
        scores[key] = np.where(vote,scores["v"],scores["parent"])
    if (np.any(flags>>10) or any(np.any(s>2) for s in scores.values())
            or np.any(g != (h | (rows[:,:,2]>=3)))
            or np.any(~distinct & (scores["v"]!=scores["parent"]))):
        raise ValueError("invalid endpoint or rule flags")
    reps = {(n-1)*j//32 for j in range(33)}
    groups_idx = defaultdict(list)
    for j,(family,width,budget) in enumerate(grid):
        for key in ("all",family,str(width),str(budget),f"{family}/{width}/{budget}"):
            groups_idx[key].append(j)
        reps.update(audit_ids(np.flatnonzero((h[:,j]!=g[:,j]) & distinct[:,j]),2))
        for _,threshold in TARGETS:
            got = scores["budget"][:,j]>=threshold
            for k in ("height","three","parent"):
                ref = scores[k][:,j]>=threshold
                reps.update(audit_ids(np.flatnonzero(got & ~ref),8))
                reps.update(audit_ids(np.flatnonzero(ref & ~got),8))

    groups = {}
    for key,columns in groups_idx.items():
        width = len(columns)
        result = {
            "cases": n*width,
            "distinct_v_offers": int(distinct[:,columns].sum()),
            "budget_coordinate_differs_from_height": int((distinct[:,columns] & (q[:,columns]!=h[:,columns])).sum()),
            "budget_coordinate_differs_from_three": int((distinct[:,columns] & (q[:,columns]!=g[:,columns])).sum()),
        }
        for target,threshold in TARGETS:
            hit = {k:(scores[k][:,columns]>=threshold).astype(np.int8) for k in ROLES}
            against = {}
            for k in ROLES[:-1]:
                delta = hit["budget"]-hit[k]
                against[k] = dict(saved=int((delta>0).sum()),lost=int((delta<0).sum()),**series(delta,width))
            budget_gain = hit["budget"].astype(np.int16)-hit["parent"]
            v_gain = hit["v"].astype(np.int16)-hit["parent"]
            margin = series(100*budget_gain-99*v_gain,width,100)
            margin.update(budget_minus_parent=int(budget_gain.sum()),v_minus_parent=int(v_gain.sum()))
            result[target] = dict(hits={k:int(x.sum()) for k,x in hit.items()},against=against,retention=margin)
        groups[key] = result
    if groups["256"]["budget_coordinate_differs_from_height"] or groups["512"]["budget_coordinate_differs_from_three"]:
        raise ValueError("budget dispatch disagrees with the registered child")
    harm = {}
    if domain=="smooth":
        for target,threshold in TARGETS:
            lost = (scores["height"][:,higher_budget]>=threshold) & (scores["budget"][:,higher_budget]<threshold)
            count = int(np.any(lost,axis=1).sum())
            harm[target] = dict(centers=n, centers_losing_any_width=count, upper99=upper_harm(count,n))
    decisions = checks(domain,groups,harm)
    per_arm = n*sum(cell[2] for cell in grid)
    result = dict(panel=name,centers=n,seed=seed,cases=n*m,per_arm_calls=per_arm,
                  seven_arm_calls_without_sharing=7*per_arm,physical_fork_calls=per_arm+4*n*m+int(distinct.sum()),
                  raw_sha256=sha(raw),parameters_sha256=registered["sha256"],
                  routes_sha256=routes_sha(name,registered["sha256"],records[:,3*m:],q),groups=groups,
                  smooth_512_harm=harm,checks=decisions,passed=all(decisions.values()))
    return result, sorted(reps)


def analyze(data):
    params=json.loads((data/"parameters.json").read_text())["panels"]
    blocks = {}
    for name in PANELS:
        summary, blocks[name] = measure_panel(data,name,params[name])
        write_json(data/(name+".json"),summary)
        print(name,summary["cases"],flush=True)
    write_json(data/"audit-blocks.json",blocks)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    analyze(parser.parse_args().data)
