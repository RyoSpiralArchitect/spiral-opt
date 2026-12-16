"""Independent NumPy recount from the release ledger, without the Python policy or scorer."""
import argparse
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path

import numpy as np

from experiments.affine_finish.common import sha, write_json
from experiments.measured_v.archives import archive

COUNTERS = np.dtype([("digest","V32"),("counts","<u2",(54,7))])
OBS = np.dtype([("center","<u4"),("slot","u1"),("old","u1"),("new","u1"),("flags","u1"),
                ("response","<f8"),("prediction","<f8"),("drop","<f8"),("gaps","<f8",(2,)),("depth","<f8")])
LEVELS = ("coarse","strict","ultra")


def check_population(record, slots, use, rows, counts, n):
    select = use & np.isin(rows["slot"],slots)
    baseline = counts[slots].sum(axis=0,dtype=np.int64)
    old, new = rows["old"][select], rows["new"][select]
    assert record["cases"] == n*len(slots)
    assert record["targets"] == baseline[4]
    assert record["changed"] == len(old) and record["grade_changes"] == np.count_nonzero(old != new)
    for k,key in enumerate(LEVELS,1):
        diff = (new>=k).astype(np.int64)-(old>=k).astype(np.int64)
        total = int(diff.sum())
        sq = 0
        if len(diff):
            centers = rows["center"][select]
            starts = np.r_[0, np.flatnonzero(np.diff(centers))+1]
            sq = int((np.add.reduceat(diff,starts)**2).sum())
        parent = int(sum(baseline[k:4]))
        a = record[key]
        assert a["parent"] == parent and a["hits"] == parent+total
        assert a["gained"] == np.count_nonzero(diff > 0) and a["lost"] == np.count_nonzero(diff < 0)
        assert a["net"] == total and a["squared_center_sum"] == sq
        effect = total/record["cases"]
        radius = 2.5758293035489004 * sqrt((sq-total*total/n)/(n-1)/n)/len(slots)
        assert effect == a["gain"]
        assert all(isclose(v,w,rel_tol=1e-12,abs_tol=1e-20) for v,w in zip(
            a["ci99"],(effect-radius,effect+radius),strict=True))


def recount(streams, result):
    assert {k:sha256(v).hexdigest() for k,v in streams.items()} == result["stream_sha256"]
    blocks = np.frombuffer(streams["groups"],dtype=COUNTERS)
    rows = np.frombuffer(streams["rows"],dtype=OBS)
    n = len(blocks)*256
    assert n == result["centers"] and result["cases"] == n*54 and len(blocks) == result["groups"]
    assert sha256(blocks["digest"].tobytes()).hexdigest() == result["ordered_groups_sha256"]
    assert bool((blocks["counts"][:,:,:4].sum(axis=2)==256).all())
    assert result["diagnostic"] == 1478
    index = rows["center"].astype(np.int64)*54+rows["slot"]
    assert (np.diff(index)>0).all() and (rows["center"]<n).all() and (rows["slot"]<54).all()
    assert np.isin(rows["flags"],[1,3,7,15]).all()
    for col in ("response","prediction","drop","depth","gaps"):
        assert np.isfinite(rows[col]).all()
    assert (rows["drop"]>0).all() and (rows["response"]<0).all()
    assert ((rows["depth"]==-1.) | (rows["depth"]>=0)).all()
    grades = (rows["gaps"][:,:,None] <= np.array([1e-8,.001,.01])).sum(axis=-1)
    assert np.array_equal(grades,np.column_stack([rows["old"],rows["new"]]))
    group_keys = (rows["center"]//256)*54+rows["slot"]
    assert np.array_equal(np.bincount(group_keys,minlength=len(blocks)*54),blocks["counts"][:,:,5].ravel())
    counts = blocks["counts"].sum(axis=0,dtype=np.int64)
    assert int(counts[:,6].sum()) == result["extra_comparison_calls"]
    assert result["shared_physical_calls"] == result["single_policy_calls"]+result["extra_comparison_calls"]
    assert result["negative_actions"] == len(rows) and result["single_policy_calls"] == 256*n*54

    x, z = rows["response"],rows["depth"]
    lo, mid, hi = -1/6-1/512,-1/6,-1/6+1/512
    window = (mid<=x) & (x<=mid+7/4096)
    masks = dict(negative=x<0, lower_neighbor=(mid-3/512<=x)&(x<lo), left=(lo<=x)&(x<=mid),
                 symmetric=(lo<=x)&(x<=hi), right=(mid<=x)&(x<=hi), upper_neighbor=(hi<x)&(x<=mid+3/512),
                 response=window, guarded=window & (np.abs(z-(1/6+1/128))<=3/512))
    pops = dict(primary=[6,7,12,13,18,19],all=list(range(54)))
    for f,name in enumerate(("linear","quadratic","ripple_decoy")):
        pops[name] = [s for s in range(54) if s%6//2==f]
    for name,i in zip(("nominal","amplitude","depth","independent","ratio_preserved","quartic"),
                      (12,24,30,36,42,48),strict=True):
        pops[name] = [i,i+1]
    assert set(masks) == set(result["policies"])
    for name, mask in masks.items():
        assert set(pops) == set(result["policies"][name])
        for pop, slots in pops.items():
            check_population(result["policies"][name][pop],slots,mask,rows,counts,n)
    for s,record in enumerate(result["per_slot"]):
        assert record["slot"] == s and record["parent_grades"] == counts[s,:4].tolist()
        assert record["distinct"] == counts[s,6] and record["negative_actions"] == counts[s,5]
        for name in ("response","guarded"):
            check_population(record[name],[s],masks[name],rows,counts,n)
    assert len(result["per_slot"]) == 54
    for pop in pops:
        for key in LEVELS:
            a = result["policies"]["response"][pop][key]
            b = result["policies"]["guarded"][pop][key]
            assert result["tradeoff"][pop][key] == dict(losses_prevented=a["lost"]-b["lost"],
                                                       gains_forgone=a["gained"]-b["gained"])
    primary = result["policies"]["guarded"]["primary"]
    pooled = result["policies"]["guarded"]["all"]
    assert result["gates"] == dict(nonzero_targets=primary["targets"]>0,
                                   recovery=primary["strict"]["gained"]*10>=primary["targets"]*9,
                                   positive_bound=primary["strict"]["ci99"][0]>0,
                                   coarse_preserved=not pooled["coarse"]["lost"],
                                   strict_preserved=not pooled["strict"]["lost"])
    return dict(cases=n*54,groups=len(blocks),actionable=len(rows),
                policy_populations=len(masks)*len(pops),slot_comparisons=2*54,levels=list(LEVELS),
                coordinate_changes={k:int(v.sum()) for k,v in masks.items()},gates=result["gates"])


def audit(path, report):
    result = json.loads(report.read_text())
    prefix = "first/"+result["panel"]+"."
    streams = {}
    with archive(path) as tar:
        for entry in tar:
            assert entry.name.startswith(prefix) and entry.isfile()
            suffix = entry.name[len(prefix):]
            assert suffix in ("groups","rows") and suffix not in streams
            streams[suffix] = tar.extractfile(entry).read()
    return dict(panel=result["panel"],archive_sha256=sha(path),report_sha256=sha(report),
                **recount(streams,result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("report",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    write_json(args.out,audit(args.archive,args.report))
