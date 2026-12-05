"""Exhaustive selection from signed fine-slope windows using interval count differences."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.long_slope import design, fine, geometry, records, training


def select(folder,dest):
    dest.mkdir(parents=True,exist_ok=True)
    inputs = [records.check_development(folder,p) for p in design.PANELS]
    panels, den = zip(*inputs)
    # Index zero is the first buffer cell (edge(-1), edge(0)].
    edges = np.asarray([fine.edge(i) for i in range(-1, fine.CELLS+2)])
    hist = np.zeros((len(edges), training.WIDTH+1),dtype=np.int64)
    useful = []
    for j,a in enumerate(panels):
        bins = np.searchsorted(edges,a["ratio"],side="left")
        native, v = a["code"] & 3, (a["code"] >> 2) & 3
        def add(col,keep):
            hist[:,col] += np.bincount(bins[keep],minlength=len(edges)+1)[:len(edges)]
        for fam in range(3):
            domain = a["cell"]//2 == fam
            for k,offset in ((2,0),(1,2)):
                base = (fam*2+j)*4+offset
                add(base,domain & (v >= k) & (native < k))
                add(base+1,domain & (native >= k) & (v < k))
        add(-1,((native >= 1)&(v < 1))|((native >= 2)&(v < 2)))
        helpful = a["ratio"][(a["cell"]//2 == 0) & (v == 2) & (native < 2)]
        useful.extend([float(helpful.min()),float(helpful.max())])
    columns = [f"{f}/{p}/{c}" for f,p in training.GROUPS for c in training.COUNTS]
    path = dest/"fine-bins.csv"
    with path.open("w") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow(["right_edge_index",*columns,"any_loss_cases"])
        for i,row in enumerate(hist):
            writer.writerow([i-1,*row.tolist()])
    sums=hist.cumsum(axis=0)
    # One extra index below/above the actual window supplies the registered safety margin.
    best=(0,0,0,0,0,1,0,0)
    winner=fine.FineRule(0,0)
    winner_counts=[0]*training.WIDTH
    qualified=1
    with (dest/"fine-frontier.csv").open("w") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow(["low","qualified","best_high",*columns])
        for low in range(fine.CELLS):
            high=np.arange(low+1,fine.CELLS+1)
            safe=sums[high+2,-1] == sums[low,-1]
            high=high[safe]
            qualified += len(high)
            if not len(high):
                writer.writerow([low,0,"",*([""]*training.WIDTH)])
                continue
            deltas=sums[high+1,:-1]-sums[low+1,:-1]
            assert not deltas[:,1::2].any()
            # For fixed low, widening a qualified interval cannot reduce any gain.
            h=int(high[-1]); v=deltas[-1].tolist()
            score=(min(v[0]*den[1],v[4]*den[0]),v[0]+v[4],v[2]+v[6],sum(v[8::4]),sum(v[10::4]),0,h-low,-low)
            writer.writerow([low,len(high),h,*v])
            if score>best:
                best=score;winner=fine.FineRule(low,h);winner_counts=v
    base=Path(__file__).parent
    receipt=dict(rule=asdict(winner), candidates=1+fine.CELLS*(fine.CELLS+1)//2, qualified=qualified,
        effects={f+"/"+p:dict(zip(training.COUNTS,winner_counts[4*j:4*j+4])) for j,(f,p) in enumerate(training.GROUPS)},
        development_envelope=[min(useful),max(useful)], coarse_selection_sha256=sha(dest/"selection.json"),
        files={f:sha(dest/f) for f in ("fine-bins.csv","fine-frontier.csv")},
        sources={f:sha(base/f) for f in ("FINE_PROTOCOL.md","fine.py","fine_training.py")})
    write_json(dest/"fine-selection.json",receipt)
    print(receipt,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("dest",type=Path)
    args=p.parse_args();select(args.data,args.dest)
