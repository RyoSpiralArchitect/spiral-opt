"""Identify the complete opportunity set from the incumbent's public decision ledger."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v import RESULTS as PREVIOUS, data, ledger as previous
from experiments.outer_v import layout, ledger


def pack(base,slots,n):
    groups = data.blocks(base.with_suffix(".groups"),slots)
    path = base.with_suffix(".rows")
    assert len(groups)*256==n and path.stat().st_size==int(groups["counts"][:,:,5].sum())*previous.RAW.size
    rows = np.memmap(path,dtype=previous.dtype(),mode="r")
    with base.with_suffix(".bins").open("wb") as target:
        for i in range(0,len(rows),262144):
            data.encode(rows[i:i+262144],slots,data.load_modes()).tofile(target)
    return sha(path)


def pool(folder,panel,history):
    base = folder/panel
    n,m = layout.size(panel,history),len(layout.cells(panel))
    groups = data.blocks(base.with_suffix(".groups"),m)
    g = groups["counts"]
    assert len(groups)*256==n and (g[:,:,:4].sum(axis=2)==256).all()
    assert (g[:,:,4]<=g[:,:,:2].sum(2)).all() and (g[:,:,5]+g[:,:,7]<=g[:,:,6]).all()
    streams = {ext:sha(base.with_suffix("."+ext)) for ext in ("groups","bins")}
    if history:
        source = json.loads((PREVIOUS/(panel+"-packing.json")).read_text())
        assert all(source["streams"][k]==v for k,v in streams.items())
    cols = data.decode(groups,base.with_suffix(".bins"))
    changed = data.use(cols,2007)
    use = data.use(cols,84)&~changed
    s,p,v = (cols[k] for k in ("slot","parent","vertex"))
    totals = g.sum(0,dtype="i8")
    def count(mask):
        return np.bincount(s[mask],minlength=m)
    for k in range(4):
        totals[:,k] += count(changed&(v==k))-count(changed&(p==k))
    totals[:,4] -= count(changed&(p<2)&(v>=2))
    totals[:,5] = count(use)
    assert (totals>=0).all() and (totals[:,:4].sum(1)==n).all()
    keys = np.empty(int(use.sum()),dtype="<u4,u1,u1,u1")
    for name,k in zip(keys.dtype.names,("center","slot","parent","vertex")):
        keys[name] = cols[k][use]
    encoded = keys.tobytes()
    assert len(encoded)==len(keys)*ledger.KEY.size
    extra = int(totals[:,6].sum())
    result = dict(panel=panel,history=history,centers=n,slots=m,cases=n*m,opportunities=len(keys),
                  streams=streams,keys_sha256=sha256(encoded).hexdigest(),
                  ordered_groups_sha256=sha256(groups["digest"].tobytes()).hexdigest(),
                  incumbent_changes=int(changed.sum()),inherited=int(totals[:,7].sum()),
                  extra_endpoints=extra,shared_calls=n*m*256+extra,counts=totals.tolist())
    return result,encoded


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("panel",choices=layout.FRESH)
    p.add_argument("out",type=Path)
    p.add_argument("--history",action="store_true")
    p.add_argument("--pack",action="store_true")
    a = p.parse_args()
    if a.pack:
        assert not a.history
        print("rows",pack(a.folder/a.panel,len(layout.cells(a.panel)),layout.size(a.panel)),flush=True)
    report,keys = pool(a.folder,a.panel,a.history)
    (a.out/(a.panel+".keys")).write_bytes(keys)
    write_json(a.out/(a.panel+"-pool.json"),report)
    print(a.panel,report["opportunities"],report["keys_sha256"],flush=True)
