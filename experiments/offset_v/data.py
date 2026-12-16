"""Lossless policy decisions from 5-byte rows, with all ties retained."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import numpy as np

from experiments.affine_finish.common import sha, write_json
from experiments.offset_v import RESULTS, calibrate, design, layout, ledger

FIELDS = ("center","slot","parent","vertex","improved","distance","error","local","raw","scaled")
PACKED = np.dtype([("key","<u2"),("flags","u1"),("fit","u1"),("peaks","u1")])
CAL = struct.Struct("<Idd")


def load_modes():
    return json.loads((RESULTS/"calibration.json").read_text())["modes"]


def bins(rows,modes):
    out = {k:rows[k] for k in FIELDS[:5]}
    for key in ("distance","error","local","raw","scaled"):
        x = rows[key]
        if key in modes:
            x = np.minimum.reduce([np.abs(x/v-1.) for v in modes[key]]) if modes[key] else np.full(len(rows),np.inf)
        limits = design.DISTANCE if key=="distance" else design.ERROR if key=="error" else design.TOLERANCE
        out[key] = np.searchsorted(limits,x,side="left").astype("u1")
    return out


def accepted(columns,k,t):
    if k=="none":
        return np.ones(len(columns["slot"]),dtype=bool)
    if k=="either":
        return (columns["raw"]<=t)|(columns["scaled"]<=t)
    if k=="both":
        return (columns["raw"]<=t)&(columns["scaled"]<=t)
    return columns[k]<=t


def use(columns,rule):
    if not rule:
        return np.zeros(len(columns["slot"]),dtype=bool)
    q = design.RULES[rule]
    ok = accepted(columns,q.kind,q.tolerance)
    if q.split!="all":
        ok &= columns["improved"]==(q.split=="improved")
    return ok & (columns["distance"]<=q.distance) & (columns["error"]<=q.error)


def encode(rows,slots,modes):
    cols = bins(rows,modes)
    assert (cols["distance"]<8).all() and (rows["slot"]<slots).all() and (rows["improved"]<=1).all()
    for name in ("parent","vertex"):
        gap = rows[name+"_gap"]
        assert np.isfinite(gap).all() and np.array_equal(rows[name],sum((gap<=q).astype("u1") for q in (.01,.001,1e-8)))
    for k in ledger.NAMES:
        assert np.isfinite(rows[k]).all() and (rows[k]>=0.).all()
    out = np.empty(len(rows),dtype=PACKED)
    out["key"] = (rows["center"]%256)*slots+rows["slot"]
    out["flags"] = cols["parent"] | (cols["vertex"]<<2) | (cols["improved"]<<4) | (cols["distance"]<<5)
    out["fit"] = cols["error"] | (cols["local"]<<4)
    out["peaks"] = cols["raw"] | (cols["scaled"]<<4)
    return out


def blocks(path,slots):
    dtype = np.dtype([("digest","V32"),("counts","<u2",(slots,8))])
    assert path.stat().st_size%dtype.itemsize==0
    return np.fromfile(path,dtype=dtype)


def decode(groups,path):
    c = groups["counts"]
    assert path.stat().st_size==int(c[:,:,5].sum())*PACKED.itemsize
    a = np.fromfile(path,dtype=PACKED)
    slots = c.shape[1]
    ids = np.repeat(np.arange(len(groups),dtype="u4"),c[:,:,5].sum(axis=1,dtype="i8"))
    index = ids*256 + a["key"]//slots
    slot = (a["key"]%slots).astype("u1")
    pos = index*slots+slot
    assert (a["key"]<slots*256).all() and (pos[1:]>pos[:-1]).all()
    assert np.array_equal(np.bincount(ids*slots+slot,minlength=len(groups)*slots),c[:,:,5].ravel())
    flags = a["flags"]
    cols = dict(center=index,slot=slot,parent=flags&3,vertex=(flags>>2)&3,improved=(flags>>4)&1,distance=flags>>5,
                error=a["fit"]&15,local=a["fit"]>>4,raw=a["peaks"]&15,scaled=a["peaks"]>>4)
    assert all((cols[k]<=8).all() for k in FIELDS[6:])
    return cols


def pack(folder,panel,dev):
    slots = 18 if panel.startswith("stress") else 54
    base = folder/panel
    n = design.STRESS if slots==18 else layout.DEV if dev else layout.PANELS[panel][0]
    groups = blocks(base.with_suffix(".groups"),slots)
    c = groups["counts"]
    assert len(groups)*256==n and (c[:,:,:4].sum(axis=2)==256).all()
    assert (c[:,:,4]<=c[:,:,:2].sum(axis=2)).all()
    assert (c[:,:,5]+c[:,:,7]<=c[:,:,6]).all() and (c[:,:,6]<=256).all()
    path = base.with_suffix(".rows")
    assert path.stat().st_size==int(c[:,:,5].sum())*ledger.RAW.size
    rows = np.memmap(path,mode="r",dtype=ledger.dtype())
    dest = base.with_suffix(".bins")
    modes = load_modes()
    if dev and panel=="confirm-a":
        raw = b"".join(CAL.pack(*x) for x in calibrate.stream(path))
        assert sha256(raw).hexdigest()==json.loads((RESULTS/"calibration.json").read_text())["inputs_sha256"]
        (folder/"calibration.bin").write_bytes(raw)
    with dest.open("wb") as target:
        for i in range(0,len(rows),262144):
            encode(rows[i:i+262144],slots,modes).tofile(target)
    recovered = decode(groups,dest)
    for k in FIELDS[:5]:
        assert np.array_equal(recovered[k],rows[k])
    if not dev:
        selection = json.loads((RESULTS/"selection.json").read_text())
        mask = use(recovered,selection["diagnostic"])
        rows[mask].tofile(base.with_suffix(".picked"))
    names = ("rows","groups","bins") if dev else ("rows","groups","bins","picked")
    report = dict(panel=panel,centers=n,slots=slots,groups=len(groups),eligible=len(rows),
                  ordered_groups_sha256=sha256(groups["digest"].tobytes()).hexdigest(),
                  streams={k:sha(base.with_suffix("."+k)) for k in names},
                  calibration_sha256=sha(RESULTS/"calibration.json"))
    write_json(folder/(panel+"-packing.json"),report)
    print(panel,len(rows),sha(dest),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("panel")
    p.add_argument("--dev",action="store_true")
    a = p.parse_args()
    pack(a.folder,a.panel,a.dev)
