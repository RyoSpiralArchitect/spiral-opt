"""Pack each parent group, five decision masks and the slope measurements into a commitment."""
import argparse
import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.long_slope import fine, geometry, lock, records

MODES = ("exterior","all","window","cap","fine")
STRIDE = 1120
TAG = b"spiral-opt/long-slope/group/v1\0"


def votes(ratios,rule):
    if isinstance(rule,fine.FineRule):
        return (ratios > fine.edge(rule.low)) & (ratios <= fine.edge(rule.high)) if rule.high > rule.low else np.zeros(len(ratios),bool)
    if rule == geometry.PARENT:
        return np.zeros(len(ratios),bool)
    magnitude = np.abs(ratios)
    out = (magnitude > geometry.EDGES[rule.low]) & (magnitude <= geometry.EDGES[rule.high])
    if rule.direction == "rise": out &= ratios > 0.
    if rule.direction == "fall": out &= ratios < 0.
    return out


def header(panel,first):
    return TAG + bytes.fromhex(lock.DIGEST) + panel.encode() + b"\0" + struct.pack("<Q",first)


def pack(data,panel):
    lock.verify()
    raw,ext,slope_file = (data/(panel+s) for s in (".bin",".ext",".slopes"))
    groups,extra = divmod(raw.stat().st_size,848)
    assert not extra and ext.stat().st_size == groups*48
    a = records.rows(slope_file)
    assert not len(a) or a["center"][-1] < groups*64
    stream = memoryview(a).cast("B")
    parent_sha, ext_sha = hashlib.sha256(), hashlib.sha256()
    combined_sha = hashlib.sha256()
    distinct = 0
    nchoices = dict.fromkeys(MODES,0)
    with TemporaryDirectory(dir=data) as temp:
        dest=Path(temp)/(panel+".ledger")
        with raw.open("rb") as old, ext.open("rb") as old_mask, dest.open("wb") as out:
            for start in range(0,groups,1024):
                size=min(1024,groups-start)
                block=np.empty((size,STRIDE),dtype="u1")
                parent=old.read(size*848);previous=old_mask.read(size*48)
                assert len(parent)==size*848 and len(previous)==size*48
                parent_sha.update(parent);ext_sha.update(previous)
                block[:,:848]=np.frombuffer(parent,dtype="u1").reshape(size,848)
                block[:,848:896]=np.frombuffer(previous,dtype="u1").reshape(size,48)
                code=block[:,:384]
                distinct+=int(np.count_nonzero(code & 16))
                nchoices["exterior"]+=int(np.unpackbits(block[:,848:896]).sum())
                breaks=a["center"].searchsorted(64*np.arange(start,start+size+1))
                row=a[breaks[0]:breaks[-1]]
                grp=row["center"].astype(np.int64)//64-start
                pos=row["center"].astype(np.int64)%64*6+row["cell"]
                assert np.array_equal(code[grp,pos],row["code"])
                assert not block[grp,432+pos].any()
                for off in (384,848):
                    assert not np.any((block[grp,off+pos//8] >> (pos%8)) & 1)
                for j,mode in enumerate(MODES[1:]):
                    bits=np.zeros((size,384),dtype="u1")
                    keep=votes(row["ratio"],lock.RULES[mode])
                    bits[grp[keep],pos[keep]]=1
                    nchoices[mode]+=int(keep.sum())
                    left=896+j*48
                    block[:,left:left+48]=np.packbits(bits,axis=1,bitorder="little")
                for j in range(size):
                    group=block[j]
                    digest=hashlib.sha256(header(panel,64*(start+j)))
                    digest.update(group[816:1088])
                    digest.update(stream[breaks[j]*a.itemsize:breaks[j+1]*a.itemsize])
                    group[1088:]=np.frombuffer(digest.digest(),dtype="u1")
                out.write(block);combined_sha.update(block)
            assert not old.read(1) and not old_mask.read(1)
        manifest=Path(temp)/(panel+"-ledger.json")
        write_json(manifest,dict(groups=groups,centers=groups*64,cases=groups*384,group_bytes=STRIDE,
            choices=nchoices,distinct_final_offers=distinct,paid_per_policy=256*groups*384,shared_physical_calls=256*groups*384+distinct,
            parent_sha256=parent_sha.hexdigest(),exterior_sha256=ext_sha.hexdigest(),slopes_sha256=sha(slope_file),
            ledger_sha256=combined_sha.hexdigest(),selection_sha256=lock.DIGEST))
        dest.replace(data/dest.name);manifest.replace(data/manifest.name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    args=p.parse_args();pack(args.data,args.panel)
