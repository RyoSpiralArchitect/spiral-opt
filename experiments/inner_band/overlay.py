"""Combine each parent commitment with band membership, decisions and all in-band observations."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from experiments.affine_finish.common import sha,write_json
from experiments.inner_band import geometry,lock
from experiments.inner_band.evidence import ROW
from experiments.short_flank.replay import STRIDE as PARENT_BYTES

GROUP_BYTES = 1024


def header(panel,first):
    return b"spiral-opt/inner-band/group/v1\0"+bytes.fromhex(lock.DIGEST)+panel.encode()+b"\0"+struct.pack("<Q",first)


def decode_row(raw):
    idx,cell,code,prefix,*v = ROW.unpack(raw)
    pts = tuple(zip(v[:10:2],v[1:10:2],strict=True))
    shape = geometry.shape(dict(pts),v[11])
    stored = tuple(v[19:])
    assert shape==stored if shape is not None else stored==(-1.,)*10
    return dict(center=idx,cell=cell,code=code,prefix=prefix.hex(),points=pts,native=v[10],v=v[11],native_y=v[12],v_y=v[13],
                native_gap=v[14],v_gap=v[15],initial_short=v[16],long=v[17],span=v[18],shape=shape)


def votes(row):
    return {mode:geometry.accepts(name,windows,row["shape"],row["span"]) for mode,(name,windows) in lock.RULES.items()}


def feature_groups(path):
    groups = defaultdict(list)
    last=(-1,-1)
    with path.open("rb") as f:
        while raw:=f.read(ROW.size):
            row=decode_row(raw)
            idx,cell=row["center"],row["cell"]
            assert last<(idx,cell) and 0<=cell<6 and row["initial_short"]<6.5 and 6.5<=row["span"]<7.
            last=idx,cell
            groups[idx//64].append((idx%64*6+cell,row["code"],votes(row),raw))
    return groups


def pack(data,panel):
    with TemporaryDirectory(dir=data,prefix=f".{panel}-overlay-") as work:
        _pack(data,panel,Path(work))


def _pack(data,panel,work):
    lock.verify()
    evidence=json.loads((data/(panel+"-evidence.json")).read_text())
    n=evidence["centers"];features=data/(panel+".features")
    assert sha(features)==evidence["features_sha256"]
    sparse=feature_groups(features);newhash=hashlib.sha256();oldhash=hashlib.sha256();maskhash=hashlib.sha256()
    tmp=work/(panel+".combined")
    with (data/(panel+".bin")).open("rb") as parent,(data/(panel+".band")).open("rb") as band,tmp.open("wb") as out:
        for block in range(0,n//64,2048):
            count=min(2048,n//64-block)
            old=parent.read(count*PARENT_BYTES);masks=band.read(count*48)
            assert len(old)==count*PARENT_BYTES and len(masks)==count*48
            oldhash.update(old);maskhash.update(masks);chunk=bytearray()
            for j in range(count):
                group=block+j;record=old[j*PARENT_BYTES:(j+1)*PARENT_BYTES]
                band_bits=outer=inner=0;samples=bytearray()
                for pos,code,choices,raw in sparse.pop(group,()):
                    assert record[pos]==code and not record[432+pos] and not(record[384+pos//8]>>(pos%8)&1)
                    bit=1<<pos
                    band_bits|=bit
                    if choices["exterior_window"]:outer|=bit
                    if choices["inner_shape"]:inner|=bit
                    samples.extend(raw)
                mb=masks[j*48:j*48+48]
                assert int.from_bytes(mb,"little")==band_bits
                overlay=mb+outer.to_bytes(48,"little")+inner.to_bytes(48,"little")
                digest=hashlib.sha256(header(panel,64*group)+record[-32:]+overlay+samples).digest()
                chunk.extend(record+overlay+digest)
            out.write(chunk);newhash.update(chunk)
        assert not sparse and not parent.read(1) and not band.read(1)
    assert oldhash.hexdigest()==evidence["raw_sha256"] and maskhash.hexdigest()==evidence["band_sha256"]
    assert tmp.stat().st_size==n//64*GROUP_BYTES
    manifest=work/(panel+"-overlay.json")
    write_json(manifest,dict(centers=n,groups=n//64,group_bytes=GROUP_BYTES,combined_sha256=newhash.hexdigest(),
                                                parent_sha256=oldhash.hexdigest(),selection_sha256=lock.DIGEST))
    tmp.replace(data/tmp.name)
    manifest.replace(data/manifest.name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    a=p.parse_args();pack(a.data,a.panel)
