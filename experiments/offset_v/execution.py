"""Condense full run logs and recheck all native output files against their repeat."""
import argparse
from datetime import datetime
import filecmp
import json
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np

from experiments.affine_finish.common import sha, write_json
from experiments.offset_v import score, transfer


def stamp(value):
    return datetime.fromisoformat(value.replace("Z","+00:00"))


def read_log(root,name,panels,workers):
    folder = root if name=="full" else root/name
    lines = iter((root/(name+".log")).read_text().splitlines())
    if name=="transfer":
        slices = {}
        for k in ("a","b"):
            path = folder/(k+".params")
            digest,rel = next(lines).split()
            assert path==root/rel and digest==sha(path)
            slices[k] = digest
    result = {}
    for stage,n in zip(("first","repeat"),workers,strict=True):
        records = {}
        for p in panels:
            date,label,panel,count = next(lines).split()
            assert (label,panel,int(count))==(stage,p,n)
            wall = float(next(lines).split()[0])
            streams = {}
            for ext in ("rows","groups"):
                digest,rel = next(lines).split()
                path = folder/stage/(p+"."+ext)
                assert path.resolve()==(root/rel).resolve() and digest==sha(path)
                streams[ext] = digest
                if stage=="repeat":
                    assert digest==result["first"][p]["streams"][ext]
                    assert filecmp.cmp(folder/"first"/(p+"."+ext),path,shallow=False)
            records[p] = dict(started_utc=date,wall_seconds=wall,workers=n,streams=streams)
        result[stage] = records
    result["finished_utc"] = next(lines)
    assert not list(lines)
    if name=="transfer":
        result["slices_sha256"] = slices
    return result


def summarize(root):
    for name in ("full","transfer","prior","registry","build","targets","dev","calibrate","packdev",
                 "rank","public","score","transferscore","callbacks","audit","pack","assets","inventory","portable"):
        assert (root/(name+".exit")).read_text().strip()=="0",name
    result = dict(os=platform.system(),machine=platform.machine(),python=sys.version.split()[0],
                  numpy=np.__version__,compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                  binary_sha256=sha(root/"measure"))
    for name,panels,workers,lock in (("full",score.PANELS,(19,16),"public-lock"),
                                     ("transfer",transfer.PANELS,(2,3),"public-relock")):
        result[name] = read_log(root,name,panels,workers)
        commit,digest,date = (root/lock).read_text().split()
        assert stamp(date)<stamp(result[name]["first"][panels[0]]["started_utc"])
        result[name]["public"] = dict(commit=commit,sha256=digest,verified_utc=date)
    result["historical_sources"] = {k:v for k,v in (row.split() for row in (root/"prior.log").read_text().splitlines())}
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    write_json(a.out,summarize(a.root.resolve()))
