"""Condense run logs and match the original and repeated byte streams."""
import argparse
import filecmp
import json
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v.execution import read_log, stamp
from experiments.outer_v import layout


def summarize(root,reference):
    jobs = ("prior","devpool","devreplay","rank","registry","public","full","callbacks",
            "samples","portable","score","assets","audit","inventory","defensive")
    for name in jobs:
        assert (root/(name+".exit")).read_text().strip()=="0",name
    data = read_log(root,"full",layout.FRESH,(19,16))
    commit,digest,date = (root/"public-lock").read_text().split()
    assert stamp(date)<stamp(data["first"][layout.FRESH[0]]["started_utc"])
    data["public"] = dict(commit=commit,sha256=digest,verified_utc=date)
    locked = root.parent/"repo"/"experiments"/"outer_v"
    published = root/"proof"/"repo"/"experiments"/"outer_v"
    matched = {}
    for part in ("dev","first"):
        for p in layout.FRESH:
            for ext in (".obs","-replay.json"):
                a = root/part/(p+ext)
                assert filecmp.cmp(a,root/"proof"/part/a.name,shallow=False)
            key = ("dev-" if part=="dev" else "")+p
            info = json.loads((root/"results"/(key+"-replay.json")).read_text())
            matched[key] = info["ordered_sha256"]
    return dict(os=platform.system(),machine=platform.machine(),python=sys.version.split()[0],
                reference=subprocess.check_output([reference,"-V"],text=True).strip(),numpy=np.__version__,
                compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                binary_sha256=sha(root/"measure"),full=data,locked_solver_sha256=sha(locked/"__init__.py"),
                published_solver_sha256=sha(published/"__init__.py"),replayed_identically=matched)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("reference")
    p.add_argument("out",type=Path)
    a = p.parse_args()
    write_json(a.out,summarize(a.root.resolve(),a.reference))
