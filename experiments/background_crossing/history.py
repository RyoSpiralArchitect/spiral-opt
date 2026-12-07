"""Extract the complete potentially changed route from the incumbent's public ledgers."""
import argparse
import json
from pathlib import Path

import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.flank_reopen import data, design as prior

HERE = Path(__file__).resolve().parent
QUERY = np.dtype([("center", "<u4"), ("slot", "u1"), ("code", "u1"), ("status", "u1"), ("zero", "u1")])


def extract(folder, out, panel):
    old = HERE.parent/"flank_reopen/results"
    manifest = json.loads((old/"run.json").read_text())
    record = json.loads((old/(panel+".json")).read_text())
    params = json.loads((old/"parameters.json").read_text())["panels"][panel]
    assert sha(folder/(panel+".params")) == params["sha256"]
    src = folder/"first"/(panel+".rows")
    target = manifest["uncompressed"][panel+".tar.zst"]["first/"+panel+".rows"]
    assert sha(src) == record["streams_sha256"]["rows"] == target["sha256"]
    rows = data.read_rows(src)
    part = rows[(rows["status"]==4) & ~data.choose(prior.RULES[119], rows)]
    query = np.zeros(len(part), dtype=QUERY)
    for k in ("center","slot","code","status"):
        query[k] = part[k]
    path = out/(panel+".queries")
    query.tofile(path)
    witness = np.isin(part["slot"], prior.PRIMARY) & ((part["code"]&3)<2) & (((part["code"]>>2)&3)==2)
    original = json.loads((old/"confirmation-misses.json").read_text())[panel]["examples"]
    assert list(zip(part["center"][witness], part["slot"][witness])) == [(e["center"],e["slot"]) for e in original]
    result = dict(panel=panel, total_cases=record["cases"], closed_rows=len(rows), eligible=len(part),
                  witnesses=int(witness.sum()), rows_sha256=sha(src), params_sha256=params["sha256"], queries_sha256=sha(path))
    write_json(out/(panel+"-history.json"), result)
    print(panel, len(part), int(witness.sum()), flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    o=p.parse_args();o.out.mkdir(parents=True,exist_ok=True)
    for panel in prior.PANELS: extract(o.previous,o.out,panel)
