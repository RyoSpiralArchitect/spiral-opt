"""Recover every eligible historical straight-V residual from the published prior ledgers."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.background_crossing import HERE, data, design


def extract(previous, out):
    receipt = json.loads((HERE/"results/run.json").read_text())
    parameters = json.loads((HERE/"results/parameters.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    summary = {}
    for p in design.PANELS:
        path = previous/"first"/(p+".rows")
        assert sha(path) == receipt["uncompressed"][p+".tar.zst"]["first/"+p+".rows"]["sha256"]
        assert sha(previous/(p+".params")) == parameters["panels"][p]["sha256"]
        rows = data.read(path, len(design.CELLS))
        slots = [i for i, (_, f, _, regime) in enumerate(design.CELLS) if i in design.PRIMARY or (regime and f == 0)]
        keep = (rows["parent"] < 2) & (rows["vertex"] >= 2) & np.isin(rows["slot"], slots)
        rows = rows[keep]
        by = {name: int(np.isin(rows["slot"], [i for i in slots if design.CELLS[i][3] == j]).sum())
              for j, name in enumerate(design.REGIMES)}
        prior = json.loads((HERE/"results"/(p+"-symmetry.json")).read_text())["populations"]
        assert by["nominal"] == prior["primary"]["eligible_old_v_residual"]
        assert all(by[name] == prior[name]["eligible_old_v_residual"] for name in design.REGIMES[1:])
        path = out/(p+".queries")
        with path.open("wb") as f:
            for row in rows:
                f.write(struct.pack("<IBBBB", int(row["center"]), int(row["slot"]), int(row["parent"]), int(row["vertex"]), 0))
        summary[p] = dict(count=len(rows), by_population=by, queries_sha256=sha(path))
    write_json(out/"challenge.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extract(args.previous, args.out)
