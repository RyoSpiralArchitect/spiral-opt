"""Identify up to two additional slope modes with no slot or outcome fields."""
import argparse
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v import HERE, RESULTS, calibrate, data


def fit(path):
    report = calibrate.fit(data.CAL.iter_unpack(path.read_bytes()))
    assert sha(path)==report["inputs_sha256"]
    report.update(protocol_sha256=sha(HERE/"TRANSFER.md"),source="stress-a",
                  selection_sha256=sha(RESULTS/"selection.json"),
                  calibration_sha256=sha(RESULTS/"calibration.json"))
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows",type=Path)
    p.add_argument("inputs",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    with a.inputs.open("wb") as target:
        for record in calibrate.stream(a.rows):
            target.write(data.CAL.pack(*record))
    result = fit(a.inputs)
    write_json(a.out,result)
    print(result,flush=True)
