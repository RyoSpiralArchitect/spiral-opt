"""Replay both fits, the development sweep and the confirmations from the public ledgers."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v import RESULTS, audit, calibrate, data, develop, recalibrate, residual
from experiments.offset_v import score, sensitivity, transfer, transfer_score


def recount(raw):
    with TemporaryDirectory() as work:
        dest = Path(work)
        def match(filename):
            assert (dest/filename).read_bytes()==(RESULTS/filename).read_bytes(),filename
        write_json(dest/"calibration.json",calibrate.fit(data.CAL.iter_unpack((raw/"dev/calibration.bin").read_bytes())))
        match("calibration.json")
        develop.run(raw/"dev",dest)
        match("development.json")
        match("selection.json")
        write_json(dest/"recalibration.json",recalibrate.fit(raw/"transfer/calibration.bin"))
        match("recalibration.json")
        for panel in (*score.PANELS,*transfer.PANELS):
            if panel in transfer.PANELS:
                folder = raw/"transfer/first"
                result = transfer_score.evaluate(folder,panel)
            else:
                folder = raw/"first"
                result = score.score(folder,panel)
            write_json(dest/(panel+".json"),result)
            match(panel+".json")
            record = audit.audit(folder,panel,json.loads((dest/(panel+".json")).read_text()))
            write_json(dest/(panel+"-audit.json"),record)
            match(panel+"-audit.json")
            print("verified",panel,record["checked_hit_records"],flush=True)
        write_json(dest/"adoption.json",score.adoption(dest))
        match("adoption.json")
        write_json(dest/"sensitivity.json",sensitivity.study(raw))
        match("sensitivity.json")
        write_json(dest/"residual.json",residual.study(raw/"first"))
        match("residual.json")
        print("adoption",sha(dest/"adoption.json"),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    recount(p.parse_args().raw)
