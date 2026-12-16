"""Reproduce the selection, counters, paired uncertainty, controls and adoption from public assets."""
import argparse
from collections import Counter
import filecmp
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.affine_finish.common import write_json
from experiments.outer_v import RESULTS, audit, develop, direction, layout, pool, remainder, score


def recount(raw, receipts=RESULTS):
    with TemporaryDirectory() as work:
        out = Path(work)
        develop.run(raw/"dev",receipts,out)
        for f in ("development.csv","selection.json"):
            assert filecmp.cmp(out/f,receipts/f,shallow=False),f
        reports = {}
        for history in (True,False):
            folder = raw/("dev" if history else "first")
            for p in layout.FRESH:
                key = ("dev-" if history else "")+p
                if not history:
                    counts,_ = pool.pool(folder,p,False)
                    write_json(out/(p+"-pool.json"),counts)
                r = score.score(folder,p,receipts,history)
                if not history:
                    reports[p] = r
                    if p in layout.PANELS:
                        rest = json.loads((receipts/(p+"-remainder.json")).read_text())
                        counts = Counter((q["center"]//256,q["slot"]) for q in rest["records"])
                        groups = remainder.locate(folder,p)
                        assert len(groups)==rest["groups_by_slot"]
                        assert {(i,s):n for i,s,n in groups}==dict(counts)
                write_json(out/(key+".json"),r)
        selection = json.loads((out/"selection.json").read_text())
        write_json(out/"adoption.json",score.adoption(reports,selection))
        write_json(out/"direction.json",direction.report(raw,receipts))
        write_json(out/"audit.json",audit.audit(raw,receipts))
        for f in sorted(out.iterdir()):
            assert filecmp.cmp(f,receipts/f.name,shallow=False),f.name
            print("matched",f.name)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("--receipts",type=Path,default=RESULTS)
    a = p.parse_args()
    recount(a.raw,a.receipts)
