"""Post-confirmation description of paid minimum gaps, including changes within the same grade."""
import argparse
import json
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.turnback_v import HERE, design
from experiments.turnback_v.score import DETAIL


def examine(folder):
    results = {}
    for panel in design.PANELS:
        report = json.loads((HERE/"results"/(panel+".json")).read_text())
        stream = folder/(panel+".rows")
        assert sha(stream) == report["stream_sha256"]["rows"]
        rows = [r for r in DETAIL.iter_unpack(stream.read_bytes()) if -1/6 <= r[5] <= -1/6+14/8192]
        guarded = [r for r in rows if abs(r[-1]-(1/6+1/128)) <= 6/1024]
        summaries = {}
        for name, changes in (("response",rows),("guarded",guarded)):
            ref = report["policies"][name]["all"]
            assert len(changes) == ref["changed"]
            difference = [r[8]-r[9] for r in changes]
            strict = [r for r in changes if r[8]>.001>=r[9]]
            assert len(strict)==ref["strict"]["gained"]
            summaries[name] = dict(changed=len(changes),centers=len({r[0] for r in changes}),
                                   strict_gains=len(strict),strict_gain_centers=len({r[0] for r in strict}),
                                   better=sum(x>0 for x in difference),equal=sum(x==0 for x in difference),
                                   worse=sum(x<0 for x in difference),largest_improvement=max(difference,default=0),
                                   largest_regression=max([0]+[-x for x in difference]),
                                   better_with_same_grade=sum(r[2]==r[3] and r[8]>r[9] for r in changes))
        results[panel] = summaries
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    write_json(a.out,examine(a.folder))
