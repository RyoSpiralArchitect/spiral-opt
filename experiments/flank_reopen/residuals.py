"""Describe the locked rule's remaining primary cases without selecting any new rule."""
import argparse
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import write_json
from experiments.flank_reopen import data,design,selected


def describe(folder,panel):
    rows=data.read_rows(folder/(panel+".rows"))
    linear=(rows["code"]&3)<2
    linear &= ((rows["code"]>>2)&3)==2
    rows=rows[linear & np.isin(rows["slot"],design.PRIMARY)]
    picked=data.choose(design.RULES[selected()],rows)
    out={}
    for w in design.previous.WIDTHS[2:]:
        slots=[s for s in design.PRIMARY if design.CELLS[s][2]==w]
        by_status={}
        for status in design.STATUSES:
            use=np.isin(rows["slot"],slots)&(rows["status"]==status)
            missed=rows[use&~picked]
            by_status[design.STATUS_NAMES[status]]=dict(opportunities=int(use.sum()),saved=int((use&picked).sum()),
                missed=len(missed),missed_with_relaxed_shoulder_support=[
                    int(((missed["bits"]&(1<<bit))!=0).sum()) for bit in (7,8,9)])
        out[str(w)]=by_status
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("work",type=Path);p.add_argument("output",type=Path)
    o=p.parse_args()
    write_json(o.output,{stage:{panel:describe(o.work/stage,panel) for panel in design.PANELS} for stage in ("dev","first")})
