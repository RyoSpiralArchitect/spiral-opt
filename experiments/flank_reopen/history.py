"""Read every case of the previous public ledgers and nominate all closed V offers, including ties."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.flank_reopen import design

PREVIOUS = Path(__file__).resolve().parents[1]/"valley_scale/results"
QUERY = np.dtype([("center","<u4"),("slot","u1"),("code","u1"),("flags","u1"),("pad","u1")])
OLD = ("confirm-a","confirm-b","challenge-a","challenge-b")


def extract(source, out, panel):
    out.mkdir(parents=True,exist_ok=True)
    receipt = json.loads((PREVIOUS/"run.json").read_text())
    params = json.loads((PREVIOUS/"parameters.json").read_text())["panels"]["confirm-"+panel[-1]]
    meta = receipt["uncompressed"][panel+".tar.zst"][panel+".ledger"]
    path = source/(panel+".ledger")
    assert path.stat().st_size==meta["bytes"] and sha(path)==meta["sha256"]
    assert sha(source/("confirm-"+panel[-1]+".params"))==params["sha256"]
    challenge = panel.startswith("challenge")
    ns = 6 if challenge else 54
    stride = 128*ns+32
    dense = np.memmap(path,mode="r",dtype="u1").reshape(-1,stride)
    n = len(dense)*64
    assert n == receipt["panels"][panel]["centers"]
    target = out/(panel+".queries")
    temp = target.with_suffix(".pending")
    rows = 0
    residual = np.zeros(60,dtype="i8")
    with temp.open("wb") as stream:
        for first in range(0,len(dense),512):
            pair = dense[first:first+512,:-32].reshape(-1,ns,2)
            code,flags = pair[:,:,0],pair[:,:,1]
            i,j = np.nonzero(((code & 240)==112) & (flags==0))
            rec = np.zeros(len(i),dtype=QUERY)
            rec["center"]=first*64+i
            rec["slot"]=j+(54 if challenge else 0)
            rec["code"]=code[i,j]
            rec.tofile(stream)
            rows += len(rec)
            good=((rec["code"]&3)<2)&(((rec["code"]>>2)&3)==2)
            residual += np.bincount(rec["slot"][good],minlength=60)
    temp.replace(target)
    expected = json.loads((PREVIOUS/(panel+"-extended.json")).read_text())
    for slot in design.PRIMARY if not challenge else ():
        tick,_,width,_,_=design.CELLS[slot]
        cell=expected["blocks"][f"new{tick:+d}"]["families"]["linear_well"]["widths"][str(width)]["strict"]
        assert int(residual[slot])==cell["curvature_residual"]-cell["policies"]["integrated"]["saved"]
    write_json(out/(panel+"-history.json"),dict(centers=n,all_cases=n*ns,closed=rows,
               ledger_sha256=meta["sha256"],parameters_sha256=params["sha256"],
               queries_sha256=sha(target),strict_opportunities_by_slot=residual.tolist()))
    print(panel,rows,sum(int(residual[s]) for s in design.PRIMARY),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("panels",choices=OLD,nargs="+")
    o=p.parse_args()
    for panel in o.panels: extract(o.source,o.out,panel)
