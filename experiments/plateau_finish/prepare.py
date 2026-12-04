"""Verify the prior registries, then write the two larger, disjoint parameter streams."""
import argparse
import hashlib
import json
from pathlib import Path
from experiments.affine_finish.common import sha,write_json
from experiments.budget_three_valleys import prepare as budget
from experiments.local_ripple import prepare as curvature
from experiments.veto_finish import prepare as veto
from experiments.bilateral_finish import prepare as bilateral
from experiments.plateau_finish import design,lock


def draw(n,seed,seen,path=None):
    digest=hashlib.sha256()
    skips=[]
    count=0
    tmp=path.with_suffix(".pending") if path else None
    file=tmp.open("wb") if tmp else None
    try:
        for idx,p in enumerate(design.parameters(seed)):
            if p[0] in seen:
                skips.append(dict(draw=idx,center_hex=p[0].hex()))
                continue
            seen.add(p[0])
            packed=budget.prior.PARAM.pack(*p)
            digest.update(packed)
            if file: file.write(packed)
            count+=1
            if count==n: break
    finally:
        if file: file.close()
    if tmp: tmp.replace(path)
    return dict(centers=n,seed=seed,skipped_duplicates=skips,sha256=digest.hexdigest())


def prepare(out):
    lock.verify()
    out.mkdir(parents=True,exist_ok=True)
    seen=budget.prior.historical()
    manifests={}
    for mod,panels in ((budget.prior,budget.prior.PANELS),(budget,budget.PANELS),(curvature,curvature.PANELS),
                       (veto,veto.design.PANELS|veto.design.SHAPES),(bilateral,bilateral.design.PANELS)):
        path=Path(mod.__file__).with_name("results")/"parameters.json"
        old=json.loads(path.read_text())
        assert old["historical_centers"]==len(seen)
        for name,(n,seed) in panels.items():
            full=draw(n,seed,seen) if mod is bilateral else budget.draw_panel(name,n,seed,seen)
            assert full==old["panels"][name]
        assert len(seen)==old["unique_centers_including_history"]
        manifests[mod.__name__]=sha(path)
    before=len(seen)
    assert before==50399168
    panels={}
    for name,(n,seed) in design.PANELS.items():
        panels[name]=draw(n,seed,seen,out/(name+".params"))
        print(name,n,panels[name]["skipped_duplicates"],flush=True)
    write_json(out/"parameters.json",dict(historical_centers=before,unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen),prior_manifests=manifests,
               selection_sha256=lock.SELECTION_SHA256,panels=panels))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    prepare(p.parse_args().output)
