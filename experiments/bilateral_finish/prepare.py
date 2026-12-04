"""Verify past center registries and stream the two disjoint new samples to disk."""
import argparse
import hashlib
import json
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.budget_three_valleys import prepare as budget
from experiments.local_ripple import prepare as curvature
from experiments.veto_finish import prepare as veto
from experiments.bilateral_finish import design, lock


def prepare(out):
    lock.verify()
    out.mkdir(parents=True,exist_ok=True)
    seen=budget.prior.historical()
    manifests={}
    for module,panels in ((budget.prior,budget.prior.PANELS),(budget,budget.PANELS),
                          (curvature,curvature.PANELS),(veto,veto.design.PANELS|veto.design.SHAPES)):
        path=Path(module.__file__).with_name("results")/"parameters.json"
        previous=json.loads(path.read_text())
        assert previous["historical_centers"]==len(seen)
        for name,(n,seed) in panels.items():
            assert budget.draw_panel(name,n,seed,seen)==previous["panels"][name]
        assert len(seen)==previous["unique_centers_including_history"]
        manifests[path.parents[1].name]=sha(path)
    before=len(seen)
    assert before==29427648
    panels={}
    for name,(n,seed) in design.PANELS.items():
        digest=hashlib.sha256()
        skips=[]
        count=0
        tmp=out/(name+".params.pending")
        with tmp.open("wb") as f:
            for draw,params in enumerate(design.parameters(seed)):
                center=params[0]
                if center in seen:
                    skips.append(dict(draw=draw,center_hex=center.hex()))
                    continue
                seen.add(center)
                buf=budget.prior.PARAM.pack(*params)
                digest.update(buf)
                f.write(buf)
                count+=1
                if count==n: break
        tmp.replace(out/(name+".params"))
        panels[name]=dict(centers=n,seed=seed,skipped_duplicates=skips,sha256=digest.hexdigest())
        print(name,n,"skipped",len(skips),flush=True)
    write_json(out/"parameters.json",dict(historical_centers=before,unique_new_centers=len(seen)-before,
               unique_centers_including_history=len(seen),prior_manifests=manifests,
               selection_sha256=lock.SELECTION_SHA256,panels=panels))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    prepare(p.parse_args().output)
