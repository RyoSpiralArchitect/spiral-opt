"""Rebuild seven million historical centers and verify the selection before fresh draws."""
import argparse
import json
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.budget_three_valleys import prepare as recent
from experiments.local_ripple import geometry, lock
from experiments.local_ripple.design import PANELS


def verify_selection():
    folder=Path(__file__).with_name("results")/"training"
    chosen=json.loads((folder/"selection.json").read_text())
    expected=geometry.rule_table()[lock.RULE_ID]
    if (sha(folder/"selection.json")!=lock.SELECTION_SHA256 or chosen["winner"]!=lock.RULE_ID
            or expected!=(lock.RADIUS,lock.ATOMS) or (chosen["radius"],tuple(map(tuple,chosen["atoms"])))!=expected
            or any(sha(folder/name)!=digest for name,digest in chosen["files"].items())
            or any(sha(Path(__file__).with_name(name))!=digest for name,digest in chosen["sources"].items())):
        raise ValueError("selection or frozen sources differ")


def prepare(out):
    verify_selection()
    out.mkdir(parents=True,exist_ok=True)
    seen=recent.prior.historical()
    predecessor_hashes={}
    for module,panels in ((recent.prior,recent.prior.PANELS),(recent,recent.PANELS)):
        archive=Path(module.__file__).with_name("results")/"parameters.json"
        saved=json.loads(archive.read_text())
        assert len(seen)==saved["historical_centers"]
        for name,(n,seed) in panels.items():
            if recent.draw_panel(name,n,seed,seen)!=saved["panels"][name]:
                raise ValueError("previous parameter digest differs "+name)
        assert len(seen)==saved["unique_centers_including_history"]
        predecessor_hashes[archive.parents[1].name]=sha(archive)
    before=len(seen)
    if before!=7374784:
        raise ValueError("wrong historical registry")
    fresh={}
    for name,(n,seed) in PANELS.items():
        fresh[name]=recent.draw_panel(name,n,seed,seen,out/(name+".params"))
        print(name,n,flush=True)
    write_json(out/"parameters.json",dict(historical_centers=before,panels=fresh,
               unique_new_centers=len(seen)-before,unique_centers_including_history=len(seen),
               historical_parameter_manifests=predecessor_hashes,selection_sha256=lock.SELECTION_SHA256))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    prepare(p.parse_args().data)
