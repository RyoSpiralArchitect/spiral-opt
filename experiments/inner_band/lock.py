"""Frozen inner-shape rule and independently fitted exterior-only comparison."""
import json
from pathlib import Path
from experiments.affine_finish.common import sha
from experiments.inner_band import geometry as g

DIGEST = "cf0a4af0f2b0e452c680434b1ae62d537e3d7e897438bb0bc897d5fb7ec4bc55"
INNER = (g.Window(9,1088,1216),)
EXTERIOR = (g.Window(g.EXTERIOR,1000,1016),)
RULES = {"inner_shape":(g.label(INNER),INNER), "exterior_window":(g.label(EXTERIOR),EXTERIOR),
         "whole_band":("whole-band",())}


def verify():
    here=Path(__file__).resolve().parent
    root=here/"results"/"training"
    path=root/"selection.json"
    assert sha(path)==DIGEST
    saved=json.loads(path.read_text())
    for grid,rule in (("inner",INNER),("exterior",EXTERIOR)):
        entry=saved["selected"][grid]
        assert entry["id"]==g.label(rule) and tuple(g.Window(**w) for w in entry["windows"])==rule
    assert all(sha(root/name)==h for name,h in saved["files"].items())
    assert all(sha(here/name)==h for name,h in saved["sources"].items())
