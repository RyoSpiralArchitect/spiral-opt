"""Two decisions frozen before fresh-center generation."""
import json
from pathlib import Path
from experiments.affine_finish.common import sha
from experiments.inner_band import lock as previous
from experiments.long_slope.fine import FineRule
from experiments.long_slope.geometry import Rule, PARENT, ALL

COARSE_DIGEST = "2562c1be809fde0abb5aa16c7e7190f01712c2373b4e4c88fab6bdef159fd057"
DIGEST = "ae62772de3bdfb75fb69b43cc20ac66e7918116ef6afd8785f6589941bf78c46"
RULES = {"window": Rule("either",313,316), "cap": PARENT, "all": ALL, "fine": FineRule(3481,3587)}


def verify():
    previous.verify()
    source = Path(__file__).parent
    training = source / "results" / "training"
    assert sha(training/"selection.json") == COARSE_DIGEST
    selected = json.loads((training/"selection.json").read_text())
    for name in ("window","cap"):
        assert RULES[name] == Rule(**selected["selected"][name]["rule"])
    assert sha(training/"scores.csv.gz") == selected["scores_sha256"]
    assert all(sha(source/f) == h for f,h in selected["sources_sha256"].items())
    assert sha(training/"fine-selection.json") == DIGEST
    fine = json.loads((training/"fine-selection.json").read_text())
    assert fine["coarse_selection_sha256"] == COARSE_DIGEST
    assert RULES["fine"] == FineRule(**fine["rule"])
    assert all(sha(training/f) == h for f,h in fine["files"].items())
    assert all(sha(source/f) == h for f,h in fine["sources"].items())
