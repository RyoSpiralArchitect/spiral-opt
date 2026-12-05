"""Two decisions frozen before fresh-center generation."""
import json
from pathlib import Path
from experiments.affine_finish.common import sha
from experiments.inner_band import lock as previous
from experiments.long_slope.geometry import Rule, PARENT, ALL

DIGEST = "2562c1be809fde0abb5aa16c7e7190f01712c2373b4e4c88fab6bdef159fd057"
RULES = {"window": Rule("either",313,316), "cap": PARENT, "all": ALL}


def verify():
    previous.verify()
    source = Path(__file__).parent
    training = source / "results" / "training"
    assert sha(training/"selection.json") == DIGEST
    selected = json.loads((training/"selection.json").read_text())
    for name in ("window","cap"):
        assert RULES[name] == Rule(**selected["selected"][name]["rule"])
    assert sha(training/"scores.csv.gz") == selected["scores_sha256"]
    assert all(sha(source/f) == h for f,h in selected["sources_sha256"].items())
