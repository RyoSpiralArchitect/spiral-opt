"""Immutable output of the registered development ranking."""
import json
from pathlib import Path
from experiments.affine_finish.common import sha
from experiments.veto_finish import geometry

RULE_ID = "inner_balance-ge-0.5__quadratic_preference-ge-0.375"
TERMS = (("inner_balance", "ge", .5), ("quadratic_preference", "ge", .375))
SELECTION_SHA256 = "b8a014425d320ee7d9786f87141385f0083199085c50a48738976fb98a49bf7e"


def verify():
    directory = Path(__file__).resolve().parent
    folder = directory/"results"/"training"
    chosen = json.loads((folder/"selection.json").read_text())
    if (sha(folder/"selection.json") != SELECTION_SHA256 or chosen["rule"] != RULE_ID
            or geometry.label(TERMS) != RULE_ID or tuple(map(tuple,chosen["terms"])) != TERMS
            or any(sha(folder/f) != digest for f,digest in chosen["files"].items())
            or any(sha(directory/f) != digest for f,digest in chosen["sources"].items())):
        raise ValueError("development selection differs from lock")
