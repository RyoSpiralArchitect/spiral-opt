"""Immutable winner of the registered exterior plateau screen."""
import json
from pathlib import Path
from experiments.affine_finish.common import sha
from experiments.plateau_finish.geometry import Rule

RULE=Rule(2,1,0.,4.,"both","flat")
RULE_ID="s2-n1-t0-x4-both-flat"
SELECTION_SHA256="5ee3fa1e71e92482525d02da4a68da1af43275e3f8699d985d45f35a7bf0a771"


def verify():
    here=Path(__file__).resolve().parent
    root=here/"results"/"training"
    info=json.loads((root/"selection.json").read_text())
    if (sha(root/"selection.json")!=SELECTION_SHA256 or RULE.id!=RULE_ID or info["id"]!=RULE_ID or info["rule"]!=vars(RULE)
            or any(sha(root/name)!=digest for name,digest in info["files"].items())
            or any(sha(here/name)!=digest for name,digest in info["sources"].items())):
        raise ValueError("plateau rule differs from its published selection")
