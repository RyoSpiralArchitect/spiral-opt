"""Single winner from the registered bilateral-slope screen."""
import json
from pathlib import Path
from experiments.affine_finish.common import sha
from experiments.bilateral_finish.geometry import Rule

RULE = Rule("apex",1,1,True,2**-20,1-2**-20)
RULE_ID = "apex-d11-strength-t00-17"
SELECTION_SHA256 = "9afbfc2d5711c0fd2149f8a9d7fe3d14e6eee73758fa44d3533a41f24a102aca"


def verify():
    here=Path(__file__).resolve().parent
    folder=here/"results"/"training"
    selected=json.loads((folder/"selection.json").read_text())
    if (sha(folder/"selection.json")!=SELECTION_SHA256 or selected["id"]!=RULE_ID or RULE.id!=RULE_ID
            or selected["rule"]!=vars(RULE) or any(sha(folder/n)!=v for n,v in selected["files"].items())
            or any(sha(here/n)!=v for n,v in selected["sources"].items())):
        raise ValueError("bilateral selection differs from the published lock")
