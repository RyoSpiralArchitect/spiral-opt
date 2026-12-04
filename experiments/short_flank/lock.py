"""The single asymmetric extension selected before independent sampling."""
from pathlib import Path
import json
from experiments.affine_finish.common import sha
from experiments.short_flank.geometry import Rule

RULE=Rule(2,"exact","half",10.,0.,"none",0.)
RULE_ID="d2-exact-r12-t0-g00"
SELECTION_SHA256="3f5e831ff31b22c23ed25d5582e795562981422087b2d365670cd847c76246d3"


def verify():
    here=Path(__file__).resolve().parent;root=here/"results"/"training"
    saved=json.loads((root/"selection.json").read_text())
    if (sha(root/"selection.json")!=SELECTION_SHA256 or saved["id"]!=RULE_ID or RULE.id!=RULE_ID or saved["rule"]!=vars(RULE)
            or any(sha(root/name)!=h for name,h in saved["files"].items())
            or any(sha(here/name)!=h for name,h in saved["sources"].items())):
        raise ValueError("registered short-flank selection differs from the lock")
