"""Keep a vetoed V when a fixed long flank and a longer observed short run support it."""
from dataclasses import asdict
import hashlib
from types import FunctionType
from experiments import plateau_finish as incumbent
from experiments.affine_finish import solver as finish
from experiments.short_flank import geometry,lock

LOCKED_RULE="short-flank-"+lock.RULE_ID


class ShortFlankDecision:
    """Supply the incumbent's plateau test with a final fallback, scoped to one run."""
    def __init__(self):
        self.points=None
        self.vertex=None
        self.prior_kept=False
        self.profile=None
        self.accepted_depth=0

    def features(self,points,v):
        self.points,self.vertex=points,v
        return incumbent.geometry.features(points,v)

    def accepts(self,rule,rows):
        self.prior_kept=incumbent.geometry.accepts(rule,rows)
        if self.prior_kept:
            return True
        self.profile=geometry.profile(self.points,self.vertex,rows)
        self.accepted_depth=geometry.decision(lock.RULE,self.profile)
        return self.accepted_depth>0


def run_locked(fun,bounds,budget,capture=False):
    extension=ShortFlankDecision()
    entry=incumbent.run_locked
    env=dict(entry.__globals__,geometry=extension,LOCKED_RULE=LOCKED_RULE)
    run=FunctionType(entry.__code__,env,entry.__name__,entry.__defaults__)
    result=run(fun,bounds,budget,capture)
    old=result["decision"]["final_offer"]
    offer=dict(old,plateau_selection_sha256=old["selection_sha256"],selection_sha256=lock.SELECTION_SHA256,
               plateau_protected=extension.prior_kept,short_flank_profile=asdict(extension.profile) if extension.profile else None,
               short_flank_depth=extension.accepted_depth)
    decision=dict(result["decision"],final_offer=offer)
    choice=hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+finish.canonical(decision)).digest()
    trace=hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+bytes.fromhex(result["evaluations_sha256"])+choice)
    return dict(result,decision=decision,decision_sha256=choice.hex(),trace_sha256=trace.hexdigest())
