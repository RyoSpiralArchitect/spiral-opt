"""Locally gated 256-call V finish with the locked three-valley finish at 512."""
from dataclasses import dataclass
from types import FunctionType

from experiments import three_valleys
from experiments.flank_height import solver as height
from experiments.local_ripple import geometry
from experiments.local_ripple.lock import ATOMS, RADIUS, RULE_ID

LOCKED_RULE = "local-256-"+RULE_ID+"-three-at-512"


@dataclass(frozen=True)
class Evidence(height.Evidence):
    valleys: int
    local_features: tuple | None
    local_atom_mask: int
    use_v: bool


def valley(points,bounds,budget):
    shape=height.valley(points,bounds,budget)
    if shape is None:
        return None
    h=height.prior.accepts(three_valleys.HEIGHT_RULE,shape)
    count=three_valleys.count_valleys(points,bounds,budget) if budget in (256,512) else 0
    checked=budget==256 and not h and count>=3
    values=geometry.features(points,bounds,budget,RADIUS) if checked else None
    passed=geometry.mask((RADIUS,ATOMS),values) if checked else 0
    use_v=h or (budget==512 and count>=3) or bool(passed)
    return Evidence(**vars(shape),valleys=count,local_features=values,local_atom_mask=passed,use_v=use_v)


def choose(rule,shape,offers,native):
    return offers[height.finish.ACTIONS.index(("symmetric",1.))] if shape and shape.use_v else native


_entry=height.finish.run_rule
_kernel=FunctionType(_entry.__code__,dict(_entry.__globals__,valley=valley,choose=choose,
                                          RULES={LOCKED_RULE:True}),_entry.__name__,_entry.__defaults__)


def run_locked(fun,bounds,budget,capture=False):
    """Spend exactly the selected last call on functions where the parent exhausts its budget."""
    return _kernel(LOCKED_RULE,fun,bounds,budget,capture=capture)
