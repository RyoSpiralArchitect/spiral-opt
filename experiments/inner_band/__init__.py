"""Observed inner-shape finishing rule in the short-side 6.5–7 half-width band."""
from types import FunctionType
import hashlib

from experiments import short_flank
from experiments.affine_finish.solver import canonical
from experiments.inner_band import geometry,lock


class BandDecision(short_flank.ShortFlankDecision):
    def __init__(self, mode, budget):
        super().__init__()
        self.mode = mode
        self.budget = budget
        self.in_band = False
        self.shape = None
        self.choices = dict.fromkeys(lock.RULES,False)

    def accepts(self, rule, rows):
        if super().accepts(rule,rows):
            return True
        self.in_band = self.budget==256 and geometry.in_band(self.profile)
        if self.in_band:
            self.shape = geometry.shape(self.points,self.vertex)
            span = self.profile.runs[1][0]
            self.choices = {key:geometry.accepts(name,windows,self.shape,span)
                            for key,(name,windows) in lock.RULES.items()}
        return self.choices[self.mode]


def run(mode, fun, bounds, budget, capture=False):
    if mode not in lock.RULES:
        raise ValueError("unknown inner-band finish")
    extension = BandDecision(mode,budget)
    parent = short_flank.run_locked
    # Each run has a private decision object. The published parent's branch order is retained.
    scope = dict(parent.__globals__,ShortFlankDecision=lambda:extension,LOCKED_RULE="inner-band-"+lock.RULES[mode][0])
    entry = FunctionType(parent.__code__,scope,parent.__name__,parent.__defaults__)
    result = entry(fun,bounds,budget,capture)
    old = result["decision"]["final_offer"]
    offer = dict(old,short_flank_selection_sha256=old["selection_sha256"],selection_sha256=lock.DIGEST,
                 inner_band=extension.in_band,inner_shape=extension.shape,band_votes=extension.choices,band_mode=mode)
    decision = dict(result["decision"],final_offer=offer)
    choice = hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0"+canonical(decision)).digest()
    trace = hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"+bytes.fromhex(result["evaluations_sha256"])+choice)
    return dict(result,decision=decision,decision_sha256=choice.hex(),trace_sha256=trace.hexdigest())


def run_locked(fun,bounds,budget,capture=False):
    return run("inner_shape",fun,bounds,budget,capture)
