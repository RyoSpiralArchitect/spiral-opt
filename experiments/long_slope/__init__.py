"""Observed-only long-flank decisions on the last call of the exterior-window parent."""
import hashlib
from types import FunctionType
from experiments import inner_band
from experiments.affine_finish.solver import canonical
from experiments.long_slope import geometry


class SlopeDecision(inner_band.BandDecision):
    def __init__(self, budget, rule):
        super().__init__("exterior_window", budget)
        self.rule = rule
        self.interval = None
        self.kept_by_parent = False
        self.added_v = False

    def accepts(self, rule, rows):
        self.kept_by_parent = super().accepts(rule, rows)
        if self.kept_by_parent or self.budget != 256:
            return self.kept_by_parent
        self.interval = geometry.observed(self.points, self.vertex, self.profile)
        if self.interval is not None:
            self.added_v = self.rule.accepts(self.interval[0])
        return self.added_v


def run(mode, fun, bounds, budget, capture=False):
    from experiments.long_slope import lock
    if mode not in lock.RULES:
        raise ValueError(f"unknown slope policy {mode!r}")
    extension = SlopeDecision(budget, lock.RULES[mode])
    parent = inner_band.run
    scope = dict(parent.__globals__, BandDecision=lambda _mode, _budget: extension)
    entry = FunctionType(parent.__code__, scope, parent.__name__, parent.__defaults__)
    result = entry("exterior_window", fun, bounds, budget, capture)
    previous = result["decision"]["final_offer"]
    offer = dict(previous, exterior_selection_sha256=previous["selection_sha256"], selection_sha256=lock.DIGEST,
                 slope_mode=mode, signed_long_interval=extension.interval, slope_added_v=extension.added_v)
    decision = dict(result["decision"], final_offer=offer)
    choice = hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0" + canonical(decision)).digest()
    trace = hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0" + bytes.fromhex(result["evaluations_sha256"]) + choice)
    return dict(result,decision=decision,decision_sha256=choice.hex(),trace_sha256=trace.hexdigest())


def run_locked(fun, bounds, budget, capture=False):
    return run("window", fun, bounds, budget, capture)
