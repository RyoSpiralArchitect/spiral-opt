"""Observation-only last-call veto for the locked local-curvature policy."""
import hashlib
from types import FunctionType

from experiments import local_ripple as curvature
from experiments.affine_finish import solver as finish
from experiments.veto_finish import geometry, lock

LOCKED_RULE = "curvature-veto-" + lock.RULE_ID


def run_locked(fun, bounds, budget, capture=False):
    """Use the parent's final coordinate when both registered veto conditions hold."""
    paid_points = None
    evidence = dict(selection_sha256=lock.SELECTION_SHA256, curvature_pick=None, features=None, veto=False)

    def valley(points, interval, calls):
        nonlocal paid_points
        shape = curvature.valley(points, interval, calls)
        if shape and shape.local_atom_mask:
            paid_points = points
        return shape

    def choose(rule, shape, offers, native):
        original = curvature.choose(rule, shape, offers, native)
        evidence["curvature_pick"] = original
        if paid_points is not None and original != native:
            values = geometry.features(paid_points, native, original)
            evidence["features"] = values
            evidence["veto"] = geometry.accepts(lock.TERMS, values)
        return native if evidence["veto"] else original

    entry = finish.run_rule
    env = dict(entry.__globals__, valley=valley, choose=choose, RULES={LOCKED_RULE: True})
    kernel = FunctionType(entry.__code__, env, entry.__name__, entry.__defaults__)
    result = kernel(LOCKED_RULE, fun, bounds, budget, capture)
    decision = dict(result["decision"], final_offer=evidence)
    choice = hashlib.sha256(b"spiral-opt/affine-finish/choice/v1\0" + finish.canonical(decision)).digest()
    trace = hashlib.sha256(b"spiral-opt/affine-finish/run/v1\0"
                           + bytes.fromhex(result["evaluations_sha256"]) + choice).hexdigest()
    return dict(result, decision=decision, decision_sha256=choice.hex(), trace_sha256=trace)
