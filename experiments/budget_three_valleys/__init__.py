"""Use the observed three-valley exception at a declared 512 evaluations."""
from experiments import flank_height, three_valleys
from experiments.affine_finish.solver import canonical, sha

LOCKED_RULE = "height-with-three-valleys-at-512"
DECISION_TAG = b"spiral-opt/budget-three-valleys/decision/v1\0"
TRACE_TAG = b"spiral-opt/budget-three-valleys/trace/v1\0"


def run_locked(fun, bounds, budget, capture=False):
    """Return the selected solver's paid result and a budget-specific decision receipt."""
    solver = three_valleys if budget == 512 else flank_height
    result = solver.run_locked(fun, bounds, budget, capture=capture)
    child = result["decision"]
    decision = dict(child, policy=LOCKED_RULE, selected_policy=child["policy"],
                    selected_decision_sha256=result["decision_sha256"])
    decision_hash = sha(DECISION_TAG + canonical(decision))
    trace_hash = sha(TRACE_TAG + bytes.fromhex(result["evaluations_sha256"]) + bytes.fromhex(decision_hash))
    return dict(result, decision=decision, decision_sha256=decision_hash, trace_sha256=trace_hash,
                selected_trace_sha256=result["trace_sha256"])
