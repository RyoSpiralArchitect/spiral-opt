"""Opt-in decision between the native last call and a symmetric V estimate."""
from .solver import run_rule

LOCKED_RULE = "anywhere-ge-0.99998474121094|across-le-0.75&outer_strength-le-0.49"
SELECTION_SHA256 = "24cface80e4d0378e4879556ea3c663819d61452796bd08fa1543658fb41ab52"


def run_locked(fun, bounds, budget, capture=False):
    """Evaluate a single final coordinate selected from the paid flank observations."""
    return run_rule(LOCKED_RULE, fun, bounds, budget, capture=capture)
