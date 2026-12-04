"""Experimental refinement of the B−4 geometry decision."""
from .solver import run_rule

LOCKED_RULE = "admit__best_age-le-16+flat_steps-le-0.5__veto__spacing_balance-le-0.25+vertex_gain-ge-0.00390625"


def run_locked(fun, bounds, budget, capture=False):
    """Run the published correction and return the best actually evaluated point."""
    return run_rule(LOCKED_RULE,fun,bounds,budget,capture=capture)
