"""Opt-in exterior-height and secant rule for the last paid evaluation."""
from .solver import run_rule

LOCKED_RULE = "edge_height-le-0.97&outer_strength-le-0.75|radius-ge-0.45&across-ge-0.8"
SELECTION_SHA256 = "8b408cac1e609dfd17823e4a413c4b5e0949d827174b5c2acd80e6770db36b27"


def run_locked(fun, bounds, budget, capture=False):
    return run_rule(LOCKED_RULE,fun,bounds,budget,capture=capture)
