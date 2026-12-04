"""Opt-in one-call alternative to the frozen early/late polishing gate."""
from .solver import run_rule

LOCKED_RULE = "symmetric-f1-none0-rany"
SELECTION_SHA256 = "c6185afe545f9a8400d176a5a1ad4bb14acbf6b7d37f56f2063f300994912182"


def run_locked(fun, bounds, budget, capture=False):
    """Pay the parent prefix, then use one bracketed V-fit when a fresh apex is available."""
    return run_rule(LOCKED_RULE, fun, bounds, budget, capture)
