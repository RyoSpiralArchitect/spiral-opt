"""Opt-in observation-based finishing rule locked for the independent follow-up."""
from .policy import run_rule

LOCKED_RULE = "gain_share4-ge-0.5+shoulder-ge-0.25__or__resolution-le-0.03125+isolation-ge-0.5"


def run_locked(fun, bounds, budget, capture=False):
    """Evaluate the locked gate under the supplied physical objective-call budget."""
    return run_rule(LOCKED_RULE, fun, bounds, budget, capture=capture)
