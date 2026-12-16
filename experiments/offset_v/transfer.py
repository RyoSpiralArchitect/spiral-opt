"""Separate, opt-in recalibration after observing a new distribution of tasks."""
import json
from experiments.offset_v import RESULTS, _solve

PANELS = ("stress-transfer-a","stress-transfer-b")
START = 524_288
CENTERS = 2_097_152
POLICIES = ("parent","frozen","additional","union","open")


def modes(policy):
    def read(name):
        return json.loads((RESULTS/(name+".json")).read_text())["modes"]
    old = read("calibration")
    if policy=="frozen":
        return old
    if policy not in ("union","additional"):
        raise ValueError("unknown calibration")
    added = read("recalibration")
    scaled = (old["scaled"] if policy=="union" else [])+added["scaled"]
    return dict(raw=old["raw"],scaled=scaled)


def run(policy, fun, bounds, budget=256, phase=.125, capture=False):
    """The slope check reads one static table for the entire call."""
    if policy not in POLICIES:
        raise ValueError("unknown transfer policy")
    control = policy in ("parent","open")
    return _solve(policy if control else 2007,fun,bounds,budget,phase,capture,None if control else modes(policy))
