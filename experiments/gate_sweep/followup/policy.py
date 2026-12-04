"""An observation-only gate composed from a recent-progress region and a narrow-valley region."""
from functools import lru_cache
import importlib.util

from experiments.gate_sweep import solver as original


def region_name(clauses):
    return "+".join(f"{key}-{op}-{threshold:.12g}" for key, op, threshold in clauses)


def regions():
    recent, narrow = {}, {}
    for progress in ("gain4", "gain12", "gain24", "gain_share4"):
        for amount in (1/64, 1/16, 1/8, 1/4, 1/2):
            for shape, levels in (("shoulder", (1/16, 1/8, 1/4, 1/2)),
                                  ("balance", (1/16, 1/4, 1/2)),
                                  ("vertex_gain", (1/4096, 1/1024, 1/256, 1/64))):
                for level in levels:
                    clauses = ((progress,"ge",amount), (shape,"ge",level))
                    recent[region_name(clauses)] = clauses
    for width in (1/512, 1/128, 1/32, 1/8):
        for depth in ("outer", "isolation"):
            for amount in (1/16, 1/4, 1/2, 3/4):
                base = (("resolution","le",width), (depth,"ge",amount))
                for extra in ((), (("balance","ge",1/16),), (("gain4","le",1/4096),)):
                    clauses = base + extra
                    narrow[region_name(clauses)] = clauses
    return recent, narrow


RECENT, NARROW = regions()
REGIONS = {**RECENT, **NARROW}


def candidates():
    yield from ((name,) for name in REGIONS)
    for recent in RECENT:
        for narrow in NARROW:
            yield (recent, narrow)


@lru_cache(maxsize=8)
def clauses_for(rule_id):
    names = rule_id.split("__or__")
    if (len(names) == 1 and names[0] in REGIONS or
            len(names) == 2 and names[0] in RECENT and names[1] in NARROW):
        return tuple(REGIONS[name] for name in names)
    raise ValueError(f"unknown finishing rule {rule_id!r}")


def in_region(clauses, values):
    for key, op, threshold in clauses:
        if op == "ge" and values[key] < threshold or op == "le" and values[key] > threshold:
            return False
    return True


def choose_cutoff(rule_id, values):
    return 4 if any(in_region(group, values) for group in clauses_for(rule_id)) else 2


@lru_cache(maxsize=4)
def kernel(rule_id):
    # Give the frozen callback/replay implementation a private rule registry.
    # Existing fixed and first-study users keep their own module state.
    groups = clauses_for(rule_id)
    spec = importlib.util.spec_from_file_location("experiments.gate_sweep.followup._kernel", original.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RULES = {rule_id: groups}
    module.choose_cutoff = choose_cutoff
    return module


def run_rule(rule_id, fun, bounds, budget, capture=False):
    return kernel(rule_id).run_rule(rule_id, fun, bounds, budget, capture=capture)


features = original.features
decision_digest = original.decision_digest
trace_digest = original.trace_digest
