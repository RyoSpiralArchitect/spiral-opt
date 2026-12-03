"""Pay for a common uniform scout once and choose one fixed continuation."""
import hashlib
import math
import struct

from experiments.adaptive_scout import solver as legacy_audit
from spiral_refine import _minima
from spiral_refine_schedule import run_schedule
from . import relief
from .solver import _grid


ROUTER_ID = "routed-four"
LEGACY = "p12-interleave"
RELIEF = "r-spread-steep-off"
_VALUE = struct.Struct(">d")
_PAIR = struct.Struct(">dd")
_LEGACY_PAID = {"uniform_grid", "infill", "local_parabolic", "local_anchor_guard", "local_anchor_interleave"}


def _branch(count):
    return LEGACY if count >= 4 else RELIEF


class _Replay:
    """Read an exact ordered prefix at most once without invoking the objective."""
    def __init__(self, paid, limit):
        self.paid = paid
        self.limit = limit
        self.reads = 0

    def read(self, x):
        if self.reads == self.limit:
            raise RuntimeError("selected solver attempted to overread its replay")
        saved_x, y = self.paid[self.reads]
        if _VALUE.pack(x) != _VALUE.pack(saved_x):
            raise RuntimeError("selected solver requested a different binary64 coordinate")
        self.reads += 1
        return y


def _router_hash(bounds, budget, basin_count, branch, charged, eval_hash, decision_hash):
    h = hashlib.sha256(b"spiral-opt/routed-four/v1\0")
    h.update(struct.pack(">ddQQQ", *bounds, budget, basin_count, charged))
    h.update(branch.encode("ascii") + b"\0")
    h.update(bytes.fromhex(eval_hash))
    h.update(bytes.fromhex(decision_hash))
    return h.hexdigest()


def trace_digest(bounds, budget, trace):
    """Reconstruct both the branch choice and router digest from a captured trace."""
    branch, events = trace["branch"], trace["selected_trace"]
    if branch == LEGACY:
        paid = [e[-2:] for e in events if e[0] in _LEGACY_PAID]
        selected = legacy_audit.trace_digest(events)
    elif branch == RELIEF:
        paid = [e[-2:] for e in events]
        selected = relief.trace_digest(RELIEF, bounds, budget, events)
    else:
        raise ValueError("unrecognized captured branch")
    n = budget-48
    probes = _grid(*bounds, n)[0]
    if len(paid) < n or any(_VALUE.pack(x) != _VALUE.pack(row[0]) for x, row in zip(probes, paid)):
        raise ValueError("invalid uniform prefix")
    basin_count = len(_minima([r[1] for r in paid[:n]]))
    if trace["basin_count"] != basin_count or branch != _branch(basin_count):
        raise ValueError("captured branch or count differs from the paid scout")
    h = hashlib.sha256(b"".join(_PAIR.pack(*p) for p in paid)).hexdigest()
    return _router_hash(bounds, budget, basin_count, branch, len(paid), h, selected)


def run_router(fun, bounds, budget, capture=False):
    """Use the published interleaved solver on scouts with at least four minima.

    All other scouts go to the fixed relief rule r-spread-steep-off. The valley
    count follows the incumbent's ranking of whole equal plateaus, before any cap.
    The chosen source requests the grid prefix internally. These reads use values
    already paid for and are reported in prefix_replay_reads. On legacy runs a
    second trace-only replay recovers the incumbent's detailed decisions from
    its paid (x, f(x)) history; audit_replay_reads reports its read count.
    One physical/logical evaluation is charged per external objective callback.
    """
    if type(budget) is not int or not 50 <= budget < 2**64:
        raise ValueError("budget must leave two scout evaluations and fit uint64")
    lo, hi = map(float, bounds)
    bounds = (lo, hi)
    if not lo < hi or not math.isfinite(hi-lo):
        raise ValueError("finite ordered bounds with finite span required")
    paid = []
    digest = hashlib.sha256()

    def charge(x):
        if len(paid) >= budget or not lo <= x <= hi:
            raise RuntimeError("external evaluation out of bounds or over budget")
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("objective must return finite scalars")
        paid.append((x, y))
        digest.update(_PAIR.pack(x,y))
        return y

    n = budget-48
    scout = [charge(x) for x in _grid(lo, hi, n)[0]]
    basin_count = len(_minima(scout))
    branch = _branch(basin_count)
    prefix = _Replay(paid, n)

    def continue_from_scout(x):
        return prefix.read(x) if prefix.reads < n else charge(x)

    audit_reads = 0
    if branch == LEGACY:
        result = run_schedule(LEGACY, continue_from_scout, bounds, budget)
        if result["infill_calls"] != 0:
            raise RuntimeError("unexpected midpoint infill with four initial brackets")
        explore, polish = 0, result["refinement_calls"]
        audit = _Replay(paid, len(paid))
        provenance = legacy_audit.run_scout("uniform", audit.read, bounds, budget, capture=capture)
        audit_reads = audit.reads
        if audit_reads != len(paid) or any(provenance[k] != result[k] for k in
                                           ("physical", "scout_calls", "parabolic_calls", "anchor_calls")):
            raise RuntimeError("incumbent's audit replay differs from the paid run")
    else:
        result = relief.run_rule(RELIEF, continue_from_scout, bounds, budget, capture=capture)
        provenance = result
        explore, polish = result["explore_calls"], result["polish_calls"]

    charged, evaluation_hash = len(paid), digest.hexdigest()
    best_x, best_y = min(paid, key=lambda pair: pair[1])
    if not (prefix.reads == n == result["scout_calls"] and
            result["physical"] == result["logical"] == charged == n+explore+polish <= budget and
            result["cache_hits"] == 0 and provenance["evaluations_sha256"] == evaluation_hash and
            _PAIR.pack(best_x,best_y) == _PAIR.pack(result["x"],result["fun"])):
        raise RuntimeError("router and selected numerical trajectory disagree")
    selected_hash = provenance["trace_sha256"]
    router_hash = _router_hash(bounds,budget,basin_count,branch,charged,evaluation_hash,selected_hash)
    out = dict(x=best_x, fun=best_y, physical=charged, logical=charged, cache_hits=0,
               scout_calls=n, scout_best=result["scout_best"], explore_calls=explore, polish_calls=polish,
               parabolic_calls=result["parabolic_calls"], anchor_calls=result["anchor_calls"],
               branch=branch, basin_count=basin_count, prefix_replay_reads=prefix.reads, audit_replay_reads=audit_reads,
               evaluations_sha256=evaluation_hash, selected_trace_sha256=selected_hash, trace_sha256=router_hash)
    if capture:
        out["trace"] = dict(branch=branch, basin_count=basin_count, selected_trace=provenance["trace"])
    return out
