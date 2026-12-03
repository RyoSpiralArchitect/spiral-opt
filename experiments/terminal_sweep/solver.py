"""Stop the parent relief rule's spread-first schedule for a final polish window."""
import hashlib
import math

from experiments.allocation_sweep import relief
from experiments.allocation_sweep.solver import _HEADER, _PAIR, _Valley
from spiral_refine import _minima


PARENT = "r-spread-steep-off"
ZERO_ID = "t0-active"
CUTOFFS = (2, 4, 6, 8, 12, 16, 24, 32)
MODES = ("active", "reopen", "vertex")
RULES = {f"t{k}-{mode}": (k, mode) for k in CUTOFFS for mode in MODES}
LABELS = (*relief._LABELS, "terminal_spread", "terminal_parabolic",
          "terminal_anchor_guard", "terminal_anchor_interleave")
_TAG = {s: bytes([i]) for i, s in enumerate(LABELS)}


def _trace_start(rule_id, bounds, budget):
    if rule_id == ZERO_ID:
        return relief._trace_start(PARENT, bounds, budget)
    return hashlib.sha256(b"spiral-opt/terminal-sweep/v1\0" + rule_id.encode("ascii") +
                          b"\0" + _HEADER.pack(*bounds, budget))


def trace_digest(rule_id, bounds, budget, events):
    """Hash the ordered start parameters and paid, labeled binary64 events."""
    digest = _trace_start(rule_id, bounds, budget)
    for label, a, c, x, y in events:
        digest.update(_TAG[label] + _PAIR.pack(a, c) + _PAIR.pack(x, y))
    return digest.hexdigest()


def _ranked_valleys(samples, lowest, highest, steep):
    # A constant scout supplies no evidence for a preferred location.
    if highest == lowest:
        return []
    xs, values = samples.xs, samples.values
    minima = _minima([values[x] for x in xs])
    if not steep:
        return [_Valley(xs[i]) for i in minima[:4]]
    found = []
    for i in minima:
        a, b, c = xs[max(0, i-1)], xs[i], xs[min(len(xs)-1, i+1)]
        if relief._eligible("steep", a, b, c, values, lowest, highest, samples.span):
            found.append(_Valley(b))
            if len(found) == 4:
                break
    return found


def _admit_dip(valleys, samples, a, c, x, y, lowest, highest, steep):
    values = samples.values
    if y >= min(values[a], values[c]):
        return
    valleys[:] = [v for v in valleys if v.b != a and v.b != c]
    if not steep or relief._eligible("steep", a, x, c, values, lowest, highest, samples.span):
        valleys.append(_Valley(x))
        valleys.sort(key=lambda v: (values[v.b], v.b))
        del valleys[4:]


def run_rule(rule_id, fun, bounds, budget, capture=False):
    """Run the exact parent prefix and a fixed-length, observation-only polish window.

    Before the final cutoff paid calls use r-spread-steep-off's grid, gap
    priority, steep admissions, guarded interpolation and local tenures.
    A zero cutoff is the parent fidelity reference, outside the ranked sweep.

    Active retains only still-active valleys, extending their tenure; reopen
    and vertex assemble fresh tenures from the four lowest discrete minima
    among all paid coordinates (unless the panel is flat). Reopen interleaves
    guarded interpolation and contraction; vertex permits consecutive guarded
    interpolations. Each terminal tenure allows up to 16 paid polish probes.
    A spent tenure leaves the pool, and fresh strict dips can enter the pool
    during fallback exploration. When no live valley permits a fresh local
    probe, bisect a wide interval in the frozen parent's spatial order.

    prefix_sha256 covers actual big-endian x,f pairs paid before the switch,
    or the full measured trace if exhaustion prevents reaching the cutoff.
    """
    if rule_id == ZERO_ID:
        cutoff, mode = 0, "active"
    elif rule_id in RULES:
        cutoff, mode = RULES[rule_id]
    else:
        raise ValueError(f"unknown terminal rule {rule_id!r}")
    if type(budget) is not int or not 50 <= budget < 2**64:
        raise ValueError("budget must leave two uniform probes and fit uint64")
    lo, hi = map(float, bounds)
    span = hi-lo
    if not lo < hi or not math.isfinite(span):
        raise ValueError("finite ordered bounds with finite span required")

    n = budget-48
    probes, xs, ranks, gaps = relief._spread_grid(lo, hi, n)
    trace = _trace_start(rule_id, (lo, hi), budget)
    evaluated = hashlib.sha256()
    events = [] if capture else None
    grid_prefix = _TAG["grid"] + _PAIR.pack(lo, hi)
    best_x, best, highest, calls = None, math.inf, -math.inf, 0

    def pay(label, a, c, x):
        nonlocal best_x, best, highest, calls
        if calls >= budget or not lo <= x <= hi:
            raise RuntimeError("out-of-bounds or over-budget terminal sweep")
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("objective must return a finite scalar")
        calls += 1
        if y < best:
            best_x, best = x, y
        if y > highest:
            highest = y
        xy = _PAIR.pack(x, y)
        evaluated.update(xy)
        trace.update((grid_prefix if label == "grid" else _TAG[label]+_PAIR.pack(a,c)) + xy)
        if events is not None:
            events.append((label, a, c, x, y))
        return y

    values = {x: pay("grid", lo, hi, x) for x in probes}
    samples = relief._SpreadSamples(xs, values, ranks, gaps, "wide", n)
    scout_best = best
    valleys = _ranked_valleys(samples, best, highest, True)
    explored = polished = parabolic = streak = 0
    terminal_explore = terminal_polish = 0
    prefix_hash = None
    for step in range(48):
        terminal = step >= 48-cutoff
        if step == 48-cutoff:
            prefix_hash = evaluated.hexdigest()
            if mode == "active":
                for v in valleys:
                    v.count = 0
            else:
                valleys = _ranked_valleys(samples, best, highest, False)

        proposal = None
        while valleys and (terminal or streak < 3):
            valley = min(valleys, key=lambda v: (values[v.b], v.b))
            if terminal and mode == "vertex":
                valley.parabolic = False
            proposal = samples.polish(valley)
            if proposal is not None:
                break
            valleys.remove(valley)

        if proposal is None:
            gap = samples.explore()
            if gap is None:
                break
            a, c, x = gap
            y = pay("terminal_spread" if terminal else "spread", a, c, x)
            samples.add(x, y)
            explored += 1
            terminal_explore += terminal
            streak = 0
            _admit_dip(valleys, samples, a, c, x, y, best, highest,
                       steep=not terminal or mode == "active")
        else:
            label, a, c, x = proposal
            y = pay("terminal_"+label if terminal else label, a, c, x)
            samples.add(x, y)
            polished += 1
            terminal_polish += terminal
            streak += 1
            valley.parabolic = label == "parabolic"
            parabolic += valley.parabolic
            valley.count += 1
            if y < values[valley.b]:
                valley.b = x
            if valley.count == (16 if terminal else 12):
                valleys.remove(valley)

    evaluation_hash = evaluated.hexdigest()
    result = dict(x=best_x, fun=best, physical=calls, logical=calls, cache_hits=0,
                  scout_calls=n, scout_best=scout_best, explore_calls=explored,
                  polish_calls=polished, parabolic_calls=parabolic, anchor_calls=polished-parabolic,
                  terminal_calls=terminal_explore+terminal_polish, terminal_explore_calls=terminal_explore,
                  terminal_polish_calls=terminal_polish, prefix_sha256=prefix_hash or evaluation_hash,
                  evaluations_sha256=evaluation_hash, trace_sha256=trace.hexdigest())
    if capture:
        result["trace"] = events
    return result
