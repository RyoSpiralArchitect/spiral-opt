"""Black-box one-dimensional minimization routes with a shared request ledger.

`grid` spends the full budget on an endpoint-inclusive uniform grid. The initial
grid in `scoutNN` spends floor(NN*budget/100) calls; a fresh compact solver
starts at its first best point and pays again for that point. `compact` starts
at zero projected onto the bounds. Both use v0.18 compact contract-secant with
deterministic tail reuse and session replay within that solver invocation only.

`bracketK_R` reserves K*R calls and grids the remainder. Each maximal run of
equal adjacent grid values with strictly higher neighbors (where present) is
one candidate, represented by its left middle index. In increasing order of
(value, index), take up to K candidates. Bracket each representative by its
immediate grid neighbors, clamped at the endpoints. Bracket interiors are
disjoint; neighboring brackets may share an endpoint. Run golden-section
search for at most R new observations per bracket. A tie retains the left
side. When interior points coincide or round to a known coordinate, stop
that bracket. Unused reservations expire. Each route returns the first best
physical observation across all its phases. A grid counts every call, even
when floating-point rounding produces duplicate coordinates.
"""

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from spiral_opt import minimize_compact_terminal_1d

SCOUT_PERCENT = {"scout25": 25, "scout50": 50, "scout75": 75}
BRACKETS = {f"bracket{k}_{r}": (k, r) for k in (1, 4) for r in (12, 24)}
ROUTES = ("compact", "grid", *SCOUT_PERCENT, *BRACKETS)
GOLDEN_SHORT = (3.0 - math.sqrt(5.0)) / 2.0


def _minima(values):
    candidates = []
    first = 0
    while first < len(values):
        last = first
        while last + 1 < len(values) and values[last + 1] == values[first]:
            last += 1
        if (first == 0 or values[first - 1] > values[first]) and (
            last + 1 == len(values) or values[last + 1] > values[first]
        ):
            candidates.append((first + last) // 2)
        first = last + 1
    return sorted(candidates, key=lambda i: (values[i], i))


def _golden(evaluate, lo, hi, allowance, known):
    width = hi - lo
    left = lo + width * GOLDEN_SHORT
    right = hi - width * GOLDEN_SHORT
    if not lo < left < right < hi or left in known or right in known:
        return
    f_left, f_right = evaluate(left), evaluate(right)
    known.update((left, right))
    for _ in range(allowance - 2):
        if f_left <= f_right:
            hi, right, f_right = right, left, f_left
            left = lo + (hi - lo) * GOLDEN_SHORT
            if not lo < left < right or left in known:
                break
            f_left = evaluate(left)
            known.add(left)
        else:
            lo, left, f_left = left, right, f_right
            right = hi - (hi - lo) * GOLDEN_SHORT
            if not left < right < hi or right in known:
                break
            f_right = evaluate(right)
            known.add(right)


def run_route(name, fun, bounds, budget, seed):
    """Return x, fun, logical, physical, scout_calls, scout_best, and cache_hits.

    Budgets are integers >=256. Every physical call receives a finite in-bounds
    float and must produce a finite scalar. `scout_calls` and `scout_best`
    describe the initial uniform grid (zero and None for pure compact). Only
    the original compact solver can issue logical cache hits. Bracket
    arithmetic on past observations consumes no requests.
    """
    if name not in ROUTES:
        raise ValueError(f"Unknown route {name!r}")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 256:
        raise ValueError("budget must be an integer >=256")
    lo, hi = map(float, bounds)
    width = hi - lo
    if not math.isfinite(width) or not lo < hi:
        raise ValueError("finite, strictly ordered bounds with finite width required")

    best_x, best_value = None, math.inf
    physical = 0

    def evaluate(x):
        nonlocal physical, best_x, best_value
        x = float(x)
        if not lo <= x <= hi:
            raise ValueError("out-of-bounds objective request")
        if physical >= budget:
            raise RuntimeError("objective budget exceeded")
        physical += 1
        y = float(fun(x))
        if not math.isfinite(y):
            raise ValueError("objective must return a finite scalar")
        if y < best_value:
            best_x, best_value = x, y
        return y

    scout_calls = 0
    if name == "grid":
        scout_calls = budget
    elif name in SCOUT_PERCENT:
        scout_calls = budget * SCOUT_PERCENT[name] // 100
    elif name in BRACKETS:
        count, allowance = BRACKETS[name]
        scout_calls = budget - count * allowance

    points, values = [], []
    for i in range(scout_calls):
        if i == scout_calls - 1:
            x = hi
        else:
            x = min(hi, lo + width * (i / (scout_calls - 1)))
        points.append(x)
        values.append(evaluate(x))
    scout_best = best_value if scout_calls else None
    cache_hits = 0

    if name == "compact" or name in SCOUT_PERCENT:
        start = best_x if scout_calls else min(max(0.0, lo), hi)
        sol = minimize_compact_terminal_1d(
            evaluate, bounds=(lo, hi), x0=start, max_requests=budget - scout_calls,
            seed=seed, polisher="contract_secant", reuse="tail", session_reuse=True,
            deterministic=True, objective_revision="strategy-sweep-v1",
        )
        cache_hits = sol["n_cache_hits"]
        if physical - scout_calls != sol["nfev"] or sol["n_requests"] != sol["nfev"] + cache_hits:
            raise RuntimeError("compact solver accounting mismatch")
    elif name in BRACKETS:
        known = set(points)
        for i in _minima(values)[:count]:
            _golden(evaluate, points[max(i - 1, 0)], points[min(i + 1, scout_calls - 1)],
                    allowance, known)

    logical = physical + cache_hits
    if logical > budget:
        raise RuntimeError("logical request budget exceeded")
    return dict(x=best_x, fun=best_value, logical=logical, physical=physical,
                scout_calls=scout_calls, scout_best=scout_best, cache_hits=cache_hits)
