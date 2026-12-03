import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from routes import BRACKETS, ROUTES, SCOUT_PERCENT, _minima, run_route


@pytest.mark.parametrize("name", ROUTES)
@pytest.mark.parametrize("target", [None, 4.0, 2.001, 3.123])
def test_all_observations_and_budgets(name, target):
    lo, hi, budget = 2.0, 4.0, 257
    observed = []

    def opaque(x):
        assert lo <= x <= hi
        y = 1.0 if target is None else (x - target) ** 2
        observed.append((x, y))
        return y

    result = run_route(name, opaque, (lo, hi), budget, 2)
    assert set(result) == {"x", "fun", "logical", "physical", "scout_calls", "scout_best", "cache_hits"}
    assert result["physical"] == len(observed)
    assert result["logical"] == len(observed) + result["cache_hits"] <= budget
    assert (result["x"], result["fun"]) == min(observed, key=lambda pair: pair[1])
    scout = result["scout_calls"]
    if name == "compact":
        assert (scout, result["scout_best"], observed[0][0]) == (0, None, lo)
        return
    assert [observed[0][0], observed[scout - 1][0]] == [lo, hi]
    x0, scout_best = min(observed[:scout], key=lambda pair: pair[1])
    assert result["scout_best"] == scout_best
    if target == hi:
        assert (result["x"], result["fun"]) == (hi, 0.0)
    if name in SCOUT_PERCENT:
        assert scout == budget * SCOUT_PERCENT[name] // 100
        assert observed[scout][0] == x0
        assert result["logical"] == budget
    elif name in BRACKETS:
        k, r = BRACKETS[name]
        assert scout == budget - k * r
        assert result["cache_hits"] == 0 and result["physical"] == scout + r
        if target == 2.001:
            assert result["fun"] < scout_best
    else:
        assert name == "grid" and scout == result["physical"] == budget


def test_plateau_minima_are_collapsed_ranked_and_separated():
    assert _minima([0, 0, 2, -1, -1, -1, 2, 0]) == [4, 0, 7]
    assert _minima([1, 1, 1, 1]) == [1]


def test_four_brackets_refine_four_distinct_grid_minima():
    sampled = []
    centers = (0.13, 0.32, 0.58, 0.83)

    def objective(x):
        sampled.append(x)
        return min((x - c) ** 2 for c in centers)

    result = run_route("bracket4_12", objective, (0, 1), 256, 19)
    refined = sampled[result["scout_calls"]:]
    assert len(refined) == len(set(refined)) == 48
    for c in centers:
        assert sum(abs(x - c) < 0.02 for x in refined) == 12


def test_float_resolution_stops_before_billing_unmade_queries():
    lo = 1.0
    hi = math.nextafter(lo, math.inf)
    result = run_route("bracket4_24", lambda x: x, (lo, hi), 256, 0)
    assert result["x"] == lo
    assert result["physical"] == result["logical"] == result["scout_calls"] == 160
