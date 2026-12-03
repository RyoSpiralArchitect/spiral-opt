import math
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from routes import run_route
from spiral_bracket import minimize_bracket_1d


FUNCTIONS = [
    ((-16, 16), lambda x: (x - 1.235) ** 2),
    ((2, 4), lambda x: (x - 3.99999) ** 2),
    ((0, 1), lambda x: -x),
    ((0, 1), lambda x: 0.0 if 0.1 < x < 0.25 or 0.75 < x < 0.91 else 2.0),
    ((0, 1), lambda x: 1.0),
    ((-4, 11), lambda x: math.sin(6*x) + 0.3*math.cos(15*x)),
    ((1.0, math.nextafter(1.0, 2.0)), lambda x: x),
]


def trace(objective):
    calls = []
    def counted(x):
        value = objective(x)
        calls.append((x, value))
        return value
    return counted, calls


@pytest.mark.parametrize("bounds,objective", FUNCTIONS)
@pytest.mark.parametrize("budget", [256, 257, 512, 1024])
def test_frozen_route_reproduced(bounds, objective, budget):
    base, original = trace(objective)
    ref = run_route("bracket4_12", base, bounds, budget, None)
    fresh, observed = trace(objective)
    result = minimize_bracket_1d(fresh, bounds, budget)
    assert [x.hex() for x, _ in observed] == [x.hex() for x, _ in original]
    assert {key: result[key] for key in ref} == ref
    assert result["infill_calls"] == 0
    assert result["refinement_calls"] == len(observed) - result["scout_calls"]


@pytest.mark.parametrize("bounds,objective", FUNCTIONS)
def test_recycled_ledger_and_incumbent(bounds, objective):
    observed_fun, calls = trace(objective)
    budget = 257
    result = minimize_bracket_1d(observed_fun, bounds, budget, recycle=True)
    assert result["logical"] == result["physical"] == len(calls) <= budget
    assert len(calls) == result["scout_calls"] + result["infill_calls"] + result["refinement_calls"]
    assert result["cache_hits"] == 0 and result["scout_calls"] == budget - 48
    assert (result["x"], result["fun"]) == min(calls, key=lambda p: p[1])
    assert result["scout_best"] == min(y for _, y in calls[:budget - 48])
    m = result["initial_brackets"]
    assert 1 <= m <= 4 and result["infill_calls"] <= 12*(4 - m)
    assert result["refined_brackets"] <= m and result["refinement_calls"] <= 12*m
    if m == 4:
        frozen, expected = trace(objective)
        minimize_bracket_1d(frozen, bounds, budget)
        assert expected == calls


def test_exact_midpoints_and_reranking():
    budget = 256
    n = budget - 48
    grid = [i / (n - 1) for i in range(n)]
    slots = 36
    intervals = [math.floor((j + 0.5)*(n - 1)/slots) for j in range(slots)]
    mids = [grid[i] + (grid[i+1] - grid[i])*0.5 for i in intervals]
    target = mids[0]
    objective, calls = trace(lambda x: -1.0 if x == target else 1.0)
    result = minimize_bracket_1d(objective, (0, 1), budget, recycle=True)
    assert result["initial_brackets"] == result["refined_brackets"] == 1
    assert result["infill_calls"] == slots and result["refinement_calls"] == 12
    assert [x for x, _ in calls[n:n + slots]] == mids
    assert result["scout_best"] == 1.0 and (result["x"], result["fun"]) == (target, -1.0)
    i = intervals[0]
    assert all(grid[i] < x < grid[i+1] for x, _ in calls[n + slots:])


def test_partial_midpoint_collisions_expire():
    lo, hi = 1.0, 1.0 + 280*math.ulp(1.0)
    objective, calls = trace(lambda x: x)
    result = minimize_bracket_1d(objective, (lo, hi), 256, recycle=True)
    assert 0 < result["infill_calls"] < 36
    added = [x for x, _ in calls[result["scout_calls"]:]]
    assert len(set(added)) == len(added)
    assert set(added).isdisjoint(x for x, _ in calls[:result["scout_calls"]])


def test_standalone_with_stdlib_only(tmp_path):
    source = tmp_path / "spiral_bracket.py"
    source.write_bytes((ROOT / source.name).read_bytes())
    script = ("import runpy, sys; f=runpy.run_path(sys.argv[1])['minimize_bracket_1d']; "
              "assert f(abs, (-1,1), recycle=True)['physical'] <= 512")
    subprocess.run([sys.executable, "-I", "-S", "-c", script, str(source)], cwd=tmp_path, check=True)


@pytest.mark.parametrize("bounds,budget", [((0, 0), 256), ((math.nan, 2), 256), ((0, 1), 255)])
def test_bad_inputs_before_observation(bounds, budget):
    with pytest.raises(ValueError):
        minimize_bracket_1d(lambda _: pytest.fail("unexpected evaluation"), bounds, budget)


def test_reject_nonfinite_value():
    with pytest.raises(ValueError, match="finite scalar"):
        minimize_bracket_1d(lambda _: math.inf, (0, 1))


@pytest.mark.parametrize("recycle", [False, True])
@pytest.mark.parametrize("bounds,objective", FUNCTIONS)
def test_anchor_modes_retain_the_best_and_respect_costs(bounds, objective, recycle):
    observed, calls = trace(objective)
    r = minimize_bracket_1d(observed, bounds, 257, recycle=recycle, anchored=True)
    assert (r["x"], r["fun"]) == min(calls, key=lambda p: p[1])
    assert r["logical"] == r["physical"] == len(calls) <= 257
    assert len(calls) == r["scout_calls"] + r["infill_calls"] + r["refinement_calls"]
    assert r["refinement_calls"] <= r["initial_brackets"] * 12
    after_grid = [x for x, _ in calls[r["scout_calls"]:]]
    assert len(after_grid) == len(set(after_grid))
    assert set(after_grid).isdisjoint(x for x, _ in calls[:r["scout_calls"]])


def test_anchor_retains_the_observed_well_when_both_first_golden_probes_hit_plateau():
    def pocket(x):
        return min(1.0, ((x - 100.02) / 0.08)**2 - 1.0)

    plain = minimize_bracket_1d(pocket, (0, 207), 256)
    anchored = minimize_bracket_1d(pocket, (0, 207), 256, anchored=True)
    assert plain["fun"] == plain["scout_best"] == anchored["scout_best"] < 0
    assert plain["x"] == 100.0 and anchored["fun"] < -0.999
    assert plain["refinement_calls"] == anchored["refinement_calls"] == 12


def test_anchor_tries_opposite_side_if_longer_side_probe_collides():
    from spiral_bracket import _GOLDEN_SHORT, _anchored
    observed = []
    def objective(x):
        observed.append(x)
        return 1.0
    _anchored(objective, -1.0, 0.0, 1.0, 0.0, {-1.0, -_GOLDEN_SHORT, 0.0, 1.0})
    assert observed[0] == _GOLDEN_SHORT and len(set(observed)) == len(observed)
