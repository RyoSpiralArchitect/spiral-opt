import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spiral_bracket import minimize_bracket_1d
from spiral_refine import CANDIDATES, _allowances, _vertex, run_candidate, run_id


def recording(fun):
    calls = []
    def evaluate(x):
        y = fun(x)
        calls.append((x, y))
        return y
    return evaluate, calls


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_candidate_ledger(candidate):
    budget = 257
    center = 0.73219
    objective, calls = recording(lambda x: min((x-center)**2, (x+0.5)**2 + 0.011))
    result = run_id(candidate, objective, (-2, 5), budget)
    cfg = CANDIDATES[candidate]
    n = budget - cfg["k"]*cfg["r"]
    m = result["initial_brackets"]
    assert result["scout_calls"] == n and result["scout_best"] == min(y for _, y in calls[:n])
    assert result["physical"] == result["logical"] == len(calls) <= budget
    assert result["cache_hits"] == 0 and 1 <= m <= cfg["k"]
    assert result["infill_calls"] == ((cfg["k"]-m)*cfg["r"] if cfg["spare"] == "infill" else 0)
    assert result["refinement_calls"] <= m*cfg["r"]
    assert n + result["infill_calls"] + result["refinement_calls"] == len(calls)
    assert (result["x"], result["fun"]) == min(calls, key=lambda p: p[1])
    assert all(-2 <= x <= 5 for x, y in calls)
    assert (calls[0][0], calls[n-1][0]) == (-2, 5)
    expected_second = -2 + 7*((1.5 if cfg["layout"] == "shift" else 1)/(n-1))
    assert calls[1][0] == expected_second


FROZEN_CASES = (
    ((-16, 16), lambda x: (x - 0.272)**2),
    ((0, 2), lambda x: -x),
    ((-1, 1), lambda x: 1.0),
    ((0, 1), lambda x: 0 if 0.30 <= x <= 0.52 or 0.63 <= x <= 0.79 else 2.0),
    ((-2, 4), lambda x: math.sin(x*17) + 0.21*math.sin(x*31)),
    ((1, 1 + 280*math.ulp(1.0)), lambda x: x),
    ((1, math.nextafter(1.0, 2)), lambda x: -x),
)


@pytest.mark.parametrize("bounds,fun", FROZEN_CASES)
@pytest.mark.parametrize("budget", [256, 513])
@pytest.mark.parametrize("spare", ["expire", "infill"])
@pytest.mark.parametrize("mode", ["gold", "anchor"])
def test_previous_api_exact_currency(bounds, fun, budget, spare, mode):
    ref_fun, ref_calls = recording(fun)
    new_fun, new_calls = recording(fun)
    ref = minimize_bracket_1d(ref_fun, bounds, budget, recycle=spare=="infill", anchored=mode=="anchor")
    new = run_id(f"k4-r12-end-{spare}-{mode}-equal", new_fun, bounds, budget)
    assert ref == new
    assert [x.hex() for x,y in ref_calls] == [x.hex() for x,y in new_calls]


def test_catalog_and_rank_ties():
    assert len(CANDIDATES) == 216
    assert [sum(p["k"] == k for p in CANDIDATES.values()) for k in (1, 2, 4)] == [24, 96, 96]
    assert _allowances(4, 12, "ranked") == [16, 13, 11, 8]
    assert _allowances(4, 6, "ranked") == [8, 7, 5, 4]
    for m in range(1,5):
        for r in (6,12,18):
            caps = _allowances(m, r, "ranked")
            assert sum(caps) == m*r and list(reversed(sorted(caps))) == caps


def test_parabola_and_fallback_conditions():
    f = lambda x: (x-0.25)**2
    args = (-1.0, 0.0, 1.0, f(-1), f(0), f(1))
    vertex = _vertex(*args, set())
    assert vertex == pytest.approx(0.25)
    assert _vertex(*args, {vertex}) is None
    assert _vertex(0, 0, 1, 0, 0, 1, set()) is None
    assert _vertex(-1, 0, 1, 0, 0, 0, set()) is None
    assert _vertex(-1, 0, 1, 1, 3, 2, set()) is None
    assert _vertex(-1, 0, 1, 1, 0, 1, set()) is None
    assert _vertex(-1, 0, 1, 1e308, -1e308, 0, set()) == pytest.approx(1/6)


def test_parabolic_first_probe_recovers_quadratic_vertex():
    target = 0.31083
    objective, calls = recording(lambda x: (x-target)**2)
    result = run_id("k1-r12-end-expire-parabolic-equal", objective, (0, 1), 256)
    assert abs(calls[result["scout_calls"]][0] - target) < 1e-14
    assert result["fun"] < 1e-26


@pytest.mark.parametrize("mode", ["gold", "anchor", "parabolic", "hybrid"])
def test_precision_expiration(mode):
    lo, hi = 1.0, math.nextafter(1.0, 2.0)
    result = run_id(f"k4-r18-shift-infill-{mode}-ranked", lambda x: x, (lo, hi), 96)
    assert result["physical"] == result["scout_calls"] == 24


@pytest.mark.parametrize("mode", ["gold", "anchor", "parabolic", "hybrid"])
def test_nonfinite_rejected(mode):
    with pytest.raises(ValueError, match="finite scalar"):
        run_candidate(lambda x: math.inf, (0, 1), 100, 1, 6, "end", "expire", mode, "equal")


def test_hybrid_exact_branch_choice():
    # Unique strict sampled basin with indistinguishable flat exterior.
    pocket = lambda x: min(1., ((x-100.02)/0.08)**2 - 1)
    for objective, reference in ((pocket, "parabolic"), (lambda x: (x-100.37)**2, "gold")):
        f1, calls1 = recording(objective)
        f2, calls2 = recording(objective)
        run_id("k4-r12-end-expire-hybrid-equal", f1, (0, 207), 256)
        run_id(f"k4-r12-end-expire-{reference}-equal", f2, (0, 207), 256)
        assert calls1 == calls2


def test_budget_exhaustion_with_repeated_infill_intervals():
    f, calls = recording(lambda x: 0.)
    result = run_id("k4-r18-end-infill-anchor-ranked", f, (0,1), 74)
    assert result["scout_calls"] == 2 and result["infill_calls"] == 1
    assert len(calls) == result["physical"] <= 74
