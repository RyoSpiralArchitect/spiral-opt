import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spiral_refine import run_id, _vertex
from spiral_refine_schedule import SCHEDULES, run_schedule, _refine


CASES = (
    ((-1, 3), lambda x: math.sin(11*x)+0.13*x*x),
    ((-2, 1), lambda x: (x+0.732)**2),
    ((0, 2), lambda x: -x),
    ((0, 2), lambda x: 0.0),
    ((0, 1), lambda x: 0.0 if 0.25 < x < 0.61 else 2.0),
    ((1, 1+341*math.ulp(1.0)), lambda x: x),
    ((1, math.nextafter(1.0, 2)), lambda x: -x),
)


def recording(f):
    rows = []
    def objective(x):
        y = f(x)
        rows.append((x, y))
        return y
    return objective, rows


@pytest.mark.parametrize("schedule,local", [("anchor","anchor"), ("p12-free","parabolic")])
@pytest.mark.parametrize("bounds,objective", CASES)
@pytest.mark.parametrize("budget", [256, 513])
def test_frozen_exact_equivalence(schedule, local, bounds, objective, budget):
    fun, first = recording(objective)
    ref = run_id(f"k4-r12-end-infill-{local}-equal", fun, bounds, budget)
    fun, second = recording(objective)
    new = run_schedule(schedule, fun, bounds, budget)
    assert [x.hex() for x,y in first] == [x.hex() for x,y in second]
    assert {k:new[k] for k in ref} == ref


@pytest.mark.parametrize("name", SCHEDULES)
def test_every_schedule_ledger(name):
    f, observed = recording(lambda x: math.cos(17*x) + (x-0.231)**2)
    r = run_schedule(name, f, (0, 1), 256)
    assert (r["x"],r["fun"]) == min(observed,key=lambda p:p[1])
    assert r["physical"] == r["logical"] == len(observed) <= 256
    assert r["scout_calls"] + r["infill_calls"] + r["refinement_calls"] == len(observed)
    assert r["parabolic_calls"] + r["anchor_calls"] == r["refinement_calls"]
    assert 0 <= r["parabolic_improvements"] <= r["parabolic_calls"] <= r["refined_brackets"]*SCHEDULES[name][0]
    assert all(0 <= x <= 1 for x,y in observed)
    assert r["scout_best"] == min(y for x,y in observed[:208])


@pytest.mark.parametrize("policy", ["free", "interleave", "stopfail"])
def test_per_bracket_decisions_against_paid_coordinates(policy):
    # A sampled spike is optimal; the smooth unequal exterior still permits
    # three-point vertex proposals on successive state updates.
    f = lambda x: 0.0 if x == 0.0 else (x+0.27)**2 + 1.0
    objective, rows = recording(f)
    a, b, c = -1.0,0.0,1.0
    known = {a,b,c}
    fa,fb,fc = map(f, (a,b,c))
    paid, improved = _refine(objective,a,b,c,fa,fb,fc,known.copy(),8,policy)
    kinds, flags = [], []
    for x,y in rows:
        trial = _vertex(a,b,c,fa,fb,fc,known)
        is_parabolic = trial is not None and trial == x
        kinds.append(is_parabolic)
        if is_parabolic:
            flags.append(y < fb)
        known.add(x)
        if y < fb:
            if x < b:
                c,fc = b,fb
            else:
                a,fa = b,fb
            b,fb = x,y
        elif x < b:
            a,fa=x,y
        else:
            c,fc=x,y
    assert paid == sum(kinds) and improved == sum(flags) and paid <= 8
    assert kinds[0] and not flags[0] and len(rows) == 12
    if policy == "interleave":
        assert paid > 1 and not any(x and y for x,y in zip(kinds,kinds[1:]))
    elif policy == "stopfail":
        assert paid == 1
    else:
        assert paid > 1 and any(x and y for x,y in zip(kinds,kinds[1:]))


def test_catalog_and_invalid_schedules():
    assert len(SCHEDULES) == 14 and SCHEDULES["anchor"] == (0,"free")
    assert "p1-stopfail" not in SCHEDULES and "p1-interleave" not in SCHEDULES
    with pytest.raises(ValueError):
        run_schedule("p1-stopfail",abs,(-1,1),256)
