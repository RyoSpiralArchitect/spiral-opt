"""Regression tests for single-call allocation, provenance and fresh discoveries."""
import hashlib
import json
import math
import struct
import unittest

from experiments.allocation_sweep.solver import RULES, run_rule, trace_digest
from spiral_refine_schedule import run_schedule


class AllocationRules(unittest.TestCase):
    def test_layout_first_best_cost_and_replay(self):
        calls = []
        def objective(x):
            y = min((x-0.37)**2, (x+0.63)**2-0.08)
            calls.append((x, y))
            return y
        bounds, budget = (-1.0, 1.0), 128
        run_schedule("p12-interleave", objective, bounds, budget)
        reference_grid = calls[:budget-48]
        self.assertEqual(len(RULES), 36)
        for key, (floor, _, _, _) in RULES.items():
            with self.subTest(key=key):
                calls.clear()
                result = run_rule(key, objective, bounds, budget, capture=True)
                self.assertEqual(calls[:budget-48], reference_grid)
                self.assertEqual(len({x for x, _ in calls}), budget)
                self.assertEqual(result["logical"], result["physical"])
                self.assertEqual(result["scout_calls"] + result["explore_calls"] + result["polish_calls"], budget)
                self.assertGreaterEqual(result["explore_calls"], floor)
                self.assertEqual((result["x"], result["fun"]), min(calls, key=lambda p: p[1]))
                self.assertEqual(result["parabolic_calls"] + result["anchor_calls"], result["polish_calls"])
                digest = hashlib.sha256(b"".join(struct.pack(">dd", *p) for p in calls)).hexdigest()
                self.assertEqual(result["evaluations_sha256"], digest)
                saved = json.loads(json.dumps(result.pop("trace")))
                self.assertEqual([(r[-2], r[-1]) for r in saved], calls)
                self.assertEqual(trace_digest(key, bounds, budget, saved), result["trace_sha256"])
                self.assertEqual(run_rule(key, objective, bounds, budget), result)

    def test_level_plateau_and_reacquiring_a_hidden_valley(self):
        bounds, budget = (-8.0, 8.0), 65
        flat = run_rule("e0-s2-wide-best", lambda x: 1, bounds, budget)
        self.assertEqual(flat["explore_calls"], 48)
        self.assertEqual(flat["x"], bounds[0])
        def well(x):
            return ((x+7.48)/0.09)**2-1 if abs(x+7.48) < 0.09 else 1.0
        result = run_rule("e0-s8-wide-best", well, bounds, budget, capture=True)
        events = result["trace"]
        self.assertTrue(all(p[-1] == 1.0 for p in events[:17]))
        self.assertEqual(events[17][0], "idle_wide")
        self.assertLess(events[17][-1], 0.0)
        self.assertIn(events[18][0], ("parabolic", "anchor_guard"))
        self.assertLess(result["fun"], events[17][-1])
        self.assertEqual(result["physical"], budget)

    def test_widest_and_low_gap_order_against_direct_enumeration(self):
        bounds, budget = (0.0, 4.0), 115
        for strategy in ("low", "wide"):
            result = run_rule(f"e24-s4-{strategy}-best", lambda x:(x-1.73)**2,
                              bounds, budget, capture=True)
            observed = {}
            n = budget-48
            scout = [e[-2] for e in result["trace"][:n]]
            for label, a, c, x, y in result["trace"]:
                if label.startswith(("idle", "quota")):
                    xs = sorted(observed)
                    choices = []
                    for l, r in zip(xs, xs[1:]):
                        if l < l + (r-l)*0.5 < r:
                            index = sum(p <= l for p in scout) - 1
                            rank = int(f"{index:0{(n-2).bit_length()}b}"[::-1], 2)
                            width = round((r-l)/4*(n-1)*1_000_000)
                            value = min(observed[l], observed[r]) if strategy == "low" else 0
                            choices.append((-width, value, rank, l, r))
                    self.assertEqual((a,c), min(choices)[-2:])
                    self.assertEqual(x, a+(c-a)*0.5)
                observed[x] = y

    def test_cost_quota_stagnation_and_scheduling(self):
        smooth = lambda x: (x-0.12745)**2
        quick = run_rule("e0-s2-wide-best", smooth, (-8,8), 128)
        patient = run_rule("e0-s8-wide-best", smooth, (-8,8), 128)
        self.assertLess(quick["polish_calls"], patient["polish_calls"])
        self.assertEqual(quick["fun"], patient["fun"])
        multimodal = lambda x: math.sin(2*x)+math.cos(.3*x)+.01*x*x
        greedy = run_rule("e24-s8-low-best", multimodal, (-8,8), 128, capture=True)
        round_robin = run_rule("e24-s8-low-round", multimodal, (-8,8), 128)
        self.assertNotEqual(greedy["evaluations_sha256"], round_robin["evaluations_sha256"])
        explored = 0
        for step, event in enumerate(greedy["trace"][80:], 1):
            explored += event[0].startswith(("idle", "quota"))
            self.assertGreaterEqual(explored, step*24//48)

    def test_extreme_bounds_exhaustion_and_input_validation(self):
        rule = "e12-s4-wide-best"
        result = run_rule(rule, float, (1.0, math.nextafter(1.0, math.inf)), 96)
        self.assertEqual((result["physical"],result["polish_calls"],result["explore_calls"]), (48,0,0))
        self.assertEqual(run_rule(rule, abs, (-1,1), 50)["physical"], 50)
        for bounds, budget, fun in [((1,1), 100, abs), ((0,math.inf), 100, abs),
                                    ((0,1), 48, abs), ((0,1), 100, lambda x:math.nan)]:
            with self.assertRaises(ValueError):
                run_rule(rule, fun, bounds, budget)


if __name__ == "__main__":
    unittest.main()
