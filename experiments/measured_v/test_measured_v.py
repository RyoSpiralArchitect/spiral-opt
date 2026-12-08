import json
import math
import unittest

from experiments import flank_reopen
from experiments.measured_v import HERE, design, geometry, minimize, run


# First occurrences in a development prefix, with the six parameters used by the callback.
PAID_GAIN = (7, (6.589469676332818, -1., -5.546706429976394, 1.301806233807811,
                 .13891196675131956, 5.535463200574046))
PAID_LOSS = (3, (-13.100595234462295, 1., 9.856540659756302, 1.278563802069891,
                 .16394222985892545, 4.604313510994871))
UNRESERVED = (2, (-8.702685158421229, -1., 5.869784735422893, 1.1123506003566543,
                  .12264793155897172, 5.877205799523825))


class MeasuredVTests(unittest.TestCase):
    def solve(self, case, rule):
        slot, p = case
        tick, family, width, regime = design.CELLS[slot]
        evaluate = design.objective(p, family, width, regime)
        calls = []
        def callback(x):
            y = evaluate(x)
            calls.append((x, y))
            return y
        result = run(rule, callback, (-16, 16), phase=tick / 8, capture=True)
        self.assertEqual(calls, result["observations"])
        self.assertEqual((len(calls), result["logical"], result["physical"]), (256, 256, 256))
        self.assertEqual(result["fun"], min(y for _, y in calls))
        return result

    def test_height_moves_the_last_paid_call(self):
        measured = self.solve(PAID_GAIN, "diagnostic")
        control = self.solve(PAID_GAIN, "return")
        parent = self.solve(PAID_GAIN, "parent")
        self.assertEqual(measured["observations"][:254], parent["observations"][:254])
        self.assertEqual(measured["observations"][:255], control["observations"][:255])
        self.assertEqual(control["observations"][-1], parent["observations"][254])
        self.assertNotEqual(measured["observations"][-1], control["observations"][-1])
        self.assertLessEqual(1 + measured["fun"], 1e-8)
        self.assertGreater(1 + control["fun"], .001)
        self.assertGreater(1 + parent["fun"], .001)
        for key in ("trace_sha256", "decision_sha256", "evaluations_sha256"):
            self.assertEqual(measured[key], self.solve(PAID_GAIN, 576)[key])

    def test_paying_for_the_original_point_retains_a_quadratic_hit(self):
        measured = self.solve(PAID_LOSS, 576)
        control = self.solve(PAID_LOSS, 568)
        parent = self.solve(PAID_LOSS, 0)
        self.assertTrue(measured["decision"]["reserved"])
        self.assertEqual(control["observations"][-1], parent["observations"][254])
        self.assertLessEqual(1 + control["fun"], 1e-8)
        self.assertLessEqual(1 + parent["fun"], 1e-8)
        self.assertGreater(1 + measured["fun"], .001)

    def test_no_reservation_preserves_the_incumbent_path(self):
        result = self.solve(UNRESERVED, 576)
        self.assertFalse(result["decision"]["reserved"])
        slot, params = UNRESERVED
        tick, family, width, regime = design.CELLS[slot]
        old = flank_reopen.run(119, design.objective(params, family, width, regime),
                               (-16, 16), phase=tick / 8, capture=True)
        self.assertEqual(result["observations"], old["observations"])
        self.assertEqual(result["evaluations_sha256"], old["evaluations_sha256"])

    def test_crossing_requires_an_observed_positive_response(self):
        offer = dict(bottom=0., y=.2, probe=.3, steep=1., drop=.3, predicted=-.1)
        valid = geometry.correction(offer, .1, .7)
        self.assertAlmostEqual(valid["full"], .2)
        self.assertAlmostEqual(valid["half"], .25)
        self.assertFalse(geometry.correction(offer, .1, valid["full"])["full_ok"])
        for y in (-.1, .6, math.inf, math.nan):
            with self.subTest(y=y):
                rejected = geometry.correction(offer, y, .7)
                self.assertEqual((rejected["full"], rejected["half"]), (.7, .7))
        with self.assertRaises(ValueError):
            run(576, abs, (-1, 1), budget=255)

    def test_published_adoption_runs_the_recorded_policy(self):
        rule = json.loads((HERE / "results/adoption.json").read_text())["rule"]
        objective = lambda x: abs(x - .3)
        actual = minimize(objective, (-16, 16), capture=True)
        expected = run(rule, objective, (-16, 16), capture=True)
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual["observations"]), 256)

    def test_coincident_control_needs_a_strictly_lower_observed_height(self):
        from experiments.measured_v.coincident_control import choose

        p = (-13.116272386975895, -1., 9.266277694829299, 1.0513530169566767,
             .22543247591547794, 6.287188189460252)
        tick, family, width, regime = design.CELLS[12]
        f = design.objective(p, family, width, regime)
        parent = flank_reopen.run(119, f, (-16, 16), phase=tick/8, capture=True)
        paid = parent["observations"]
        pre, probe, last = paid[:254], paid[254], paid[255][0]
        old = parent["decision"]["offer"]
        x, flags = choose(pre, probe, old, last)
        self.assertEqual(flags, (True, True, True))
        self.assertGreater(1 + parent["fun"], .001)
        self.assertLessEqual(1 + f(x), .001)
        prediction = geometry.offer(pre, (-16, 16), math.nan)["predicted"]
        self.assertEqual(choose(pre, (probe[0], prediction), old, last), (last, (True, False, False)))
