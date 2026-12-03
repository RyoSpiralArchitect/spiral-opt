"""Public schedule semantics and trace checks for the relief allocation family."""
import hashlib
import json
import math
import struct
import unittest

from experiments.allocation_sweep import relief
from spiral_refine_schedule import run_schedule


class ReliefRules(unittest.TestCase):
    def test_scout_budget_replay_and_streak_for_every_rule(self):
        bounds, budget = (-2.0, 3.0), 113
        paid = []
        def objective(x):
            f = (x-0.23)**2 + 0.15*math.cos(10*x)
            paid.append((x, f))
            return f
        run_schedule("p12-interleave", objective, bounds, budget)
        reference = paid[:budget-48]
        self.assertEqual(len(relief.RULES), 18)
        for rule in relief.RULES:
            with self.subTest(rule=rule):
                paid.clear()
                r = relief.run_rule(rule, objective, bounds, budget, capture=True)
                self.assertEqual(paid[:budget-48], reference)
                self.assertEqual(r["physical"], budget)
                self.assertEqual(r["polish_calls"]+r["explore_calls"], 48)
                self.assertEqual((r["x"],r["fun"]), min(paid,key=lambda p:p[1]))
                self.assertEqual(r["evaluations_sha256"],
                                 hashlib.sha256(b"".join(struct.pack(">dd",*p) for p in paid)).hexdigest())
                ev = json.loads(json.dumps(r.pop("trace")))
                self.assertEqual(r["trace_sha256"], relief.trace_digest(rule,bounds,budget,ev))
                self.assertEqual(r, relief.run_rule(rule,objective,bounds,budget))
                streak = 0
                for label, _, _, _, _ in ev[budget-48:]:
                    streak = 0 if label in ("spread","contrast") else streak+1
                    self.assertLessEqual(streak, 3)

    def test_flat_spread_and_hidden_midpoint(self):
        # 16 equal original intervals, nearest coprime to 16/golden ratio is 9.
        for mode in ("spread","contrast"):
            flat = relief.run_rule(f"r-{mode}-steep-w16",lambda x:1,(-8,8),65,True)
            self.assertEqual(flat["polish_calls"], 0)
            first = [e[-2] for e in flat["trace"][17:33]]
            self.assertEqual(first, [-8+((8+9*i)%16)+0.5 for i in range(16)])
        def dip(x):
            return ((x-0.52)/0.2)**2-1 if abs(x-0.52) < 0.2 else 1.0
        r = relief.run_rule("r-spread-relative-w16",dip,(-8,8),65,True)
        self.assertTrue(all(e[-1] == 1 for e in r["trace"][:17]))
        self.assertEqual(r["trace"][17][0], "spread")
        self.assertLess(r["trace"][17][-1], 0)
        self.assertIn(r["trace"][18][0], ("anchor_guard","parabolic"))
        self.assertLess(r["fun"], r["trace"][17][-1])

    def test_relief_admission_and_geometry_cutoff(self):
        y = {-1:0.02, 0:0.01, 1:0.03}
        for shift,scale in ((0,1), (-256,4),(7,16)):
            values = {x: shift+scale*v for x,v in y.items()}
            compare = lambda mode,span: relief._eligible(mode,-1,0,1,values,shift,shift+scale,span)
            self.assertTrue(compare("any",16))
            self.assertFalse(compare("relative",16))
            self.assertFalse(compare("steep",32))
            self.assertTrue(compare("steep",1024))
        f = lambda x: (x-.293)**2 + math.sin(x)*.015
        off = relief.run_rule("r-spread-any-off",f,(-1,1),144)
        early = relief.run_rule("r-spread-any-w16",f,(-1,1),144)
        self.assertLess(early["polish_calls"], off["polish_calls"])

    def test_contrast_ranking_and_numerical_exhaustion(self):
        probes, xs, ranks, gaps = relief._spread_grid(-8,8,17)
        v = {x: 0.0 for x in probes}
        v[-5] = -1.0
        samples = relief._SpreadSamples(xs, v, ranks, gaps, "wide", 17)
        self.assertEqual(samples.choose_gap(False,1), (0,1,0.5))
        samples.add(.5,0.0)
        # First eight unspent widest ties include interval [-6,-5] or [-5,-4].
        lo, hi, midpoint = samples.choose_gap(True,1)
        self.assertIn(-5, (lo,hi))
        self.assertEqual(midpoint, (lo+hi)/2)
        r = relief.run_rule("r-spread-any-off",float,(1.0,math.nextafter(1.0,math.inf)),96)
        self.assertEqual(r["physical"],48)
        with self.assertRaises(ValueError):
            relief.run_rule("r-spread-any-off",lambda x:math.nan,(0,1),256)


if __name__ == "__main__":
    unittest.main()
