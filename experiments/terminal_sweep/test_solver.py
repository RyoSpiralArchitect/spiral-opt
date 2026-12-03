"""Protect the frozen parent prefix, terminal switch, physical accounting and decisions."""
import hashlib
import json
import math
import struct
import unittest

from experiments.allocation_sweep import relief
from experiments.terminal_sweep import solver


PAIR = struct.Struct(">dd")


def packed(events):
    return b"".join(PAIR.pack(*e[-2:]) for e in events)


class TerminalRules(unittest.TestCase):
    def test_cutoff_zero_reproduces_all_parent_outputs(self):
        objectives = (lambda x: 1.0, lambda x: x, lambda x: (x+0.13)**4,
                      lambda x: min(0.5+x*x, abs(x+0.62)*50, abs(x-0.41)*30))
        bounds = (-1, 1)
        for budget in (50, 71, 256):
            for f in objectives:
                with self.subTest(budget=budget, f=f):
                    parent = relief.run_rule(solver.PARENT, f, bounds, budget, capture=True)
                    zero = solver.run_rule(solver.ZERO_ID, f, bounds, budget, capture=True)
                    self.assertEqual({k: zero[k] for k in parent}, parent)
                    self.assertEqual(zero["prefix_sha256"], parent["evaluations_sha256"])
                    self.assertEqual(zero["terminal_calls"], 0)
                    self.assertNotIn(solver.ZERO_ID, solver.RULES)

    def test_all_cutoffs_match_paid_parent_prefix_and_trace(self):
        def f(x):
            return (x+0.271)**2 + 0.075*math.cos(19*x) + 0.01*math.sin(42*x)
        bounds, budget = (-1, 2), 113
        parent = relief.run_rule(solver.PARENT, f, bounds, budget, capture=True)
        self.assertEqual(len(solver.RULES), 24)
        for rule, (cutoff, _mode) in solver.RULES.items():
            with self.subTest(rule=rule):
                actual = []
                def observed(x):
                    y = f(x)
                    actual.append((x, y))
                    return y
                run = solver.run_rule(rule, observed, bounds, budget, capture=True)
                events = run.pop("trace")
                split = budget-cutoff
                self.assertEqual(packed(actual), packed(events))
                self.assertEqual(events[:split], parent["trace"][:split])
                self.assertEqual(packed(actual[:split]), packed(parent["trace"][:split]))
                self.assertEqual(hashlib.sha256(packed(actual[:split])).hexdigest(), run["prefix_sha256"])
                self.assertEqual(run["evaluations_sha256"], hashlib.sha256(packed(actual)).hexdigest())
                self.assertEqual(run["trace_sha256"], solver.trace_digest(rule, bounds, budget,
                                    json.loads(json.dumps(events))))
                self.assertEqual((run["x"], run["fun"]), min(actual,key=lambda row: row[1]))
                self.assertEqual((run["physical"], run["logical"], len(actual)), (budget, budget, budget))
                self.assertEqual(run["explore_calls"]+run["polish_calls"], 48)
                self.assertEqual(run["parabolic_calls"]+run["anchor_calls"], run["polish_calls"])
                self.assertTrue(all(e[0].startswith("terminal_") for e in events[split:]))
                self.assertEqual(run["terminal_explore_calls"], sum(e[0]=="terminal_spread" for e in events))
                self.assertEqual(run["terminal_calls"], cutoff)
                self.assertEqual(run["terminal_polish_calls"] + run["terminal_explore_calls"], cutoff)
                self.assertEqual(solver.run_rule(rule, f, bounds, budget), run)

    def test_reopening_shallow_basin_and_consecutive_vertices(self):
        bounds, budget = (-2, 2), 256
        quadratic = lambda x: (x-0.217)**2
        active = solver.run_rule("t32-active", quadratic, bounds, budget)
        reopened = solver.run_rule("t32-reopen", quadratic, bounds, budget)
        self.assertEqual(active["terminal_polish_calls"], 0)
        self.assertEqual(reopened["terminal_polish_calls"], 16)
        self.assertLess(reopened["fun"], active["fun"])
        for mode in ("reopen","vertex"):
            run = solver.run_rule("t32-"+mode, lambda x: abs(x-0.217), bounds, budget, True)
            labels = [e[0] for e in run["trace"][-32:]]
            consecutive = any(a==b=="terminal_parabolic" for a,b in zip(labels,labels[1:]))
            self.assertEqual(consecutive, mode=="vertex")

    def test_flat_fallback_new_dip_and_float_exhaustion(self):
        bounds, budget = (-2, 2), 128
        flat = solver.run_rule("t12-reopen", lambda x: 1.0, bounds, budget, True)
        self.assertEqual(flat["terminal_explore_calls"], 12)
        _, left, right, midpoint, _ = flat["trace"][-12]
        center = midpoint + (right-left)/64
        width = (right-left)/4
        def dip(x):
            return ((x-center)/width)**2-1.0 if abs(x-center)<width else 1.0
        for mode in solver.MODES:
            r = solver.run_rule("t12-"+mode, dip, bounds, budget, True)
            self.assertEqual(r["trace"][-12][0], "terminal_spread")
            self.assertNotEqual(r["trace"][-11][0], "terminal_spread")
            self.assertGreater(r["terminal_polish_calls"], 0)

        for rule in [solver.ZERO_ID, "t32-vertex"]:
            r = solver.run_rule(rule, lambda x: 1.0, (1.0, math.nextafter(1.0, 2.0)), 128)
            self.assertEqual(r["terminal_calls"], 0)
            self.assertEqual(r["physical"], 80)
            self.assertEqual(r["prefix_sha256"], r["evaluations_sha256"])
        with self.assertRaises(ValueError):
            solver.run_rule("t4-active", lambda x: math.nan, bounds, budget)
