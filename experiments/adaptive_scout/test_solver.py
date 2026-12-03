"""Regression checks for matched scouting, paid histories and trace replay."""
import hashlib
import json
import math
import struct
import unittest

from experiments.adaptive_scout.solver import ARMS, run_scout, trace_digest
from spiral_refine_schedule import run_schedule


class ScoutTests(unittest.TestCase):
    def test_uniform_matches_frozen_observations_and_accounting(self):
        for objective in (
            lambda x: (x+0.73)**2,
            lambda x: float(abs(x) > 0.15),
            lambda x: x,
            lambda x: math.cos(3.7*x) + 0.004*(x-2)**2,
        ):
            for budget in (50, 96, 255, 512):
                with self.subTest(objective=objective, budget=budget):
                    transcripts = [[], []]

                    def observed(which):
                        def evaluate(x):
                            y = objective(x)
                            transcripts[which].append(struct.pack(">dd", x, y))
                            return y
                        return evaluate
                    frozen = run_schedule("p12-interleave", observed(0), (-9, 4), budget)
                    pilot = run_scout("uniform", observed(1), (-9, 4), budget)
                    self.assertEqual(transcripts[0], transcripts[1])
                    self.assertEqual({key: pilot[key] for key in frozen}, frozen)
                    self.assertEqual(pilot["evaluations_sha256"],
                                     hashlib.sha256(b"".join(transcripts[0])).hexdigest())

    def test_determinism_capture_and_local_steps(self):
        def objective(x):
            return math.cos(2*x) + 0.035*x*x

        for arm in ARMS:
            with self.subTest(arm=arm):
                captured = run_scout(arm, objective, (-7.0, 8.0), 257, capture=True)
                events = captured.pop("trace")
                self.assertEqual(captured, run_scout(arm, objective, (-7.0, 8.0), 257))
                self.assertEqual(trace_digest(json.loads(json.dumps(events))), captured["trace_sha256"])
                self.assertEqual(sum(event[0] == "local_parabolic" for event in events), captured["parabolic_calls"])
                self.assertLessEqual(captured["fun"], captured["infill_best"])
                self.assertLessEqual(captured["infill_best"], captured["scout_best"])
                self.assertLessEqual(captured["max_infill_gap"], captured["max_scout_gap"])
                self.assertEqual(captured["physical"], captured["logical"])
                self.assertEqual(captured["physical"], captured["scout_calls"] + captured["infill_calls"]
                                 + captured["refinement_calls"])
                self.assertLessEqual(captured["physical"], 257)
                for event, following in zip(events, events[1:]):
                    if event[0] == "local_parabolic":
                        self.assertIn(following[0], ("local_anchor_interleave", "local_end"))
                original = captured["trace_sha256"]
                events[-1] = ("finish", captured["physical"]+1, captured["x"], captured["fun"])
                self.assertNotEqual(trace_digest(events), original)

    def test_interval_schedule_matches_independent_exhaustive_scoring(self):
        for arm in ("coverage", "adaptive"):
            budget, a, b = 96, -4.0, 6.0
            target = budget-48
            minimum_child = (b-a)/(target-1)/2

            def objective(x):
                return (x+1.2)**2

            result = run_scout(arm, objective, (a, b), budget, capture=True)
            samples = []
            step = 0
            for label, *data in result["trace"]:
                if label == "coarse_grid":
                    samples.append(tuple(data))
                elif label in ("widest", "promising", "fallback_widest"):
                    pairs = list(zip(samples, samples[1:]))
                    wanted = "widest"
                    if arm == "adaptive" and step % 2:
                        allowed = []
                        for (l, fl), (r, fr) in pairs:
                            m = l + (r-l)/2
                            if min(m-l, r-m) >= minimum_child:
                                allowed.append((min(fl, fr), -(r-l), l, r))
                        if allowed:
                            _, _, left, right = min(allowed)
                            wanted = "promising"
                        else:
                            wanted = "fallback_widest"
                    if wanted != "promising":
                        _, left, right = min((-(r-l), l, r) for (l, _), (r, _) in pairs)
                    self.assertEqual((label, *data[:2]), (wanted, left, right))
                    self.assertEqual(data[2], left+(right-left)/2)
                    samples.append(tuple(data[2:]))
                    samples.sort()
                    step += 1
            self.assertEqual(len(samples), target)

    def test_narrow_float_domain(self):
        bounds = (1.0, math.nextafter(1.0, math.inf))
        for arm in ARMS:
            result = run_scout(arm, lambda x: x, bounds, 96, capture=True)
            self.assertEqual(result["x"], 1.0)
            if arm != "uniform":
                self.assertIn(("scout_exhausted", 24), result["trace"])
                self.assertEqual(result["scout_calls"], 24)
            else:
                self.assertEqual(result["scout_calls"], 48)

    def test_validation(self):
        for budget in (0, 49, 128.0, True):
            with self.assertRaises(ValueError):
                run_scout("adaptive", abs, (-1, 1), budget)
        with self.assertRaises(ValueError):
            run_scout("other", abs, (-1, 1), 256)
        with self.assertRaises(ValueError):
            run_scout("coverage", lambda x: math.inf, (0, 2), 256)
