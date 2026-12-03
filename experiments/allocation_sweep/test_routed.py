"""One paid uniform scout, bitwise identity with either routed continuation."""
import hashlib
import json
import math
import struct
import unittest

from spiral_refine_schedule import run_schedule
from . import relief, routed


class RoutedFour(unittest.TestCase):
    def test_both_branches_and_uncapped_plateau_count(self):
        bounds, budget = (-12.0,12.0), 73  # Unit-spaced grid of 25 samples.
        for centers in ((-9,0,8),(-9,-3,2,9),(-10,-5,-1,4,9)):
            with self.subTest(centers=centers):
                expected = routed.LEGACY if len(centers) >= 4 else routed.RELIEF
                def objective(x):
                    return min((x-c)**2 for c in centers)
                def recorder(buffer):
                    def evaluate(x):
                        y = objective(x)
                        buffer.append(struct.pack(">dd",x,y))
                        return y
                    return evaluate
                direct, charged = [], []
                if expected == routed.LEGACY:
                    source = run_schedule(expected,recorder(direct),bounds,budget)
                else:
                    source = relief.run_rule(expected,recorder(direct),bounds,budget)
                r = routed.run_router(recorder(charged),bounds,budget,capture=True)
                self.assertEqual(r["branch"],expected)
                self.assertEqual(r["basin_count"],len(centers))
                self.assertEqual(direct,charged)
                self.assertEqual(r["evaluations_sha256"],hashlib.sha256(b"".join(direct)).hexdigest())
                self.assertEqual(r["physical"],len(charged))
                self.assertEqual(r["logical"],r["physical"])
                self.assertEqual(r["prefix_replay_reads"],25)
                self.assertEqual(r["audit_replay_reads"],len(direct) if expected == routed.LEGACY else 0)
                for k in ("x","fun","physical","scout_best","parabolic_calls","anchor_calls"):
                    self.assertEqual(source[k],r[k])
                self.assertEqual(r["explore_calls"]+r["polish_calls"],len(direct)-25)
                captured = json.loads(json.dumps(r.pop("trace")))
                self.assertEqual(r["trace_sha256"],routed.trace_digest(bounds,budget,captured))
                self.assertEqual(r,routed.run_router(objective,bounds,budget))
                captured["basin_count"] += 1
                with self.assertRaises(ValueError):
                    routed.trace_digest(bounds,budget,captured)

    def test_constant_ties_narrow_domain_and_validation(self):
        constant = routed.run_router(lambda _: 1.0, (-4,4), 128)
        self.assertEqual((constant["branch"],constant["basin_count"],constant["x"]),(routed.RELIEF,1,-4.0))
        self.assertEqual(constant["physical"],128)
        tiny = routed.run_router(float,(1.0,math.nextafter(1.0,math.inf)),96)
        self.assertEqual(tiny["prefix_replay_reads"],48)
        self.assertEqual(tiny["physical"],48)
        for b,cap in [((0,1),49),((0,math.inf),100),((2,1),100)]:
            with self.assertRaises(ValueError):
                routed.run_router(abs,b,cap)
