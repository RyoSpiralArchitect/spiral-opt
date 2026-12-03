"""Check paid-only routing, independent fixed-arm equivalence and feature arithmetic."""
import hashlib
import json
import math
import struct
import unittest
from unittest.mock import patch

from experiments.gate_sweep import solver
from experiments.terminal_sweep import solver as fixed


def paid_bytes(history):
    return b"".join(struct.pack(">dd",x,y) for x,y in history)


class GateTests(unittest.TestCase):
    def test_both_routes_equal_frozen_arm_with_one_payment_per_probe(self):
        budget = 128
        bounds = (-1, 1)
        f = lambda x: (x-0.15)**2 + 0.2*math.sin(4.1*x)
        for cutoff in (2,4):
            paid = []
            snapshots = []
            def objective(x):
                y = f(x)
                paid.append((x,y))
                return y
            def choose(rule,observed):
                self.assertEqual(paid_bytes(paid),paid_bytes(expected_prefix))
                self.assertEqual(observed,solver.features(paid,bounds))
                snapshots.append(len(paid))
                return cutoff
            ref = fixed.run_rule(f"t{cutoff}-vertex",f,bounds,budget,capture=True)
            events = ref["trace"]
            expected_prefix = [e[-2:] for e in events[:-4]]
            rule = next(iter(solver.RULES))
            with patch.object(solver,"choose_cutoff",choose):
                out = solver.run_rule(rule,objective,bounds,budget,capture=True)
            self.assertEqual(snapshots,[budget-4])
            self.assertEqual(len(paid),out["physical"])
            self.assertEqual(paid_bytes(paid),paid_bytes([e[-2:] for e in events]))
            for key in ref.keys()-{"trace_sha256"}:
                self.assertEqual(out[key],ref[key])
            self.assertEqual(out["branch_trace_sha256"],ref["trace_sha256"])
            self.assertEqual(out["gate_prefix_sha256"],hashlib.sha256(paid_bytes(expected_prefix)).hexdigest())
            self.assertEqual(out["replayed_prefix_calls"],budget-4 if cutoff==4 else 0)
            self.assertEqual(out["chosen_cutoff"],cutoff)
            h = solver.decision_digest(rule,out["gate_prefix_sha256"],out["features"],cutoff)
            self.assertEqual(h,out["decision_sha256"])
            self.assertEqual(out["trace_sha256"],solver.trace_digest(h,ref["trace_sha256"]))

    def test_every_rule_routes_from_same_observations(self):
        bounds,budget=(-2,2),89
        f=lambda x: min(abs(x-.37)*19,1+.15*math.sin(4*x))
        controls={k:fixed.run_rule(f"t{k}-vertex",f,bounds,budget,True) for k in (2,4)}
        histories=[[e[-2:] for e in controls[k]["trace"][:-4]] for k in (2,4)]
        self.assertEqual(histories[0],histories[1])
        fs=solver.features(histories[0],bounds)
        self.assertEqual(tuple(fs),solver.FEATURE_NAMES)
        for rule in solver.RULES:
            with self.subTest(rule=rule):
                k=solver.choose_cutoff(rule,fs)
                run=solver.run_rule(rule,f,bounds,budget)
                self.assertEqual(run["chosen_cutoff"],k)
                for key in ("physical","x","fun","evaluations_sha256","prefix_sha256","terminal_polish_calls"):
                    self.assertEqual(run[key],controls[k][key])
                self.assertEqual(run["branch_trace_sha256"],controls[k]["trace_sha256"])
                self.assertEqual(solver.features(histories[0],bounds),
                                 json.loads(json.dumps(run["features"],allow_nan=False)))

    def test_features_use_incumbent_and_scale_observed_values(self):
        # Six scout calls plus 44 later probes; the final incumbent arrived
        # between four and twelve calls ago. The last four values alone rise.
        xs = list(range(50))
        ys = [20.0]*50
        ys[7],ys[32],ys[40],ys[47] = 10.0,8.0,4.0,15.0
        prefix = list(zip(xs,ys))
        fs = solver.features(prefix,(0,49))
        self.assertEqual(fs["gain4"],0.0)
        self.assertEqual(fs["gain12"],0.25)
        self.assertEqual(fs["gain24"],0.375)
        self.assertEqual(fs["shoulder"],1.0)
        self.assertEqual(fs["balance"],1.0)
        self.assertEqual(fs["median_depth"],1.0)
        self.assertEqual(fs["isolation"],0.375)
        self.assertEqual(fs["outer"],1.0)
        self.assertAlmostEqual(fs["resolution"],5/49)
        transformed = [(3*x+5,4*y-7) for x,y in prefix]
        tx = solver.features(transformed,(5,152))
        for key in fs:
            self.assertAlmostEqual(fs[key],tx[key],places=14)
        extremes = solver.features([(i,1.7e308 if i != 15 else -1.7e308) for i in xs],(0,49))
        self.assertTrue(all(math.isfinite(v) for v in extremes.values()))
        self.assertEqual(extremes["shoulder"],1.0)

    def test_flat_prefix_unreachable_gate_and_invalid_inputs(self):
        rule = next(iter(solver.RULES))
        run = solver.run_rule(rule,lambda x: 2.0,(0,1),256)
        self.assertEqual(run["chosen_cutoff"],2)
        self.assertFalse(any(run["features"].values()))
        # The frozen scout can repeat coordinates on an almost empty float
        # interval, then exit before it reaches the decision point.
        run = solver.run_rule(rule,lambda x: 2.0,(1,math.nextafter(1,2)),128)
        self.assertEqual(run["chosen_cutoff"],0)
        self.assertIsNone(run["features"])
        self.assertEqual(run["evaluations_sha256"],run["gate_prefix_sha256"])
        with self.assertRaises(ValueError):
            solver.run_rule("no-such-gate",lambda x: 1,(0,1),128)
        with self.assertRaises(ValueError):
            solver.run_rule(rule,lambda x: math.nan,(0,1),128)
