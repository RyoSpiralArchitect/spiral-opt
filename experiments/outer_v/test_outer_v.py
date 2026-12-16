"""Historical examples only. All indices refer to the offset study's first main panel."""
from hashlib import sha256
import json
import math
import unittest

from experiments.affine_finish.solver import canonical, PAIR
from experiments.offset_v.test_offset_v import GAIN, OFFSET, IMPROVED, objective
from experiments.outer_v import RESULTS, design, features, minimize, parent, run

# Center 122478 and 9666651. The second outer slope is very small but nonzero.
FLAT = (30, (-13.118627337248988, 1., 9.064427897949171, 1.2354107561684742,
             .1499121695381841, 4.823629328125682))
ALMOST = (30, (5.427438295442014, 1., -8.01417621106351, .8593149650896014,
               .1537917435049935, 5.848479650711163))
# Center 140386 and 402991. Both change steeper side and lose a strict hit if redirected.
BOWL = (20, (-2.0889985599822407, 1., 5.0263461605503625, .8607517134554795,
             .24744706091572374, 4.047177059917643))
RIPPLE = (10, (11.229309471231513, -1., -2.4864024837279906, 1.2531468505139434,
               .23641931823919587, 4.093548914036405))
# Center 6718191. Exact flatness permits a worse answer without crossing a threshold.
WORSE = (8, (-13.204895304661312, -1., 9.616741953077327, 1.0850227937381929,
             .18982595618015896, 7.863249638280378))


class OuterTests(unittest.TestCase):
    def solve(self,case,key):
        fn,phase,depth = objective(case)
        calls = []
        def callback(x):
            self.assertLess(len(calls),256)
            y = fn(x)
            calls.append((x,y))
            return y
        result = run(key,callback,(-16,16),phase=phase,capture=True)
        baseline = parent.run(2007,fn,(-16,16),phase=phase,capture=True)["observations"]
        d = result["decision"]
        self.assertEqual(len(calls),256)
        self.assertEqual(result["observations"],calls)
        self.assertEqual((result["logical"],result["physical"]),(256,256))
        self.assertEqual(calls[:255],baseline[:255])
        self.assertEqual(d["planned"],baseline[-1][0])
        self.assertEqual(d["changed"],calls[-1]!=baseline[-1])
        self.assertEqual(result["fun"],min(y for _,y in calls))
        ev = sha256(b"".join(PAIR.pack(*p) for p in calls)).digest()
        dec = sha256(canonical(d)).digest()
        self.assertEqual(result["trace_sha256"],sha256(b"spiral-opt/outer-v/run/v1\0"+ev+dec).hexdigest())
        return result,result["fun"]+depth

    def test_two_prior_slopes_from_the_paid_prefix(self):
        for case in (FLAT,ALMOST):
            old,a = self.solve(case,"parent")
            new,b = self.solve(case,"selected")
            f = new["decision"]["features"]
            self.assertTrue(new["decision"]["changed"])
            self.assertEqual(f["turn"],"flip")
            self.assertGreater(a,.01)
            self.assertLessEqual(b,.001)
            self.assertGreater(b,1e-8)
            self.assertEqual(new,self.solve(case,2)[0])
            first = dict(old["observations"][:254])
            xs = sorted(first)
            j = xs.index(min(xs,key=first.get))
            def slope(i):
                return (first[xs[i]]-first[xs[j]])/abs(xs[i]-xs[j])
            self.assertEqual((slope(j-1),slope(j+1)),(f["pre_left"],f["pre_right"]))
            self.assertEqual(max(f["pre_left"],f["pre_right"]),80.)
            self.assertLess(max(f["left"],f["right"]),80.)
            self.assertLessEqual(f["scaled"],2**-46)
            self.assertEqual(f["cap"]==0,case==FLAT)
            self.assertEqual(self.solve(case,"geometry")[0]["decision"]["changed"],case==FLAT)

    def test_flip_alone_loses_existing_successes(self):
        for case in (BOWL,RIPPLE):
            new,a = self.solve(case,"selected")
            flip,b = self.solve(case,"flip")
            self.assertEqual(new["decision"]["features"]["turn"],"flip")
            self.assertFalse(new["decision"]["changed"])
            self.assertTrue(flip["decision"]["changed"])
            self.assertLessEqual(a,.001)
            self.assertGreater(b,.001)

    def test_flat_comparison_can_worsen_the_objective_without_losing_a_hit(self):
        _,a = self.solve(WORSE,2)
        _,b = self.solve(WORSE,8821)
        self.assertGreater(a,.01)
        self.assertGreater(b,a)

    def test_preserve_parent_solutions_even_when_open(self):
        for case in (GAIN,OFFSET,IMPROVED):
            result,_ = self.solve(case,"open")
            self.assertFalse(result["decision"]["changed"])
            self.assertIsNone(result["decision"]["features"])

    def test_defensive_receipts_and_public_entry(self):
        first = self.solve(FLAT,2)[0]
        prior = first["trace_sha256"]
        first["decision"]["levels"]["scaled"].clear()
        first["decision"]["policy"]["prior"] = ("raw",1.)
        self.assertEqual(prior,self.solve(FLAT,2)[0]["trace_sha256"])
        fn,phase,_ = objective(FLAT)
        picked = json.loads((RESULTS/"adoption.json").read_text())["rule"]
        self.assertEqual(minimize(fn,(-16,16),phase=phase),run(picked,fn,(-16,16),phase=phase))

    def test_no_terminal_outcome_in_the_decision(self):
        result,_ = self.solve(FLAT,2)
        final = result["observations"][-1][0]
        fn,phase,_ = objective(FLAT)
        other = run(2,lambda x: 100. if x==final else fn(x),(-16,16),phase=phase)
        self.assertEqual(other["decision_sha256"],result["decision_sha256"])
        self.assertNotEqual(other["evaluations_sha256"],result["evaluations_sha256"])
        paid = result["observations"][:255]
        obs = result["decision"]["offset"]
        for invalid in (paid[:-1],paid+[paid[0]],paid[:-1]+[paid[0]]):
            self.assertIsNone(features(invalid,(-16.,16.),obs))
        self.assertIsNone(features(paid,(-16.,16.),None))

    def test_inclusive_cuts_ties_and_missing_evidence(self):
        self.assertEqual(len(design.RULES),30871)
        f = dict(turn="tie",asymmetry=0.,cap=0.,scaled=2**-46)
        self.assertTrue(design.accept(2,f))
        self.assertFalse(design.accept(2,f|dict(scaled=math.nextafter(2**-46,math.inf))))
        self.assertTrue(design.accept(8821,f))
        self.assertFalse(design.accept(8821,f|dict(cap=math.ulp(0.))))
        for i in (10291,20581):
            self.assertFalse(design.accept(i,f))
        for i in (1,2,8821):
            self.assertFalse(design.accept(i,None))
        for invalid in (-1,30871,"unregistered",True):
            with self.assertRaises(ValueError):
                run(invalid,lambda x:0.,(-1,1))
        with self.assertRaises(ValueError):
            run(2,lambda x:0.,(-1,1),budget=255)
        with self.assertRaises(ValueError):
            run(2,lambda x:math.nan,(-1,1))
