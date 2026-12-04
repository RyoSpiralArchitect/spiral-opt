import hashlib
import unittest

from experiments import budget_three_valleys as routed, flank_height, three_valleys
from experiments.affine_finish.solver import PAIR, canonical
from experiments.refinement_sweep.cases import make_blocks
from experiments.three_valleys.design import make_case


class BudgetRoute(unittest.TestCase):
    def test_only_512_selects_the_three_valley_trajectory(self):
        f, bounds, _, _ = make_case(make_blocks("confirm")[0], "ripple_decoy", .06)
        for budget in (256, 511, 512, 513):
            with self.subTest(budget=budget):
                height = flank_height.run_locked(f, bounds, budget, capture=True)
                three = three_valleys.run_locked(f, bounds, budget, capture=True)
                self.assertNotEqual(height["decision"]["picked"], three["decision"]["picked"])
                selected = three if budget == 512 else height
                paid = []
                def observe(x):
                    y = f(x)
                    paid.append((x,y))
                    return y
                result = routed.run_locked(observe,bounds,budget,capture=True)
                self.assertEqual((len(paid),result["physical"],result["logical"],result["cache_hits"]),
                                 (budget,budget,budget,0))
                self.assertEqual(paid,selected["observations"])
                self.assertEqual(result["observations"],paid)
                self.assertEqual(result["decision"]["selected_policy"],selected["decision"]["policy"])
                self.assertEqual(result["decision"]["selected_decision_sha256"],selected["decision_sha256"])
                self.assertEqual(result["selected_trace_sha256"],selected["trace_sha256"])
                self.assertEqual(result["evaluations_sha256"],hashlib.sha256(b"".join(PAIR.pack(*p) for p in paid)).hexdigest())
                self.assertEqual(result["decision_sha256"],hashlib.sha256(routed.DECISION_TAG+canonical(result["decision"])).hexdigest())
                self.assertEqual(result["trace_sha256"],routed.run_locked(f,bounds,budget)["trace_sha256"])

    def test_tied_objective_still_binds_selected_policy(self):
        for n, child in ((256,flank_height),(512,three_valleys)):
            with self.subTest(n=n):
                f = lambda x: 1.
                result = routed.run_locked(f,(-1.,1.),n)
                selected = child.run_locked(f,(-1.,1.),n)
                self.assertIsNone(result["decision"]["valley"])
                self.assertEqual(result["evaluations_sha256"],selected["evaluations_sha256"])
                self.assertNotEqual(result["trace_sha256"],selected["trace_sha256"])
                self.assertNotIn("observations",result)
