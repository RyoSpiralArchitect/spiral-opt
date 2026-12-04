import unittest

from experiments import flank_height, three_valleys as gate
from experiments.refinement_sweep.cases import make_blocks
from experiments.three_valleys.design import make_case


class ThreeValleys(unittest.TestCase):
    def test_excursion_and_separation_use_the_full_sorted_prefix(self):
        values = {0.:16., 1.:0., 2.:16., 3.:16., 4.:16., 5.:15., 6.:16.,
                  7.:15., 8.:16., 9.:15., 10.:16., 12.:16.}
        count = lambda points: gate.count_valleys(points,(0.,12.),61)
        self.assertEqual(count(dict(reversed(list(values.items())))),3)
        lower_rise = dict(values)
        lower_rise[9.] = 15.001
        self.assertEqual(count(lower_rise),2)
        self.assertEqual(count({x:1. for x in values}),0)
        # The trough at 7 is a full excursion but is only two grid spacings after 5.
        self.assertEqual(count({x:y for x,y in values.items() if x not in (9.,10.)}),2)

    def test_callback_and_hash_at_a_real_switch(self):
        changed = False
        for block in make_blocks("confirm")[:16]:
            f, bounds, _, _ = make_case(block,"ripple_decoy",.06)
            def run(engine):
                paid=[]
                def pay(x):
                    paid.append((x,f(x)))
                    return paid[-1][1]
                out=engine.run_locked(pay,bounds,256,capture=True)
                self.assertEqual(len(paid),len(set(x for x,_ in paid)))
                self.assertEqual((len(paid),out["logical"],out["physical"],out["cache_hits"]),(256,256,256,0))
                self.assertEqual(paid,out["observations"])
                digest=gate.height.finish.sha(b"".join(gate.height.finish.PAIR.pack(*t) for t in paid))
                self.assertEqual(digest,out["evaluations_sha256"])
                return out
            current=run(flank_height)
            new=run(gate)
            self.assertEqual(current["observations"][:-1],new["observations"][:-1])
            if current["decision"]["picked"]!=new["decision"]["picked"]:
                self.assertGreaterEqual(new["decision"]["valley"]["valleys"],3)
                self.assertEqual(current["decision"]["picked"],current["decision"]["native"])
                self.assertEqual(new["decision"]["picked"],new["decision"]["valley"]["symmetric"])
                self.assertEqual(run(gate)["trace_sha256"],new["trace_sha256"])
                changed=True
                break
        self.assertTrue(changed)

    def test_smooth_known_minimum_and_separator(self):
        for b in make_blocks("confirm")[:8]:
            for width in (.015,.06):
                f,bounds,minimum,scale=make_case(b,"smooth_three",width)
                self.assertEqual((f(b["center"]),minimum,scale),(-1.,-1.,1.))
                self.assertAlmostEqual(f(b["decoy_center"]),-.35)
                self.assertAlmostEqual(f(0.),.2)
                self.assertEqual(f(bounds[0]),1.)
                self.assertGreater(f(b["center"]+width/10),minimum)
                self.assertGreater(f(b["center"]-width/10),minimum)
