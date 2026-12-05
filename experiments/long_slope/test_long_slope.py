import math
import unittest
from dataclasses import replace
from functools import partial
from experiments import affine_finish, inner_band
from experiments.long_slope import design, fine, geometry, lock, run
from experiments.short_flank.geometry import Profile
from experiments.three_valleys.prepare import PARAM, unpack_block
from experiments.three_valleys.replay import recorded


class SignedGeometryTests(unittest.TestCase):
    def test_outward_sign_on_both_spatial_sides(self):
        points={-3.:1.,-2.:1.,-1.:.25,0.:0.,1.:.5,2.:1.,3.:1.25}
        p=Profile(3,0,8.,4.,.125,0.,())
        self.assertEqual(geometry.observed(points,.25,p),(.125,2.,1.,3.,1.25))
        reflected={-x:y for x,y in points.items()}
        self.assertEqual(geometry.observed(reflected,-.25,p),(.125,-2.,1.,-3.,1.25))
        self.assertEqual(geometry.observed(reflected,.25,replace(p,long_side=1))[0],.125)
        self.assertLess(geometry.observed(points|{3.:.875},.25,p)[0],0.)
        self.assertIsNone(geometry.observed(points,.25,replace(p,status=4)))

    def test_micro_window_boundaries_and_original_cap(self):
        lock.verify()
        rule=lock.RULES["fine"];lo,hi=fine.edge(rule.low),fine.edge(rule.high)
        self.assertFalse(rule.accepts(lo))
        self.assertTrue(rule.accepts(math.nextafter(lo,math.inf)))
        self.assertTrue(rule.accepts(hi))
        self.assertFalse(rule.accepts(math.nextafter(hi,math.inf)))
        self.assertFalse(rule.accepts(-hi))
        self.assertTrue(rule.accepts(lo,expanded=True))
        self.assertFalse(lock.RULES["cap"].accepts(lo))
        self.assertFalse(lock.RULES["window"].accepts(None))


class PublicTests(unittest.TestCase):
    def test_development_fixtures_use_the_predicted_paid_endpoint(self):
        # First development-A example for the fine linear gain, broad ripple gain and a nearby unsafe quadratic.
        fixtures=(
            (0,"93af6e35c8ab1540000000000000f0bf7135e202597407c089e036b3be59eb3fda3dacf40acfc83f84e8b3ba0dfc1740dc54334bc4a4fe3f000000000000000000000000000000000000000000000000000000000000f03f0000000000000000000000000000f03f",True,False),
            (4,"9b9fa199918f2640000000000000f0bfbc90db59c4e121c01a80c737439bf33f9734c307f5e0cf3fd0cdd8c902881b40715b451ca3a40440000000000000000000000000000000000000000000000000000000000000f03f0000000000000000000000000000f03f",False,True),
            (2,"4e2e01fea6ae1540000000000000f03f806b3e14fcb51dc06750abf02d33ea3f5ec942172959c93fa38ea3d4e5731340e65744bd95d60240000000000000000000000000000000000000000000000000000000000000f03f0000000000000000000000000000f03f",False,False))
        for cell,packed,fine_vote,coarse_vote in fixtures:
            block=unpack_block(PARAM.unpack(bytes.fromhex(packed)),"familiar")
            family,width,budget=design.CELLS[cell]
            objective,bounds,_,_=design.objective(block,family,width)
            _,parent=recorded(partial(inner_band.run,"exterior_window"),objective,bounds,budget)
            _,v=recorded(affine_finish.run_locked,objective,bounds,budget)
            self.assertEqual(parent[:-16],v[:-16]);self.assertNotEqual(parent[-16:],v[-16:])
            for mode,vote in (("cap",False),("all",True),("window",coarse_vote),("fine",fine_vote)):
                with self.subTest(family=family,mode=mode):
                    state,raw=recorded(partial(run,mode),objective,bounds,budget)
                    self.assertEqual(raw,v if vote else parent)
                    self.assertEqual(state["decision"]["final_offer"]["slope_added_v"],vote)

    def test_other_budgets_and_flat_objective(self):
        for k,fn in ((255,lambda x:abs(x-.25)),(512,lambda x:(x-.25)**2),(256,lambda x:1.)):
            _,base=recorded(partial(inner_band.run,"exterior_window"),fn,(-16.,16.),k)
            for mode in ("window","fine"):
                state,raw=recorded(partial(run,mode),fn,(-16.,16.),k)
                self.assertEqual(raw,base)
                self.assertFalse(state["decision"]["final_offer"]["slope_added_v"])
