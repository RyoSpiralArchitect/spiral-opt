import hashlib
from itertools import islice
import math
import unittest
from experiments import affine_finish, bilateral_finish, veto_finish
from experiments.bilateral_finish import design, geometry, lock
from experiments.three_valleys.prepare import unpack_block
from experiments.three_valleys.replay import PAIR, recorded
from experiments.veto_finish.design import SHAPES


class BilateralGeometryTests(unittest.TestCase):
    def test_straight_v_and_affine_changes(self):
        points={float(x):abs(x-.25) for x in range(-4,5)}
        flanks=geometry.evidence(points,.25)
        self.assertEqual(flanks[3],(1.,1.))
        self.assertEqual(flanks[0],(.5,1.))
        self.assertTrue(geometry.retains(lock.RULE,flanks))
        for transformed,v in (({4*x+8:2*y+4 for x,y in points.items()},9.),
                              ({-x:y for x,y in points.items()},-.25)):
            self.assertEqual(geometry.evidence(transformed,v),flanks)

    def test_external_rises_and_missing_segments(self):
        points={float(x):abs(x-.25) for x in range(-4,5)}
        points[2.]=points[1.]-.125
        values=geometry.evidence(points,.25)
        self.assertEqual(values[3],(0.,1.))
        self.assertFalse(geometry.retains(lock.RULE,values))
        short={float(x):abs(x-.25) for x in range(-1,4)}
        self.assertEqual(geometry.evidence(short,.25)[3][1],0.)
        self.assertFalse(geometry.retains(lock.RULE,geometry.evidence(short,.25)))

    def test_frozen_inclusive_cutoffs_and_control(self):
        def accepts(a,b):
            flanks=[(0.,0.)]*len(geometry.SPECS)
            flanks[3]=(a,b)
            return geometry.retains(lock.RULE,flanks)
        lock.verify()
        a,b=lock.RULE.a,lock.RULE.b
        self.assertTrue(accepts(a,b))
        self.assertTrue(accepts(b,a))
        self.assertFalse(accepts(math.nextafter(a,0.),1.))
        self.assertFalse(accepts(1.,0.))
        self.assertFalse(accepts(.99,math.nextafter(b,0.)))
        self.assertFalse(geometry.retains(None,()))
        self.assertEqual(len({r.id for r in geometry.rules()}),13420)


class BilateralTrajectoryTests(unittest.TestCase):
    def test_historical_recovered_and_unrecovered_linear_cases(self):
        stream=design.parameters(SHAPES["shape-a"][1])
        rows=list(islice(stream,165))
        for index,saved in ((50,True),(164,False)):
            with self.subTest(index=index):
                block=unpack_block(rows[index],"familiar")
                objective,bounds,_,_=design.objective(block,"linear_well",.015)
                j,jraw=recorded(veto_finish.run_locked,objective,bounds,256)
                v,vraw=recorded(affine_finish.run_locked,objective,bounds,256)
                r,raw=recorded(bilateral_finish.run_locked,objective,bounds,256)
                self.assertTrue(j["decision"]["final_offer"]["veto"])
                self.assertEqual(vraw[:-16],jraw[:-16])
                self.assertNotEqual(vraw[-16:],jraw[-16:])
                self.assertEqual(r["decision"]["final_offer"]["retain_v"],saved)
                self.assertEqual(raw,vraw if saved else jraw)
                self.assertLessEqual(v["fun"]+1.,.001)
                self.assertGreater(j["fun"]+1.,.001)
                self.assertEqual(hashlib.sha256(raw[:-16]).hexdigest(),r["decision"]["prefix_sha256"])
                self.assertEqual(bilateral_finish.run_locked(objective,bounds,256)["trace_sha256"],r["trace_sha256"])
                points=dict(PAIR.iter_unpack(raw[:-16]))
                self.assertEqual(geometry.evidence(points,PAIR.unpack(vraw[-16:])[0]),
                                 r["decision"]["final_offer"]["bilateral_features"])

    def test_other_budgets_and_flat_prefix(self):
        for k,fn in ((512,lambda x:abs(x-.375)),(255,lambda x:(x-.125)**2),(256,lambda x:1.)):
            with self.subTest(k=k):
                r=bilateral_finish.run_locked(fn,(-16.,16.),k)
                self.assertEqual(r["evaluations_sha256"],veto_finish.run_locked(fn,(-16.,16.),k)["evaluations_sha256"])
                self.assertIsNone(r["decision"]["final_offer"]["bilateral_features"])
                self.assertFalse(r["decision"]["final_offer"]["retain_v"])
