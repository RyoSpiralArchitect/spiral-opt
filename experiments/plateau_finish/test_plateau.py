import math
from itertools import islice
import unittest
from experiments import affine_finish,bilateral_finish,plateau_finish
from experiments.bilateral_finish import design as previous
from experiments.plateau_finish import design,geometry,lock
from experiments.three_valleys.prepare import unpack_block
from experiments.three_valleys.replay import recorded


class PlateauGeometryTests(unittest.TestCase):
    def test_run_in_clipped_linear_well(self):
        xs=(-16.,-12.,-2.5,-.5,0.,.75,2.5,12.,16.)
        points={x:min(1.,abs(x-.25)-1.) for x in xs}
        f=geometry.features(points,.25)
        self.assertTrue(geometry.accepts(lock.RULE,f))
        for row in (f[0],f[3]):
            self.assertEqual(row[5],0.)
            self.assertAlmostEqual(row[11],4.75)
        reflected={8.-4*x:3.+2*y for x,y in points.items()}
        self.assertEqual(geometry.features(reflected,7.),f)

    def test_missing_or_tilted_exterior(self):
        xs=(-16.,-12.,-2.5,-.5,0.,.75,2.5,12.,16.)
        pts={x:min(1.,abs(x-.25)-1.) for x in xs}
        pts[12.]=.99
        self.assertFalse(geometry.accepts(lock.RULE,geometry.features(pts,.25)))
        self.assertFalse(geometry.accepts(lock.RULE,geometry.features({x:y for x,y in pts.items() if x<12.},.25)))
        self.assertFalse(geometry.accepts(lock.RULE,geometry.features(dict.fromkeys(xs,1.),.25)))

    def test_inclusive_extent_and_bilateral_support(self):
        f=[[-1.]*geometry.FIELDS for _ in range(6)]
        for j in (0,3):
            f[j][0]=1.;f[j][5]=0.;f[j][11]=4.
        self.assertTrue(geometry.accepts(lock.RULE,f))
        f[3][11]=math.nextafter(4.,0.)
        self.assertFalse(geometry.accepts(lock.RULE,f))
        f[3][11]=4.;f[0][5]=math.nextafter(0.,1.)
        self.assertFalse(geometry.accepts(lock.RULE,f))
        self.assertEqual(len({r.id for r in geometry.rules()}),40320)
        lock.verify()


class PlateauTrajectoryTests(unittest.TestCase):
    def test_paid_historical_paths(self):
        wanted={2365:(True,False),3596:(False,False),8324:(False,True)}
        seed=previous.PANELS["confirm-a"][1]
        for idx,row in enumerate(islice(design.parameters(seed),8325)):
            if idx not in wanted: continue
            with self.subTest(idx=idx):
                block=unpack_block(row,"familiar")
                obj,bounds,*_=design.objective(block,"linear_well",.015)
                b,br=recorded(bilateral_finish.run_locked,obj,bounds,256)
                v,vr=recorded(affine_finish.run_locked,obj,bounds,256)
                s,raw=recorded(plateau_finish.run_locked,obj,bounds,256)
                e=s["decision"]["final_offer"]
                self.assertTrue(e["veto_requested"])
                self.assertEqual((e["bilateral_protected"],e["plateau_protected"]),wanted[idx])
                self.assertEqual(raw[:-16],br[:-16])
                self.assertEqual(raw,vr if wanted[idx][1] else br)
                self.assertEqual(v["fun"]+1.,0.)
                self.assertEqual(s["fun"]+1.<=.001,any(wanted[idx]))
                self.assertEqual(e["plateau_features"] is None,wanted[idx][0])
                self.assertEqual(plateau_finish.run_locked(obj,bounds,256)["trace_sha256"],s["trace_sha256"])

    def test_other_budgets_and_flat_case(self):
        for budget,fn in ((512,lambda x:abs(x-.25)),(255,lambda x:(x-.25)**2),(256,lambda x:1.)):
            r=plateau_finish.run_locked(fn,(-16.,16.),budget)
            old=bilateral_finish.run_locked(fn,(-16.,16.),budget)
            self.assertEqual(old["evaluations_sha256"],r["evaluations_sha256"])
            self.assertFalse(r["decision"]["final_offer"]["plateau_protected"])
