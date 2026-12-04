from dataclasses import replace
from itertools import islice
import math
import unittest
from experiments import affine_finish,plateau_finish,short_flank
from experiments.plateau_finish import design as prior
from experiments.short_flank import design,geometry as g,lock
from experiments.three_valleys.prepare import PARAM,unpack_block
from experiments.three_valleys.replay import recorded


class ShortFlankGeometryTests(unittest.TestCase):
    def test_only_short_side_extends(self):
        xs=(-14.,-3.,-.5,0.,.75,2.5,4.5,24.5)
        points={x:min(1.,abs(x-.25)-1.) for x in xs}
        def evidence(pts,v):
            return g.profile(pts,v,plateau_finish.geometry.features(pts,v))
        p=evidence(points,.25)
        self.assertEqual((p.status,p.long_side),(4,1))
        self.assertAlmostEqual(p.long_span,5.5);self.assertAlmostEqual(p.short_span,1.)
        self.assertAlmostEqual(p.runs[1][0],11.)
        self.assertEqual(g.decision(lock.RULE,p),2)
        changed=dict(points);changed[24.5]=.9
        self.assertEqual(g.decision(lock.RULE,evidence(changed,.25)),0)
        reflected={8.-4*x:3.+2*y for x,y in points.items()}
        self.assertEqual(evidence(reflected,7.),p)
        self.assertEqual(g.decision(lock.RULE,evidence({x:y for x,y in points.items() if x<24.5},.25)),0)

    def test_fixed_anchor_and_equal_extents(self):
        xs=(-12.5,-2.5,-.5,0.,.5,2.5,12.5)
        pts={x:min(1.,abs(x-.25)-1.) for x in xs}
        old=plateau_finish.geometry.features(pts,.25)
        self.assertEqual(g.profile(pts,.25,old).status,1)
        pts[14.]=pts.pop(12.5)-.125
        self.assertEqual(g.profile(pts,.25,plateau_finish.geometry.features(pts,.25)).status,3)

    def test_reach_cutoff_and_stopping_depth(self):
        rows=[(1.,0.,0.,0.),(10.,0.,0.,0.),(11.,.1,.1,.1)]+[g.MISSING]*21
        p=g.Profile(4,0,5.,1.,0.,0.,tuple(rows))
        self.assertEqual(g.decision(lock.RULE,p),2)
        self.assertEqual(g.decision(replace(lock.RULE,depth=3),p),0)
        self.assertEqual(g.decision(replace(lock.RULE,depth=3,mode="up-to"),p),2)
        self.assertEqual(g.decision(replace(lock.RULE,units="long",reach=2.),p),2)
        self.assertEqual(g.decision(lock.RULE,replace(p,short_span=10.)),0)
        rows[1]=(math.nextafter(10.,0.),0.,0.,0.)
        self.assertEqual(g.decision(lock.RULE,replace(p,runs=tuple(rows))),0)
        self.assertEqual(len({r.id for r in g.rules()}),46080)
        lock.verify()


class ShortFlankTrajectoryTests(unittest.TestCase):
    def test_prior_linear_success_and_residual(self):
        wanted={324:(False,False),3105:(True,True)}
        for idx,row in enumerate(islice(design.parameters(prior.PANELS["confirm-a"][1]),3106)):
            if idx not in wanted:continue
            with self.subTest(idx=idx):
                obj,bounds,*_=design.objective(unpack_block(row,"familiar"),"linear_well",.015)
                old,base=recorded(plateau_finish.run_locked,obj,bounds,256)
                r,raw=recorded(short_flank.run_locked,obj,bounds,256);e=r["decision"]["final_offer"]
                self.assertEqual(raw,base)
                self.assertEqual((e["plateau_protected"],r["fun"]+1.<=.001),wanted[idx])
                self.assertEqual(e["short_flank_depth"],0)
                self.assertEqual(e["short_flank_profile"] is None,e["plateau_protected"])
                self.assertEqual(r["decision"]["prefix_sha256"],old["decision"]["prefix_sha256"])

    def test_stage_preserving_public_ripple_gain(self):
        # Prior confirm-a, center 3,039,841; independently regenerated from its published parameter record.
        packed=bytes.fromhex("e2b0d1f3384c2ac0000000000000f0bff869504dfc89184022255aad3425f63f3a07a5518e1bca3f2260b19ba48a1d40"
                             "c550739e0e45fd3f000000000000000000000000000000000000000000000000000000000000f03f"
                             "0000000000000000000000000000f03f")
        obj,bounds,*_=design.objective(unpack_block(PARAM.unpack(packed),"familiar"),"ripple_decoy",.015)
        old,pr=recorded(plateau_finish.run_locked,obj,bounds,256)
        val,vr=recorded(affine_finish.run_locked,obj,bounds,256)
        r,raw=recorded(short_flank.run_locked,obj,bounds,256);e=r["decision"]["final_offer"]
        self.assertEqual(pr[:-16],raw[:-16]);self.assertNotEqual(pr[-16:],raw[-16:]);self.assertEqual(raw,vr)
        self.assertEqual(e["short_flank_depth"],2);self.assertFalse(e["plateau_protected"])
        self.assertLessEqual(r["fun"]+1.,.001);self.assertGreater(old["fun"]+1.,.001)
        self.assertEqual(r["trace_sha256"],short_flank.run_locked(obj,bounds,256)["trace_sha256"])

    def test_other_budgets_and_flat_function(self):
        for budget,fn in ((255,lambda x:abs(x-.25)),(512,lambda x:(x-.25)**2),(256,lambda x:1.)):
            r=short_flank.run_locked(fn,(-16.,16.),budget)
            self.assertEqual(r["evaluations_sha256"],plateau_finish.run_locked(fn,(-16.,16.),budget)["evaluations_sha256"])
            self.assertEqual(r["decision"]["final_offer"]["short_flank_depth"],0)
