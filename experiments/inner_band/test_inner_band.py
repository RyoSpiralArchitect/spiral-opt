from dataclasses import replace
from functools import partial
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments import affine_finish,short_flank
from experiments.inner_band import design,geometry as g,lock,run,run_locked
from experiments.inner_band.overlay import pack
from experiments.short_flank.geometry import Profile
from experiments.three_valleys.prepare import PARAM,unpack_block
from experiments.three_valleys.replay import recorded


class GeometryTests(unittest.TestCase):
    def test_band_limits_and_missing_anchor(self):
        profile=Profile(4,0,5.,1.5,0.,0.,((1.5,0.,0.,0.),(6.5,0.,0.,0.)))
        self.assertTrue(g.in_band(profile))
        self.assertFalse(g.in_band(None))
        self.assertFalse(g.in_band(replace(profile,status=3)))
        self.assertFalse(g.in_band(replace(profile,short_span=6.5)))
        for span,slope,want in ((math.nextafter(6.5,0.),0.,False),(math.nextafter(7.,0.),0.,True),
                                (7.,0.,False),(6.75,1e-16,False)):
            sample=replace(profile,runs=(profile.runs[0],(span,slope,0.,0.)))
            self.assertEqual(g.in_band(sample),want)

    def test_units_reflection_and_extra_distant_observations(self):
        x=(-3.,-1.,0.,.5,4.)
        points=dict(zip(x,(1.,.25,0.,.125,1.),strict=True))
        a=g.shape(points,.125)
        self.assertIsNotNone(a)
        translated={8.-4*z:3.+2*y for z,y in points.items()}
        self.assertEqual(a,g.shape(translated,7.5))
        self.assertEqual(a,g.shape(points|{90.:500.},.125))
        self.assertIsNone(g.shape({0.:0.,1.:1.,2.:1.},.125))
        self.assertIsNone(g.shape({z:1. for z in x},.125))

    def test_shape_window_half_open_and_buffer(self):
        window=lock.INNER[0]
        self.assertTrue(window.accepts(.53125))
        self.assertFalse(window.accepts(.59375))
        self.assertTrue(window.accepts(.59375,expanded=True))
        self.assertTrue(g.Window(0,1024,2048).accepts(1.))
        self.assertFalse(g.accepts("inner",lock.INNER,None,6.7))
        self.assertEqual(len(list(g.rules())),47302)
        self.assertEqual(len(list(g.rules(exterior=True))),4084)
        lock.verify()


class ArchiveTests(unittest.TestCase):
    def test_concurrent_repack_preserves_verified_output(self):
        digest=lambda data:hashlib.sha256(data).hexdigest()
        with TemporaryDirectory() as work:
            data=Path(work)
            parent=bytes(848*64)
            band=bytes(48*64)
            (data/"sample.bin").write_bytes(parent)
            (data/"sample.band").write_bytes(band)
            (data/"sample.features").write_bytes(b"")
            evidence=dict(centers=4096,features_sha256=digest(b""),raw_sha256=digest(parent),band_sha256=digest(band))
            (data/"sample-evidence.json").write_text(json.dumps(evidence))
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda _:pack(data,"sample"),range(4)))
            manifest=(data/"sample-overlay.json").read_bytes()
            archive=(data/"sample.combined").read_bytes()
            self.assertEqual(digest(archive),json.loads(manifest)["combined_sha256"])
            self.assertEqual(len(archive),64*1024)
            (data/"sample.bin").write_bytes(parent[:-1])
            with self.assertRaises(AssertionError):
                pack(data,"sample")
            self.assertEqual((data/"sample-overlay.json").read_bytes(),manifest)
            self.assertEqual((data/"sample.combined").read_bytes(),archive)


class PublicTests(unittest.TestCase):
    def test_historical_decisions_and_paid_prefix(self):
        # The first development-A case satisfying each specified decision pattern.
        fixtures=(
            (0,"009269b8e0462ac0000000000000f0bf9fa6a74f6ca01b40b6853e665043ed3f62ed52ed61fec53f702658be6bd31b40425af4c971f30240000000000000000000000000000000000000000000000000000000000000f03f0000000000000000000000000000f03f",(True,True,True)),
            (0,"d3b5f09391432ac0000000000000f03ff09bff9b7e7c15406c1b076b00b1f33f425f3eb0c03cc53ffee0a44b8c1e1d4034bb2fa454befb3f000000000000000000000000000000000000000000000000000000000000f03f0000000000000000000000000000f03f",(True,True,False)),
            (4,"ce79a76175422ac0000000000000f03f5a642162083107402b5bbfda01c5f43f5af8a92a208ec33fa4beb85d88f11f4038f44315467e0340000000000000000000000000000000000000000000000000000000000000f03f0000000000000000000000000000f03f",(True,False,False)),
        )
        for col,packed,choices in fixtures:
            block=unpack_block(PARAM.unpack(bytes.fromhex(packed)),"familiar")
            fam,width,k=design.CELLS[col];fn,bounds,*_=design.objective(block,fam,width)
            _,old=recorded(short_flank.run_locked,fn,bounds,k)
            _,v=recorded(affine_finish.run_locked,fn,bounds,k)
            self.assertEqual(old[:-16],v[:-16])
            for mode,use in zip(design.ROLES[-3:],choices,strict=True):
                with self.subTest(family=fam,mode=mode,use=use):
                    result,raw=recorded(partial(run,mode),fn,bounds,k)
                    self.assertEqual(raw,v if use else old)
                    offer=result["decision"]["final_offer"]
                    self.assertEqual(offer["band_votes"][mode],use)
                    self.assertTrue(offer["inner_band"])

    def test_other_budgets_and_constant_objective(self):
        for budget,fn in ((255,lambda x:abs(x-.25)),(512,lambda x:(x-.25)**2),(256,lambda x:1.)):
            a,old=recorded(short_flank.run_locked,fn,(-16.,16.),budget)
            b,new=recorded(run_locked,fn,(-16.,16.),budget)
            self.assertEqual(old,new)
            self.assertFalse(b["decision"]["final_offer"]["inner_band"])
            self.assertEqual(a["evaluations_sha256"],b["evaluations_sha256"])
