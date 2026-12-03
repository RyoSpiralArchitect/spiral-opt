"""Analytic fixtures and sampling-contract checks; no optimizer is run."""
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases


def load_prior():
    spec = importlib.util.spec_from_file_location("prior_panel_test", HERE.parent/"strategy_sweep"/"panel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage_sizes_pairing_and_disjoint_draws():
    prior = load_prior()
    assert set(cases.SPLIT_SEEDS.values()).isdisjoint(prior.SPLIT_SEEDS.values())
    prior_centers = {b["center"] for s,n in (("dev",128),("holdout",512),("transfer",384))
                     for b in prior.make_blocks(s,n)}
    all_centers = set(prior_centers)
    for stage, size in cases.SIZES.items():
        blocks = cases.make_blocks(stage)
        assert len(blocks) == size and blocks == cases.make_blocks(stage)
        assert [b["id"] for b in blocks] == list(range(size))
        assert all(b["split"] == stage and 1 <= abs(b["center"]) <= 14 for b in blocks)
        assert json.loads(json.dumps(blocks[0])) == blocks[0]
        centers = {b["center"] for b in blocks}
        assert len(centers) == size and all_centers.isdisjoint(centers)
        all_centers.update(centers)
        expected = {"screen": 12, "race": 48, "confirm": 48, "transfer": 36, "neighbors": 48}
        assert len(set(cases.cells(stage))) == len(cases.cells(stage)) == expected[stage]


def test_previous_families_match_their_source():
    prior = load_prior()
    b = cases.make_blocks("race")[0]
    for family, w in {(f,w) for f,w,_ in cases.cells("race")}:
        f, bounds, minimum, scale = cases.make_case(b, family, w)
        reference = prior.make_objective(b, family, w)
        assert bounds == prior.BOUNDS and (minimum,scale) == (-1,1)
        assert f(b["center"]) == minimum
        for x in (*bounds, 0.0, b["decoy_center"], b["center"]+w/3):
            assert f(x) == reference(x)


def test_affine_minimum_decoy_and_edge_offsets():
    transfer = cases.make_blocks("transfer")
    fixtures = [next(b for b in transfer if b["edge_offset"]==0),
                next(b for b in transfer if b["edge_offset"]>0)]
    for b in fixtures:
        for family, w in {(f,w) for f,w,_ in cases.cells("transfer")}:
            fn, (lo,hi), minimum, scale = cases.make_case(b, family, w)
            a,s = b["coordinate_shift"], b["coordinate_scale"]
            assert (lo,hi) == (a-16*s,a+16*s)
            assert scale == b["value_scale"] and minimum == b["value_shift"]-scale
            p = cases.latent_minimizer(b, family, w)
            x = a+s*p
            assert lo<=x<=hi and 0 <= (fn(x)-minimum)/scale <= 1e-10
            if family=="edge_well":
                assert math.isclose(16-abs(p),w*b["edge_offset"],abs_tol=2e-15)
                if b["edge_offset"]==0: assert fn(x)==minimum and x in (lo,hi)
            if family=="double_basin":
                at_decoy = fn(a+s*b["decoy_center"])
                assert math.isclose((at_decoy-minimum)/scale,0.52,abs_tol=2e-13)
            for point in (lo,(lo+hi)/2,hi,x): assert fn(point)>=minimum
