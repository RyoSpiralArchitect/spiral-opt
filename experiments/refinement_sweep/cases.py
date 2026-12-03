"""Case generation and black-box objectives for the staged refinement experiment."""
from importlib import util
from itertools import product
import math
from pathlib import Path
import random

# Load the frozen implementation regardless of cwd and sys.path order in spawned workers.
_PRIOR_PATH = Path(__file__).resolve().parents[1] / "strategy_sweep" / "panel.py"
_spec = util.spec_from_file_location("spiral_strategy_sweep_panel", _PRIOR_PATH)
_prior = util.module_from_spec(_spec)
_spec.loader.exec_module(_prior)

SIZES = {"screen": 192, "race": 512, "confirm": 1536, "transfer": 1024, "neighbors": 768}
SPLIT_SEEDS = {"screen": 202612045001, "race": 202612045002,
               "confirm": 202612045003, "transfer": 202612045004, "neighbors": 202612045005}
WIDTHS = _prior.WIDTHS
BUDGETS = _prior.BUDGETS
FAMILIES = (*_prior.FAMILIES, "flat_needle", "rastrigin")
TRANSFER_FAMILIES = ("cusp", "double_basin", "chirp", "edge_well")
SCREEN_WIDTHS = dict(zip(FAMILIES, (0.015, 0.06, 0.06, 0.24, 0.015, 0.06)))


def make_blocks(split):
    """Generate one split in full. Each ID is meaningful together with its split."""
    rng = random.Random(SPLIT_SEEDS[split])
    blocks = []
    for i in range(SIZES[split]):
        radius = rng.uniform(1.0, 14.0)
        sign = rng.choice((-1, 1))
        block = dict(id=i, split=split, center=sign*radius,
                     narrow_side=rng.choice((-1, 1)), decoy_center=-sign*rng.uniform(1.5, 12.0),
                     decoy_scale=rng.uniform(0.75, 1.5), ripple_weight=rng.uniform(0.12, 0.26),
                     ripple_frequency=rng.uniform(4.0, 8.0),
                     smooth_frequencies=[rng.uniform(0.35, 0.75), rng.uniform(1.6, 2.8),
                                         rng.uniform(5.0, 8.0)])
        if split == "transfer":
            boundary = rng.random() < 0.25
            inward_fraction = rng.uniform(0.1, 1.75)
            block.update(edge_offset=0.0 if boundary else inward_fraction,
                         chirp_rate=rng.uniform(0.08, 0.30),
                         coordinate_shift=rng.uniform(-20.0, 20.0), coordinate_scale=2**rng.uniform(-2.0, 2.0),
                         value_shift=rng.uniform(-4.0, 4.0), value_scale=2**rng.uniform(-3.0, 3.0))
        blocks.append(block)
    return blocks


def cells(split):
    """List the exact family, width and logical budget strata, in declared order."""
    if split not in SIZES:
        raise ValueError(f"unknown split {split}")
    if split == "screen":
        return [(family, width, budget) for family, width in SCREEN_WIDTHS.items()
                for budget in (256, 1024)]
    if split == "transfer":
        return list(product(TRANSFER_FAMILIES, WIDTHS, BUDGETS))
    return [(family, width, budget) for family in FAMILIES
            for width in ((0.06,) if family == "rastrigin" else WIDTHS) for budget in BUDGETS]


def latent_minimizer(block, family, width):
    if family == "edge_well":
        return math.copysign(16.0-width*block["edge_offset"], block["center"])
    return block["center"]


def _transfer_objective(block, family, width):
    c = latent_minimizer(block, family, width)
    d = block["decoy_center"]
    if family == "cusp":
        def cusp(z):
            background = 0.12 + 0.025*abs(z) + 0.28*math.sin(0.8*z)**2
            return min(background, -1.0 + abs(z-c)/width)
        return cusp

    if family == "double_basin":
        def double_basin(z):
            t, h = z-c, z-d
            q = (t*h)/(abs(d-c)*width)
            return -1.0 + 2.0*q*q/(1.0+q*q) + 0.52*t*t/(t*t+h*h)
        return double_basin

    if family == "chirp":
        k, rate = block["smooth_frequencies"][1], block["chirp_rate"]

        def chirp(z):
            t = z-c
            distance = 0.5*math.log1p((t/(4.0*width))**2)
            theta = k*t + rate*t*t
            return -1.0 + distance + 0.65*math.sin(theta)**2/(1.0+0.02*t*t)
        return chirp

    if family == "edge_well":
        def edge_well(z):
            background = 0.08 + 0.003*(z-d)**2 + 0.03*math.sin(z)**2
            return min(background, -1.0 + math.log1p(abs(z-c)/width)**2)
        return edge_well

    raise ValueError(f"unknown transfer family {family}")


def make_case(block, family, width):
    """Return objective, external bounds, global minimum and gap normalization."""
    if width not in WIDTHS:
        raise ValueError(f"unsupported width {width}")
    if block["split"] != "transfer":
        if family not in FAMILIES or block["split"] not in SIZES:
            raise ValueError(f"invalid family or split: {family}, {block['split']}")
        return _prior.make_objective(block, family, width), _prior.BOUNDS, -1.0, 1.0

    latent = _transfer_objective(block, family, width)
    shift, scale = block["coordinate_shift"], block["coordinate_scale"]
    offset, gain = block["value_shift"], block["value_scale"]
    low, high = shift-16.0*scale, shift+16.0*scale

    def objective(x):
        # Preserve the exact mathematical endpoints under the binary64 affine inverse.
        if x == low:
            z = -16.0
        elif x == high:
            z = 16.0
        else:
            z = (x-shift)/scale
        return offset + gain*latent(z)

    return objective, (low, high), offset-gain, gain
