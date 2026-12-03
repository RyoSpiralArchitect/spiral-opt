"""Deterministic scalar test functions for the strategy sweep; standard library only."""
import math
import random

BOUNDS = (-16.0, 16.0)
FAMILIES = ("hidden", "asymmetric", "ripple_decoy", "smooth_multi")
WIDTHS = (0.015, 0.06, 0.24)
BUDGETS = (256, 512, 1024)
TRANSFER_CELLS = tuple(("flat_needle", width) for width in WIDTHS) + (("rastrigin", 0.06),)
TRANSFER_BLOCKS = 128
SPLIT_SEEDS = {"dev": 202612041701, "holdout": 202612041702, "transfer": 202612041703}


def make_blocks(split, n):
    """Draw n blocks; a larger n preserves the exact prefix for that split."""
    if split not in SPLIT_SEEDS:
        raise ValueError(f"unknown split: {split}")
    if type(n) is not int or n < 0:
        raise ValueError("n must be a nonnegative integer")
    rng = random.Random(SPLIT_SEEDS[split])
    blocks = []
    for i in range(n):
        radius = rng.uniform(1.0, 14.0)
        sign = rng.choice((-1, 1))
        blocks.append(dict(
            id=i, split=split, center=sign * radius,
            narrow_side=rng.choice((-1, 1)),
            decoy_center=-sign * rng.uniform(1.5, 12.0),
            decoy_scale=rng.uniform(0.75, 1.5),
            ripple_weight=rng.uniform(0.12, 0.26),
            ripple_frequency=rng.uniform(4.0, 8.0),
            smooth_frequencies=[rng.uniform(0.35, 0.75), rng.uniform(1.6, 2.8),
                                rng.uniform(5.0, 8.0)]))
    return blocks


def make_objective(params, family, width):
    """Return the deterministic binary64 objective. All supported minima are −1."""
    if width not in WIDTHS or (family == "rastrigin" and width != 0.06):
        raise ValueError(f"unsupported width {width} for {family}")
    c = params["center"]

    def background(x):
        return 1.0 - math.exp(-x * x)

    if family == "hidden":
        return lambda x: min(background(x), ((x - c) / width)**2 - 1.0)

    if family == "asymmetric":
        narrow_side = params["narrow_side"]

        def asymmetric(x):
            delta = x - c
            side_scale = (0.5 if narrow_side * delta > 0 else 1.5) * width
            return min(background(x), (delta / side_scale)**2 - 1.0)

        return asymmetric

    if family == "ripple_decoy":
        d, scale = params["decoy_center"], params["decoy_scale"]
        a, k = params["ripple_weight"], params["ripple_frequency"]

        def ripple_decoy(x):
            u = (x - c) / width
            true_well = u * u - 1.0 + a * math.sin(k * u)**2
            decoy = ((x - d) / scale)**2 - 0.4
            return min(background(x), true_well, decoy)

        return ripple_decoy

    if family == "smooth_multi":
        k1, k2, k3 = params["smooth_frequencies"]
        smooth_scale_sq = (4.0 * width)**2

        def smooth_multi(x):
            t = x - c
            sq = t * t
            distance = 1.8 * sq / (smooth_scale_sq + sq)
            ripples = (0.34 * math.sin(k1 * t)**2 + 0.18 * math.sin(k2 * t)**2
                       + 0.09 * math.sin(k3 * t)**2)
            return -1.0 + distance + ripples

        return smooth_multi

    if family == "flat_needle":
        def flat_needle(x):
            delta = x - c
            return (delta / width)**2 - 1.0 if abs(delta) < width else 1.0

        return flat_needle

    if family == "rastrigin":
        def rastrigin(x):
            t = x - c
            return t * t + 10.0 * (1.0 - math.cos(2.0 * math.pi * t)) - 1.0

        return rastrigin

    raise ValueError(f"unknown family: {family}")
