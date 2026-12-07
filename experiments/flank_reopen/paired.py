"""Pair strict straight-V rescues at the same center before and after background deformation."""
import argparse
from pathlib import Path

import numpy as np

from experiments.affine_finish.common import write_json
from experiments.flank_reopen import data, design, selected


def compare(folder, panel):
    rows = data.read_rows(folder / (panel + ".rows"))
    use = data.choose(design.RULES[selected()], rows)
    strict = ((rows["code"] & 3) < 2) & (((rows["code"] >> 2) & 3) == 2)
    part = rows[use & strict]
    paired = {}
    for width in design.previous.WIDTHS[2:]:
        regular, deformed = [i for i, (tick, family, w, depth, _) in enumerate(design.CELLS)
                             if (tick, family, w, depth) == (1, 0, width, .25)]
        assert not design.CELLS[regular][-1] and design.CELLS[deformed][-1]
        a = part["center"][part["slot"] == regular]
        b = part["center"][part["slot"] == deformed]
        both = len(np.intersect1d(a, b, assume_unique=True))
        paired[str(width)] = dict(regular=len(a), deformed=len(b), both=both,
                                  regular_only=len(a)-both, deformed_only=len(b)-both)
    return paired


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, {p: compare(args.folder, p) for p in design.PANELS})
