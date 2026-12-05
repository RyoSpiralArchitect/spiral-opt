"""Describe the signed tilt of all eligible intervals and the outcome-changing subsets."""
import argparse
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import write_json
from experiments.long_slope import design, records


def describe(rows):
    ratios = rows["ratio"]
    directions = {}
    for key, keep in (("rise",ratios > 0.), ("fall",ratios < 0.)):
        magnitude = np.abs(ratios[keep])
        quantiles = np.quantile(magnitude,[0,.1,.5,.9,1]).tolist() if len(magnitude) else None
        directions[key] = dict(count=len(magnitude), min_p10_median_p90_max=quantiles)
    return dict(count=len(rows), left=int(np.count_nonzero(rows["side"] < 0)), directions=directions)


def profiles(folder):
    result = {}
    for panel in design.PANELS:
        a = records.rows(folder/(panel+".slopes"))
        native, v = a["code"] & 3, (a["code"] >> 2) & 3
        masks = dict(all=np.ones(len(a),bool), strict_gain=(native < 2) & (v == 2),
                     strict_loss=(native == 2) & (v < 2), coarse_gain=(native == 0) & (v > 0),
                     coarse_loss=(native > 0) & (v == 0), tie=native == v)
        masks["any_loss"] = masks["strict_loss"] | masks["coarse_loss"]
        result[panel] = {}
        for j, family in enumerate(design.FAMILIES):
            for width, cells in (("both",a["cell"]//2 == j),("0.015",a["cell"] == 2*j),("0.06",a["cell"] == 2*j+1)):
                result[panel][family+"/"+width] = {key:describe(a[cells & mask]) for key,mask in masks.items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    write_json(args.output, profiles(args.data))
