"""Replay the historical routing pilot from the spiral-opt repository root.
Use native Linux x86-64 CPython 3.13.5 and glibc 2.43. Run python -S -B - < probe.py.
The existing height rule and all case/endpoint receipts are from b8ca96b.
"""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from statistics import NormalDist

from experiments import flank_height
from experiments.flank_gate import development
from experiments.flank_height import study

C = study.c
COHORTS = development.COHORTS


def valley_count(paid, scout, scout_only):
    ordered = sorted(scout if scout_only else paid.items())
    ys = [y for _, y in ordered]
    excursion = (max(ys) - min(ys)) / 16
    if excursion == 0:
        return 0
    spacing = (scout[-1][0] - scout[0][0]) / (len(scout) - 1)
    peak = ys[0]
    trough = None
    previous = None
    count = 0
    for index, (x, y) in enumerate(ordered[1:], 1):
        # On the scout, integer indices express the spacing exactly.
        position = index if scout_only else x
        distance = 4 if scout_only else 4 * spacing
        if trough is None:
            peak = max(peak, y)
            if peak - y >= excursion:
                trough = position, y
        elif y < trough[1]:
            trough = position, y
        elif y - trough[1] >= excursion:
            if previous is None or trough[0] - previous >= distance:
                count += 1
                previous = trough[0]
            peak = y
            trough = None
    return count


def polynomial_votes(shape, points, native, v):
    flags = dict(quadratic=False, both_cubics=False, validated_cubics=False)
    left, center, right = shape.left, shape.bottom, shape.right
    if not (left < native < right and left < v < right):
        return flags
    width = right - left
    scale = max(points.values()) - points[center]
    def z(x):
        return (x - center) / width
    def height(x):
        return (points[x] - points[center]) / scale
    l, r = z(left), z(right)
    a = (height(right) / r - height(left) / l) / (r - l)
    b = height(right) / r - a * r
    def quadratic(t):
        return t*(a*t+b)
    def basis(t):
        return (t-l)*t*(t-r)
    def model(coefficient, t):
        return quadratic(t) + coefficient*basis(t)
    def votes(coefficient):
        return model(coefficient,z(v)) < min(0., model(coefficient,z(native)))
    flags["quadratic"] = votes(0.)
    xs = sorted(points)
    i = xs.index(center)
    if i < 2 or i+2 >= len(xs):
        return flags
    xl, xr = xs[i-2], xs[i+2]
    kl = (height(xl)-quadratic(z(xl))) / basis(z(xl))
    kr = (height(xr)-quadratic(z(xr))) / basis(z(xr))
    flags["both_cubics"] = votes(kl) and votes(kr)
    validated = [k for k,x in ((kl,xr),(kr,xl))
                 if abs(height(x)-model(k,z(x))) <= .5*abs(height(x)-quadratic(z(x)))]
    flags["validated_cubics"] = bool(validated) and all(votes(k) for k in validated)
    return flags


def add(total, r, base_vote, new_vote):
    total["historical_disagreement_rows"] += 1
    total["switched_on_disagreements"] += new_vote != base_vote
    for level in ("strict", "coarse"):
        direction = int(r[level])  # V success minus parent success on that case.
        diff = (int(new_vote) - int(base_vote))*direction
        total[level+"_rescues"] += diff > 0
        total[level+"_losses"] += diff < 0
        total[level+"_net_vs_height"] += diff
        total[level+"_net_vs_native"] += int(new_vote)*direction


def main():
    source = study.RESULTS/"selection"
    meta = json.loads((source/"selection.json").read_text())
    assert C.sha(source/"selection.json") == flank_height.SELECTION_SHA256
    assert C.sha(source/"features.csv.gz") == meta["files"]["features.csv.gz"]
    with gzip.open(source/"features.csv.gz", "rt", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 4560
    totals = defaultdict(Counter)
    paired = defaultdict(Counter)
    roles = ("scout_three", "prefix_three", "quadratic", "both_cubics", "validated_cubics")
    policy = study.solver.parse(flank_height.LOCKED_RULE)
    checksum = hashlib.sha256()
    calls = 0
    for cohort in COHORTS:
        domain = "affine" if cohort.startswith("affine") else "familiar"
        blocks = C.read_json_gz(development.source(cohort)/"blocks.json.gz")[domain]
        for row in rows:
            if row["cohort"] != cohort:
                continue
            block = int(row["block"])
            budget = int(row["budget"])
            family = row["family"]
            f, bounds, minimum, norm = C.make_case(blocks[block], family, float(row["width"]))
            parent, paid, raw = C.public_parent(f,bounds,budget)
            dh = hashlib.sha256(raw[:-16]).hexdigest()
            assert dh == row["prefix_sha256"]
            checksum.update(bytes.fromhex(dh))
            points = dict(paid[:-1])
            scout = paid[:budget-48]
            assert len(scout) == len(dict(scout)) and scout == sorted(scout)
            shape = study.solver.valley(points,bounds,budget)
            assert all(getattr(shape,k) == float(row[k]) for k in ("edge_height","across","radius","outer_strength"))
            base_vote = study.solver.prior.accepts(policy,shape)
            native = paid[-1][0]
            v = study.solver.finish.coordinates(shape,points,native)[2]
            assert v != native
            vg = C.gap(min(min(points.values()),f(v)),minimum,norm)
            pg = C.gap(parent["fun"],minimum,norm)
            assert development.differences(pg,vg) == tuple(int(row[k]) for k in ("coarse","strict"))
            calls += budget
            flags = dict(scout_three=valley_count(points,scout,True)>=3,
                         prefix_three=valley_count(points,scout,False)>=3,
                         **polynomial_votes(shape,points,native,v))
            for role in roles:
                vote = base_vote or flags[role]
                for group in (cohort, cohort+"/"+family, cohort+"/fold-"+str(block%2)):
                    add(totals[role+"/"+group],row,base_vote,vote)
                if role == "prefix_three":
                    sign = int(row["strict"])
                    paired[cohort][block] += (int(vote)-int(base_vote))*sign
    sigmas = {}
    for cohort in COHORTS:
        counter = paired[cohort]
        n = development.COUNTS[cohort]
        net = sum(counter.values())
        squares = sum(x*x for x in counter.values())
        assert net == totals["prefix_three/"+cohort]["strict_net_vs_height"]
        sigmas[cohort] = dict(n_centers=n, summed_block_squares=squares,
                              sd_hits_per_center=math.sqrt((squares-net**2/n)/(n-1)))
    normal = NormalDist()
    z = normal.inv_cdf(.995)
    def planning(mu, sd):
        needed = math.ceil(((z+normal.inv_cdf(math.sqrt(.8)))*sd/mu)**2)
        probs = {}
        for n in (524288,655360,786432,1179648):
            p = normal.cdf(mu*math.sqrt(n)/sd-z)
            probs[n] = dict(single_panel=p,both_panels=p*p)
        return dict(centers_per_panel_for_80pct_joint=needed,at_sample_sizes=probs)
    b = json.loads((study.RESULTS/"familiar-b"/"summary.json").read_text())
    native_contrast = b["groups"]["all"]["strict"]["paired"]["parent"]
    sd_height = (native_contrast["ci99"][1]-native_contrast["ci99"][0])/(2*z)*math.sqrt(b["blocks"])*16
    return dict(source_commit="b8ca96b08889ef576cff258a4efe94ac839cd16d",development_cases=5767168,
                historical_disagreements=len(rows),parent_replay_calls=calls,additional_V_replay_calls=len(rows),
                ordered_prefixes_sha256=checksum.hexdigest(),source_features_sha256=meta["files"]["features.csv.gz"],
                totals=dict(totals),block_variability=sigmas,
                planning_new_vs_height_for_20_extra_hits_per_131072_centers=planning(20/131072,sigmas["expanded"]["sd_hits_per_center"]),
                planning_locked_height_vs_native_at_previous_B_effect_and_variance=planning(native_contrast["gain"]*16,sd_height))


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
