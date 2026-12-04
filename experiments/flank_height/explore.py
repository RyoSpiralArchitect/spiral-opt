"""Reproduce the historical exploratory screen that motivated adding exterior height."""
import argparse
import csv
import gzip
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.flank_gate import development, solver, study


def geometry(paid,bounds,budget):
    points=dict(paid[:-1])
    xs=sorted(points)
    bottom=min(points,key=points.get)
    i=xs.index(bottom)
    left,b,right=xs[i-1:i+2]
    wl,wr=b-left,right-b
    width=right-left
    low,high=points[b],max(points.values())
    height={x:(y-low)/(high-low) for x,y in points.items()}
    hl,hr=height[left],height[right]
    steep=max(hl/wl,hr/wr)
    grid=(bounds[1]-bounds[0])/(budget-49)
    native=paid[-1][0]
    valley=solver.finish.valley(points,bounds,budget)
    v=solver.finish.coordinates(valley,points,native)[2]
    # Quadratic through the bracket triplet in units of bracket width about the incumbent.
    l=wl/width; r=wr/width
    a=hl/l+hr/r; d=hr/r-a*r
    vertex=-d/(2*a)
    exterior=[xs[j] for j in (i-2,i+2) if 0<=j<len(xs)]
    residuals=[]
    for x in exterior:
        z=(x-b)/width; prediction=z*(a*z+d)
        denom=max(height[x],abs(prediction),hl,hr)
        residuals.append(abs(prediction-height[x])/denom if denom else 1.)
    native_error=abs((native-b)/width-vertex); v_error=abs((v-b)/width-vertex)
    return dict(steep=steep*grid,low_h=min(hl,hr),high_h=max(hl,hr),depth_v=max(0.,steep*abs(v-b)),
                curve=a*(grid/width)**2,quad_near=v_error/(v_error+native_error) if v_error+native_error else .5,
                quad_any=min(residuals,default=1.),quad_both=max(residuals,default=1.),native_dist=abs(native-b)/width,
                v_dist=abs(v-b)/width,native_in=int(left<native<right),edge_out=max((height[x] for x in exterior),default=0.),
                depth_quadratic=a*vertex*vertex,native_gap_norm=(native-b)/width)


def features(dest):
    rows=[]
    for cohort in development.COHORTS:
        domain="affine" if cohort.startswith("affine") else "familiar"
        blocks=study.c.read_json_gz(development.source(cohort)/"blocks.json.gz")[domain]
        with gzip.open(study.RESULTS/"development"/cohort/"differences.csv.gz","rt",newline="") as stream:
            for r in csv.DictReader(stream):
                B=int(r["budget"])
                f,bounds,_,_=study.c.make_case(blocks[int(r["block"])],r["family"],float(r["width"]))
                _,paid,_=study.c.public_parent(f,bounds,B)
                r.update(geometry(paid,bounds,B))
                rows.append(r)
    with study.c.compressed(dest) as f:
        writer=csv.DictWriter(f,tuple(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)


def screen(data,dest):
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier
    with gzip.open(data,"rt",newline="") as f: rows=list(csv.DictReader(f))
    columns=[k for k in tuple(rows[0])[7:] if k not in ("case_sha256","native_gap_norm")]
    matrix=np.array([[float(r[k]) for k in columns] for r in rows])
    cusp=np.array([r["family"]=="cusp" for r in rows])
    original=np.array([r["cohort"]=="familiar" for r in rows])
    expanded=np.array([r["cohort"]=="expanded" for r in rows])
    strict=np.array([int(r["strict"]) for r in rows])
    coarse=np.array([int(r["coarse"]) for r in rows])
    fold=np.array([int(r["block"])%4 for r in rows])
    label=strict+.3*coarse
    with dest.open("w",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(("depth","cusp_weight","vote_threshold","historical_familiar_strict_vs_native",
                         "expanded_familiar_strict_vs_native","cusp_strict_vs_unconditional_v","historical_familiar_coarse_vs_native"))
        for depth in (3,4,5,6,7):
            for cusp_weight in (8,32,128,512):
                prob=np.zeros(len(rows))
                for k in range(4):
                    train=(fold!=k)&(label!=0)
                    tree=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=8,random_state=0)
                    tree.fit(matrix[train],label[train]>0,sample_weight=np.where(cusp[train],cusp_weight,1)*np.abs(label[train]))
                    prob[fold==k]=tree.predict_proba(matrix[fold==k])[:,1]
                for cutoff in (.3,.5,.7,.85):
                    pick=prob>=cutoff
                    writer.writerow((depth,cusp_weight,cutoff,(pick*strict)[original].sum(),(pick*strict)[expanded].sum(),
                                     ((pick*strict)-strict)[cusp].sum(),(pick*coarse)[original].sum()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="mode",required=True)
    gen=subs.add_parser("features"); gen.add_argument("output",type=Path)
    fit=subs.add_parser("screen"); fit.add_argument("data",type=Path); fit.add_argument("output",type=Path)
    a=p.parse_args()
    if a.mode=="features":features(a.output)
    else:screen(a.data,a.output)
