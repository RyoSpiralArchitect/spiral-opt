"""Illustrate a measured last call and the two independent affine comparisons."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.affine_finish import common


def extract(raw, metadata, output):
    summary=json.loads((metadata/"summary.json").read_text())
    common.require(summary["stage"]=="affine-a" and common.sha(raw)==summary["raw_sha256"],"wrong affine A data")
    with gzip.open(raw,"rt",newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["family"]=="cusp" and row["bottom"] and float(row["candidate_gap"])<=.001 and
                min(float(row[k+"_gap"]) for k in ("parent","t2","t4"))>.001 and
                float(row["left"])<float(row["native"])<float(row["right"])):
                break
        else:
            raise ValueError("no qualifying example")
    i=int(row["block"])
    block=common.read_json_gz(metadata/"blocks.json.gz")["affine"][i]
    selected=dict(stage="affine-a",block=block,family=row["family"],width=float(row["width"]),budget=int(row["budget"]),
                  raw_sha256=summary["raw_sha256"],
                  coordinates={k:float(row[k]) for k in ("left","bottom","right","native","picked")},
                  gaps={k:float(row[k+"_gap"]) for k in ("parent","candidate","t2","t4")})
    common.write_json(output,selected)


def draw(root,output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator
    example=json.loads((root/"illustrated-case.json").read_text())
    points=example["coordinates"]
    f,_,minimum,scale=common.make_case(example["block"],example["family"],example["width"])
    left,right=points["left"],points["right"]
    def position(x): return (x-left)/(right-left)
    def gap(x): return max(0.,(f(x)-minimum)/scale)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False}):
        fig,(ax,forest)=plt.subplots(1,2,figsize=(11.4,4.7),layout="constrained",gridspec_kw={"width_ratios":[1,1.12]})
        xs=sorted({left+(right-left)*i/450 for i in range(451)}|set(points.values()))
        ax.plot([position(x) for x in xs],[gap(x) for x in xs],color="#586a74",lw=1.7)
        ax.axhline(.001,color="#77858a",lw=1,linestyle="--",label="Gap target 0.001")
        prev=[points[k] for k in ("left","bottom","right")]
        ax.scatter([position(x) for x in prev],list(map(gap,prev)),s=40,color="#29343c",zorder=3,label="Three paid samples")
        for key,marker,color,label in (("native","X","#a14834","Previous last request"),
                                       ("picked","D","#007d6c","New last request")):
            x=points[key]
            ax.scatter(position(x),gap(x),s=60,color=color,marker=marker,edgecolor="white",linewidth=.5,zorder=4,label=label)
        ax.set(xlabel="Position within the observed bracket",ylabel="Normalized objective gap",xlim=(-.045,1.045))
        ax.set_title(f"One cusp at budget {example['budget']}   ·   panel A, block {example['block']['id']:,}",loc="left",fontsize=11)
        ax.legend(frameon=False,fontsize=8,loc="best"); ax.grid(alpha=.13)
        vals=[]
        for i,st in enumerate(("affine-a","affine-b")):
            results=json.loads((root/st/"summary.json").read_text())["groups"]["all"]["strict"]["paired"]
            for j,(r,col) in enumerate((("parent","#086e63"),("t4","#41658a"))):
                v=results[r]; mid=v["gain"]*1000; lo,hi=[x*1000 for x in v["ci99"]]
                y=3-2*i-j
                forest.errorbar(mid,y,xerr=[[mid-lo],[hi-mid]],fmt="o",markersize=6,color=col,capsize=4)
                forest.text(mid,y+.17,f"{mid:+.3f}",ha="center",va="bottom",fontsize=8,color=col)
                vals.extend((lo,hi))
        forest.set_yticks([3,2,1,0],["A vs. previous gate","A vs. fixed T4","B vs. previous gate","B vs. fixed T4"])
        lo=min(0,*vals); hi=max(0,*vals); pad=.09*max(.1,hi-lo)
        forest.set_xlim(lo-pad,hi+pad); forest.set_ylim(-.5,3.65)
        forest.axvline(0,color="#879297",lw=.9); forest.grid(axis="x",alpha=.16)
        forest.set_xlabel("Additional strict successes per 1,000 cases")
        forest.xaxis.set_major_locator(MaxNLocator(5))
        forest.set_title("Gap 0.001 across all four affine families",loc="left",fontsize=11)
        fig.suptitle("Spending the last evaluation on a fitted valley bottom",x=.02,ha="left",fontsize=15,fontweight="bold")
        fig.supxlabel("The curve illustrates one recorded bracket. Bars show paired 99% intervals across independent blocks.",
                      fontsize=9,color="#4a585e")
        fig.savefig(output,dpi=160,bbox_inches="tight",facecolor="white"); plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=common.RESULTS)
    parser.add_argument("--extract",type=Path,help="full affine A CSV")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.extract:
        extract(args.extract,args.results/"affine-a",args.output or args.results/"illustrated-case.json")
    else:
        draw(args.results,args.output or args.results/"comparison.png")
