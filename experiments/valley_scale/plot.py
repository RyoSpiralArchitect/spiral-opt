"""Plot conditional recovery beside the share of all residual cases the last rule can reach."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS=(("confirm","known+2","Known +¼"),("confirm","new-3","New −⅜"),("confirm","new+1","New +⅛"),
      ("confirm","new+3","New +⅜"),("confirm","shoulder+1","Shallower competitor"),
      ("challenge","deformed+1","Changed background"))

def plot(folder,target):
    reports={k:json.loads((folder/(k+"-extended.json")).read_text()) for p in ("confirm","challenge") for k in (p+"-a",p+"-b")}
    fig,(left,right)=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={"width_ratios":[1.05,1.]})
    fig.subplots_adjust(left=.18,right=.99,top=.74,bottom=.19,wspace=.13)
    modes=(("selected","Competing-floor calibration","#60528a","s"),("anchor","Local trough fit","#be672d","^"),
           ("integrated","Integrated shoulder fit","#096e67","o"))
    for j,(p,key,label) in enumerate(ROWS):
        entries=[reports[p+"-"+s]["blocks"][key]["families"]["linear_well"]["strict"] for s in ("a","b")]
        eligible=sum(x["actionable"] for x in entries);all_res=sum(x["curvature_residual"] for x in entries)
        for h,(m,title,color,mark) in enumerate(modes):
            saved=sum(x["policies"][m]["saved"] for x in entries)
            if eligible:
                left.scatter(100*saved/eligible,j+(h-1)*.16,s=52,marker=mark,c=color,
                             label=title if j==0 else None,zorder=3)
        right.barh(j,100,height=.34,color="#e6ebe9")
        if all_res:
            right.barh(j,100*eligible/all_res,height=.34,color="#5b8a84")
        right.text(104,j,f"{eligible:,} / {all_res:,}",va="center",fontsize=9)
    for ax in (left,right):
        ax.set_ylim(len(ROWS)-.5,-.5);ax.set_yticks(range(len(ROWS)))
        ax.set_xticks([0,25,50,75,100]);ax.grid(axis="x",color="#e0e6e3");ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
    left.set_xlim(-5,105);left.set_yticklabels([v[2] for v in ROWS]);right.set_yticklabels([])
    right.set_xlim(-1,167)
    left.set_title("Recovery among actionable V wells",loc="left",fontsize=13,weight="bold")
    right.set_title("Actionable share of all residual V wells",loc="left",fontsize=13,weight="bold")
    left.set_xlabel("Recovered at a gap of 0.001 (%)");right.set_xlabel("Cases reaching the last decision (%)")
    fig.suptitle("When can the final evaluation rescue a missed V well?",x=.035,y=.97,ha="left",fontsize=18,weight="bold")
    handles,labels=left.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.027,.89),ncol=3,frameon=False,fontsize=10)
    fig.text(.035,.065,"Independent panels A and B pooled by grid condition. Every policy receives 256 evaluations. "
             "The background challenge reuses a paired subset.",fontsize=9,color="#40524f")
    fig.savefig(target,dpi=150,facecolor="white",metadata={"Software":"spiral-opt"})
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("png",type=Path)
    opt=p.parse_args();plot(opt.folder,opt.png)
