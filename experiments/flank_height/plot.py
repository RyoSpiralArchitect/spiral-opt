"""Plot historical recovery and the two prespecified independent comparisons."""
import argparse
import json
from pathlib import Path


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter

    base=Path(__file__).resolve().parents[1]
    def read(method,path): return json.loads((base/method/"results"/path).read_text())
    methods=("flank_gate","flank_height")
    gray,orange,green="#636b73","#b25b19","#087266"
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Hiragino Sans","Noto Sans CJK JP","BIZ UDGothic","DejaVu Sans"],
                         "font.size":11,"axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,3,figsize=(13.9,4.25),gridspec_kw={"width_ratios":[1.1,1.2,1.2]})
    fig.subplots_adjust(left=.105,right=.98,bottom=.25,top=.80,wspace=.64)
    history=[read(m,"selection/selection.json") for m in methods]
    values=[history[0]["unconditional_effects"][0],*(h["selected_effects"][0] for h in history)]
    ax=axes[0]
    ax.barh([2,1,0],values,color=[gray,orange,green],height=.42)
    ax.set_yticks([2,1,0],["常にV字","傾き","高さ＋傾き"])
    for i,n in enumerate(values):
        ax.annotate(f"{n:+d}",(n,2-i),xytext=(-5 if n<0 else 5,0),textcoords="offset points",
                    ha="right" if n<0 else "left",va="center",fontsize=12)
    ax.set_xlim(-166,51);ax.set_ylim(-.5,2.5);ax.set_xlabel("親に対する成功数の差（件）")
    ax.set_title("前回の元の4族",loc="left",pad=15,fontweight="bold")
    for index,(domain,title,xlabel) in enumerate((("familiar","元の4族の独立確認","親との成功率差（ポイント）"),
                                                ("affine","cusp の独立確認","99%維持の余裕（ポイント）")),1):
        ax=axes[index]
        for m,method in enumerate(methods):
            for j,panel in enumerate(("a","b")):
                groups=read(method,f"{domain}-{panel}/summary.json")["groups"]
                metric=(groups["all"]["strict"]["paired"]["parent"] if domain=="familiar" else groups["cusp"]["strict"]["retention"])
                mean=metric["gain"]*100; lo,hi=(v*100 for v in metric["ci99"])
                y=3-m*2-j
                ax.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt="o" if j==0 else "s",
                            color=(orange,green)[m],ms=7,capsize=4,linewidth=1.8)
        ax.set_yticks([3,2,1,0],["傾き A","傾き B","高さ＋傾き A","高さ＋傾き B"])
        ax.set_ylim(-.65,3.65); ax.margins(x=.13)
        ax.set_title(title,loc="left",pad=15,fontweight="bold");ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f" if domain=="affine" else "%.3f"))
    for ax in axes:
        ax.axvline(0,color="#4b5358",lw=.9,zorder=0)
        ax.spines["left"].set_visible(False);ax.spines["bottom"].set_color("#abb5b7")
        ax.tick_params(axis="both",length=0,pad=7)
    fig.text(.105,.06,"正規化ギャップ 0.001。A・B と各実験の地点はすべて別。横線は地点単位の両側99%区間。",
             fontsize=10,color="#46525a")
    fig.savefig(output,dpi=165,facecolor="white",metadata={"Software":"spiral-opt"})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("output",type=Path)
    plot(parser.parse_args().output)
