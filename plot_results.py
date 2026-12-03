"""Reproducible descriptive chart from the saved native timing result."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def make_plots(show=False):
    t=json.loads((ROOT/'results/timing.json').read_text())['aggregate']['by_polisher']
    cases=[('all','All 27 cases'),('lbfgsb','L-BFGS-B (9 cases)'),('contract_both','Measured curvature (9 cases)'),('contract_secant','Secant reuse (9 cases)')]
    pos=np.arange(len(cases))
    fig,ax=plt.subplots(figsize=(10.2,5.4))
    for j,(key,label) in enumerate([('heavy_vs_values','v0.17: full-record replay'),('compact_vs_values','v0.18: compact replay')]):
        vals=[100*(t[p][key]['median_ratio']-1) for p,_ in cases]
        bars=ax.barh(pos+(j-.5)*.32,vals,height=.29,label=label)
        ax.bar_label(bars,labels=[f'{v:+.2f}%' for v in vals],padding=4)
    ax.set_yticks(pos,labels=[l for _,l in cases]);ax.invert_yaxis()
    ax.axvline(0,linestyle=':',linewidth=1)
    ax.set_xlim(-4,11)
    ax.set_xlabel('Whole-call runtime change vs raw-value sharing; negative is faster')
    ax.set_title('Terminal replay overhead: median of case-wise runtime ratios')
    ax.grid(True,axis='x',alpha=.2)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False,ncol=2)
    fig.text(.5,.02,'9 objectives × 3 polishers; 3 batches × 21 interleaved repeats.\nIncludes scope setup, hashing and public result assembly. Host-specific descriptive timing.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.1,1,1));fig.savefig(ROOT/'results/runtime_comparison.png',dpi=180)
    if show:plt.show()
    else:plt.close(fig)
if __name__=='__main__':make_plots()
