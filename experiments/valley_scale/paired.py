"""Match the deformed background to the same centers, widths, competitor, and grid."""
import argparse
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import write_json
from experiments.valley_scale import audit,data,design


def source(folder,panel):
    cells=design.panel_cells(panel);ns=len(cells);stride=128*ns+32
    path=folder/(panel+".ledger");n=path.stat().st_size//stride
    dense=np.memmap(path,dtype="u1",mode="r",shape=(n,stride))
    a=np.fromfile(folder/(panel+".features"),dtype=data.DTYPE)
    return ns,dense,a,audit.masks(folder,panel,a)


def chunk(dataset,start,stop):
    ns,dense,a,choice=dataset
    words=dense[start:stop,:-32].reshape(-1,ns,2)[:,-6:]
    nv=words[:,:,0]&3;v=(words[:,:,0]>>2)&3;flags=words[:,:,1]
    base=np.where(flags&1,v,nv)
    lo,hi=np.searchsorted(a["center"],[start*64,stop*64])
    rows=a[lo:hi]
    use=rows["slot"]>=ns-6
    ci=rows["center"][use]-start*64;slot=rows["slot"][use]-(ns-6)
    output={"parent":base}
    for m in audit.MAJOR:
        take=choice[m][lo:hi][use]
        improved=base.copy()
        improved[ci[take],slot[take]]=v[ci[take],slot[take]]
        output[m]=improved
    return output,nv,v,(flags&2)!=0


def compare(folder,s):
    old=source(folder,"confirm-"+s);new=source(folder,"challenge-"+s)
    groups=len(new[1]);table={}
    for start in range(0,groups,1024):
        stop=min(start+1024,groups)
        prev,pn,pv,pe=chunk(old,start,stop);cur,cn,cv,ce=chunk(new,start,stop)
        for j,(_,f,width,_) in enumerate(design.CELLS[-6:]):
            cell=table.setdefault(design.FAMILIES[f]+"/"+str(width),{})
            for lev,k in (("strict",2),("coarse",1)):
                t=cell.setdefault(lev,{})
                endpoints=[("actionable",pe[:,j]&(pn[:,j]<k)&(pv[:,j]>=k),ce[:,j]&(cn[:,j]<k)&(cv[:,j]>=k))]
                for mode in prev:
                    before=prev[mode][:,j]>=k;after=cur[mode][:,j]>=k
                    endpoints.append((mode,before,after))
                    if mode!="parent":
                        endpoints.append((mode+"_rescues",before&(prev["parent"][:,j]<k),after&(cur["parent"][:,j]<k)))
                for m,before,after in endpoints:
                    metrics=t.setdefault(m,{"both":0,"original_only":0,"deformed_only":0})
                    metrics["both"]+=int((before&after).sum())
                    metrics["original_only"]+=int((before&~after).sum())
                    metrics["deformed_only"]+=int((~before&after).sum())
    write_json(folder/("paired-"+s+".json"),dict(centers=groups*64,matched_cases=groups*64*6,
        grid=.125,competitor_minimum=-.25,by_family_width=table))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("panel",choices=("a","b"))
    args=p.parse_args();compare(args.folder,args.panel)
