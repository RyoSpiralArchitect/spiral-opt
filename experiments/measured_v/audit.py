"""Independently recalculate the scalar ledger counters from raw or compressed case words."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
from experiments.affine_finish.common import sha, write_json
from experiments.measured_v import data, design, score


@contextmanager
def words(source, panel, metadata):
    if source.is_dir():
        metadata["groups"]=sha(source/(panel+".groups"))
        with (source/(panel+".codes")).open("rb") as fp:
            yield fp
        return
    try:
        import zstandard
        def reader(fp): return zstandard.ZstdDecompressor().stream_reader(fp)
    except ImportError:
        from compression import zstd
        def reader(fp): return zstd.ZstdFile(fp, "rb")
    emitted=False
    with source.open("rb") as fp, reader(fp) as z, tarfile.open(fileobj=z, mode="r|") as archive:
        for member in archive:
            assert member.isfile() and member.name in ("first/"+panel+".codes","first/"+panel+".groups")
            payload=archive.extractfile(member)
            if member.name.endswith(".codes"):
                assert not emitted
                emitted=True
                yield payload
            else:
                metadata["groups"]=hashlib.sha256(payload.read()).hexdigest()
    assert emitted


def recalculate(source,panel,n,idx):
    h=hashlib.sha256();metadata={}
    categories=[Counter() for _ in range(data.SLOTS)]
    groups=data.slots()
    # Only these 16 center-matched linear slots enter the clustered statistics.
    seen=sorted({s for ids in groups.values() for s in ids})
    loc={s:j for j,s in enumerate(seen)}
    squares=np.zeros((len(groups),2,3),dtype="i8")
    quart=[];cumulative=np.zeros(4,dtype="i8")
    with words(source,panel,metadata) as fp:
        for first in range(0,n,min(n//4,32768)):
            rows=min(min(n//4,32768),n-first)
            size=rows*data.SLOTS*4
            buf=fp.read(size)
            assert len(buf)==size,(first,len(buf),size)
            h.update(buf)
            vals=np.frombuffer(buf,dtype="<u4").reshape(rows,data.SLOTS)
            for s,counts in enumerate(categories):
                k,num=np.unique(vals[:,s],return_counts=True)
                counts.update(dict(zip(k.tolist(),num.tolist())))
            z=data.decode(vals[:,seen])
            diag,use,_=data.choose(z,idx)
            ctl=np.where(use,z["return"],z["parent"])
            for g,(name,ids) in enumerate(groups.items()):
                where=[loc[s] for s in ids]
                new=diag[:,where];old=z["parent"][:,where];ret=ctl[:,where]
                for level in (1,2,3):
                    hit=(new>=level)
                    for k,ref in enumerate((old,ret)):
                        d=hit.sum(axis=1,dtype="i8")-(ref>=level).sum(axis=1,dtype="i8")
                        squares[g,k,level-1]+=d@d
                if name=="primary":
                    witness=(old<2)&(z["old_v"][:,where]>=2)
                    cumulative+=np.array([((new>=2)&(old<2)).sum(),((new<2)&(old>=2)).sum(),
                                          witness.sum(),(witness&(new>=2)).sum()],dtype="i8")
            if (first+rows)%(n//4)==0: quart.append([*cumulative.tolist(),int(squares[0,0,1])])
        assert not fp.read(1)
    hist=[]
    for c in categories:
        keys=np.array(list(c),dtype="u4");weight=np.array(list(c.values()),dtype="i8")
        assert int(weight.sum())==n
        z=data.decode(keys)
        diag,use,corr=data.choose(z,idx)
        control,_,_=data.choose(z,design.control(idx))
        s,d,b,cap,act=design.RULES[idx]
        alt,_,_=data.choose(z,design.RULES.index((s,d,b,cap,3-act)))
        v=dict(prefix254=z["prefix254"],natural255=z["natural255"],
               conditional255=np.where(use,z["probe"],z["natural255"]),parent=z["parent"],old_v=z["old_v"],
               anchor604=z["anchor"],diagnostic=diag,alternative=alt,**{"return":control})
        flat=[]
        for name in score.ROLES:
            flat.extend(int(weight[v[name]==j].sum()) for j in range(4))
        for a,b in score.PAIRS:
            xy=4*v[a]+v[b]
            flat.extend(int(weight[xy==j].sum()) for j in range(16))
        wit=(v["old_v"]>=2)&(v["parent"]<2)
        flat.extend(int(weight[m].sum()) for m in (use,corr,wit,wit&use,wit&(diag>=2),wit&(diag>=3)))
        hist.append(flat)
    checks=b"".join(np.asarray(x,dtype="<u8").tobytes() for x in (hist,squares,quart))
    metadata["codes"]=h.hexdigest()
    return checks,metadata


def audit(source,panel,report,out):
    source_report=json.loads(report.read_text())
    counts,digests=recalculate(source,panel,source_report["centers"],source_report["diagnostic"])
    dg=hashlib.sha256(counts).hexdigest()
    assert dg==source_report["counter_sha256"]
    assert digests==source_report["stream_sha256"]
    write_json(out,dict(panel=panel,centers=source_report["centers"],independent_integer_recount=True,
                        counter_sha256=dg,stream_sha256=digests,score_sha256=sha(report)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("panel");p.add_argument("report",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();audit(a.source,a.panel,a.report,a.out)
