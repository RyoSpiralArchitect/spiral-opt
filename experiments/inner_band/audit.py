"""Independent standard-library tally of complete group bytes, paired effects and commitments."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

from experiments.affine_finish.common import sha,write_json
from experiments.budget_three_valleys.audit import verify_interval
from experiments.inner_band import design,lock
from experiments.inner_band.evidence import ROW
from experiments.short_flank.audit import scores as earlier_scores

COMPARISONS=((9,6),(8,6),(7,6),(9,8),(9,7),(8,7),(9,2),(8,2),(6,2))


def scalar(code):
    old=earlier_scores(code&1023)
    assert not code&1024 or code&1008==112
    assert not code&6144 or code&1024
    return (*old,*(old[1] if code&flag else old[-1] for flag in (1024,2048,4096)))


def tally(table,cols,expected,n):
    width=len(cols)
    assert sum(table.values())==n and expected["cases"]==width*n
    for mode,bit in zip(design.ROLES[-3:],(1024,2048,4096),strict=True):
        assert expected["choices"][mode]==sum(c*sum(bool(pair[i]&bit) for i in cols) for pair,c in table.items())
    for label,level in (("coarse",1),("strict",2)):
        e=expected[label];hits=[0]*10;counts=Counter();pol=[Counter() for _ in range(3)]
        gross=[Counter() for _ in COMPARISONS];margins=[Counter() for _ in range(6)]
        for pair,mult in table.items():
            deltas=[0]*len(COMPARISONS);margin=[0]*6
            for col in cols:
                h=[int(x>=level) for x in scalar(pair[col])]
                for i,hit in enumerate(h):hits[i]+=mult*hit
                c,j,plateau,parent=h[2],h[3],h[5],h[6]
                original=c>j;recovered=original and parent;rem=c>parent;vwin=j>c;recent=parent>plateau
                for key,flag in (("original_veto_losses",original),("parent_rescues",recovered),("remaining",rem),
                        ("original_veto_wins",vwin),("original_veto_wins_kept_by_parent",vwin and parent),("previous_short_flank_uplift",recent)):
                    counts[key]+=mult*flag
                for i,(a,b) in enumerate(COMPARISONS):
                    d=h[a]-h[b];deltas[i]+=d
                    gross[i]["saved"]+=mult*(d>0);gross[i]["lost"]+=mult*(d<0)
                for i,z in enumerate(h[7:]):
                    for key,flag in (("additional",rem and z),("still_missed",rem and not z),("cumulative",original and z),
                        ("previous_rescues_retained",recovered and z),("veto_wins_retained",vwin and z),
                        ("previous_short_flank_uplift_retained",recent and z)):
                        pol[i][key]+=mult*flag
                    for mi,target in enumerate((90,95)):
                        margin[2*i+mi]+=100*(z-parent)-target*rem
            for records,values in ((gross,deltas),(margins,margin)):
                for rec,d in zip(records,values,strict=True):
                    rec["net"]+=mult*d;rec["squares"]+=mult*d*d;rec["nonzero_centers"]+=mult*(d!=0)
        assert hits==[e["hits"][name] for name in design.ROLES]
        assert all(e[k]==v for k,v in counts.items())
        def check(rec,actual,den):
            assert all(actual[k]==v for k,v in rec.items())
            # The shared interval helper checks the rate and both 99% limits from integer moments.
            verify_interval({**actual,"sum_squared_center_differences":rec["squares"]},n,den,rec["net"],rec["squares"])
        for i,(a,b) in enumerate(COMPARISONS):
            check(gross[i],e["comparisons"][design.ROLES[a]+"_vs_"+design.ROLES[b]],width)
        for i,mode in enumerate(design.ROLES[7:]):
            q=e["policies"][mode]
            assert all(q[k]==v for k,v in pol[i].items())
            for rate,num,den in (("fraction","additional","remaining"),("cumulative_fraction","cumulative","original_veto_losses")):
                assert q[rate]==(pol[i][num]/counts[den] if counts[den] else None)
            for j,target in enumerate((90,95)):
                check(margins[2*i+j],q["margins"][str(target)],width*100)


def audit(data,panel):
    saved=json.loads((data/(panel+".json")).read_text())
    n,seed=design.PANELS[panel];assert saved["seed"]==seed and saved["centers"]==n
    manifest=json.loads((data/(panel+"-evidence.json")).read_text())
    assert sha(data/(panel+".params"))==manifest["parameters_sha256"]
    raw=hashlib.sha256();parent=hashlib.sha256();bands=hashlib.sha256();commits=hashlib.sha256();hist={}
    ext,inner=lock.EXTERIOR[0],lock.INNER[0]
    # Use the independently frozen scalar thresholds and the stored minima and five-point shape.
    def within(value,window):
        return window.low/2048<=value and (value<window.high/2048 or value==1 and window.high==2048)
    with (data/(panel+".combined")).open("rb") as f,(data/(panel+".features")).open("rb") as features:
        row=features.read(ROW.size);data_row=ROW.unpack(row) if row else None
        begin=0
        while chunk:=f.read(2048*1024):
            raw.update(chunk);assert len(chunk)%1024==0
            for off in range(0,len(chunk),1024):
                r=chunk[off:off+1024];parent.update(r[:848]);bands.update(r[848:896])
                flags=[int.from_bytes(r[i:i+48],"little") for i in (384,848,896,944)]
                sample=bytearray();calculated=[0]*3
                while data_row and begin<=data_row[0]<begin+64:
                    idx,col,code,prefix,*v=data_row;k=(idx-begin)*6+col
                    assert r[k]==code and r[432+k]==0 and not(flags[0]>>k&1) and len(prefix)==32
                    assert 6.5<=v[18]<7. and v[16]<6.5 and v[17]>=4.
                    assert (int(v[14]<=.01)+int(v[14]<=.001),int(v[15]<=.01)+int(v[15]<=.001))==(code&3,code>>2&3)
                    votes=(True,within((v[18]-6.5)/.5,ext),within(v[19+inner.field],inner))
                    for j,vote in enumerate(votes):calculated[j]|=int(vote)<<k
                    sample.extend(row)
                    row=features.read(ROW.size);data_row=ROW.unpack(row) if row else None
                assert flags[1:]==calculated
                head=b"spiral-opt/inner-band/group/v1\0"+bytes.fromhex(lock.DIGEST)+panel.encode()+b"\0"+struct.pack("<Q",begin)
                group_hash=hashlib.sha256(head+r[816:848]+r[848:992]+sample).digest()
                assert group_hash==r[-32:];commits.update(group_hash)
                old=struct.iter_unpack("<IH",r[:384]);depth=struct.iter_unpack("<IH",r[432:816])
                for j,((ol,oh),(dl,dh)) in enumerate(zip(old,depth,strict=True)):
                    packed=ol|(oh<<32);d=dl|(dh<<32)
                    sig=(packed,d,*(g&63 for g in flags))
                    ix=begin+j
                    state=hist.get(sig)
                    if state is None:hist[sig]=[1,ix,ix]
                    else:state[0]+=1;state[2]=ix
                    flags=[g>>6 for g in flags]
                begin+=64
        assert not row and begin==n
    assert raw.hexdigest()==saved["combined_sha256"] and parent.hexdigest()==manifest["raw_sha256"] and bands.hexdigest()==manifest["band_sha256"]
    tables=[Counter(),Counter(),Counter()];ends={};distinct=0
    for (old,depth,plateau,band,extv,inn),(mult,first,last) in hist.items():
        codes=[]
        for col,(fam,w,_) in enumerate(design.CELLS):
            d=(depth>>(8*col))&255;assert d in (0,2)
            b=(old>>(8*col))&255|((plateau>>col)&1)<<8|bool(d)<<9|((band>>col)&1)<<10|((extv>>col)&1)<<11|((inn>>col)&1)<<12
            codes.append(b);h=scalar(b);distinct+=mult*bool(b&16)
            flags=[]
            if b&1024:flags.append("band")
            for i,bit in ((8,2048),(9,4096)):
                if b&bit and h[0]==h[1]:flags.append(design.ROLES[i]+"/tied_move")
                if b&1024 and not b&bit:flags.append(design.ROLES[i]+"/declined")
            for label,k in (("strict",2),("coarse",1)):
                for a,j in COMPARISONS[:4]:
                    if (h[a]>=k)!=(h[j]>=k):
                        flags.append(label+"/"+design.ROLES[a]+"_vs_"+design.ROLES[j]+("/gain" if h[a]>=k else "/loss"))
                if col<2 and h[2]>=k>h[9]:flags.append(label+"/linear_remaining")
            for ev in flags:
                key=f"{fam}/{w}/{ev}";lo,hi,_=ends.get(key,(n,-1,col))
                ends[key]=min(first,lo),max(last,hi),col
        for i,tab in enumerate(tables):tab[tuple(codes[2*i:2*i+2])]+=mult
    plan={(n//64-1)*i//8 for i in range(9)};expected={}
    for key,(lo,hi,col) in ends.items():plan.update((lo//64,hi//64));expected[key]=[lo,col]
    assert sorted(plan)==saved["audit_groups"] and expected==saved["example_ids"]
    for fam,table in zip(design.FAMILIES,tables,strict=True):
        g=saved["groups"][fam];tally(table,(0,1),g,n)
        for j,w in enumerate((.015,.06)):tally(table,(j,),g["widths"][str(w)],n)
    for mode in ("exterior_window","inner_shape"):
        criteria={}
        for fam,g in saved["groups"].items():
            s,t=g["strict"],g["coarse"];p=s["policies"][mode];old=mode+"_vs_short_flank"
            c=dict(no_strict_losses=s["comparisons"][old]["lost"]==0,no_coarse_losses=t["comparisons"][old]["lost"]==0)
            if fam=="linear_well":
                c.update(remaining_positive=s["remaining"]>0,strict_gain=s["comparisons"][old]["ci99"][0]>0,
                         all_prior_rescues=p["previous_rescues_retained"]==s["parent_rescues"])
                stretch={str(q):s["remaining"]>0 and p["margins"][str(q)]["ci99"][0]>=0 for q in (90,95)}
                stretch["full"]=s["remaining"]>0 and p["still_missed"]==0
            else:
                c.update(all_original_veto_wins=p["veto_wins_retained"]==s["original_veto_wins"],
                         strict_over_curvature=s["comparisons"][mode+"_vs_curvature"]["ci99"][0]>0)
            criteria[fam]=c
        assert saved["gates"][mode]==dict(passed=all(all(c.values()) for c in criteria.values()),criteria=criteria,stretch=stretch)
    comp="inner_shape_vs_exterior_window";gs=saved["groups"]
    assert saved["inner_over_exterior"]==dict(strict_linear_ci_positive=gs["linear_well"]["strict"]["comparisons"][comp]["ci99"][0]>0,
           zero_control_losses=all(gs[f][level]["comparisons"][comp]["lost"]==0 for f in design.FAMILIES[1:] for level in ("coarse","strict")))
    assert saved["shared_physical_calls"]==n*6*256+distinct and saved["ten_logical_calls"]==10*n*6*256
    write_json(data/(panel+"-audit.json"),dict(cases=6*n,groups=n//64,anchor_and_decision_hashes=commits.hexdigest(),
        unique_signatures=len(hist),combined_sha256=raw.hexdigest(),counts_gates_examples_verified=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("panel")
    a=p.parse_args();audit(a.data,a.panel)
