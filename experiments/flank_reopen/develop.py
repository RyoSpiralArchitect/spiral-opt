"""Select once on the old A/B observations, including every reopened-route tie and control."""
import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
import numpy as np

from experiments.affine_finish.common import sha,write_json
from experiments.flank_reopen import data,design,history

SPAN_NAMES=("long_span","short_span","long_slope","short_slope","short_two_span","short_two_slope")
FAMILIES=design.previous.FAMILIES


def diagnostics(folder,panel,rows):
    details=np.fromfile(folder/(panel+".geometry"),dtype=data.GEOM)
    different=rows[(rows["code"]&3)!=((rows["code"]>>2)&3)]
    assert len(details)==len(different)
    for name in ("center","slot","code","status","pad"):
        assert np.array_equal(details[name],different[name])
    assert np.isfinite(details["spans"]).all()
    good=(details["code"]&3)<2
    good &= ((details["code"]>>2)&3)==2
    result={}
    for slot in design.PRIMARY:
        part=details[(details["slot"]==slot)&good]
        by_status={}
        for status in design.STATUSES:
            values=part["spans"][part["status"]==status]
            info=dict(count=len(values))
            if len(values):
                info["span_min_median_max"]={name:[float(min(v)),float(np.median(v)),float(max(v))]
                                             for name,v in zip(SPAN_NAMES,values.T)}
                if status==4:
                    ss,span,slope=values[:,1],values[:,4],values[:,5]
                    depth=(ss<10.)&(span>=10.)&(slope==0.)
                    band=(ss<6.5)&(slope==0.)&(span>=6.744140625)&(span<6.748046875)
                    assert not np.any(depth|band)
                    info["overlapping_failed_tests"]=dict(short_span_ge_10=int(sum(ss>=10.)),two_span_lt_10=int(sum(span<10.)),
                          two_slope_nonzero=int(sum(slope!=0.)),short_span_ge_6_5=int(sum(ss>=6.5)),
                          outside_old_window=int(sum((span<6.744140625)|(span>=6.748046875))))
            by_status[design.STATUS_NAMES[status]]=info
        result[str(slot)]=by_status
    return result


def select(folder,out):
    folder=Path(folder)
    families=np.array([c[1] for c in design.CELLS])
    input_hashes={}
    diag={}; histograms=[]; denominator=[]
    for panel in history.OLD:
        r=data.read_rows(folder/(panel+".rows"))
        hist=json.loads((folder.parent/(panel+"-history.json")).read_text())
        assert len(r)==hist["closed"]
        masks,counts=data.histogram(r)
        histograms.append((masks,counts))
        diag[panel]=diagnostics(folder,panel,r)
        open_choice=design.Rule("open",design.STATUSES,-1,0)
        total=data.policy_counts(open_choice,masks,counts)["strict_saved"]
        assert total.tolist()==hist["strict_opportunities_by_slot"]
        if panel.startswith("confirm"):
            denominator.extend(int(total[s]) for s in design.PRIMARY)
        for ext in ("rows","geometry"):
            name=panel+"."+ext
            input_hashes[name]=sha(folder/name)
    assert sum(denominator)==35366 and all(denominator)
    candidates=[]
    for i,rule in enumerate(design.RULES):
        strict=[];coarse=offers=0
        losses={f:[0,0] for f in FAMILIES}
        for panel,(masks,counts) in zip(history.OLD,histograms):
            d=data.policy_counts(rule,masks,counts)
            if panel.startswith("confirm"):
                strict.extend(int(d["strict_saved"][s]) for s in design.PRIMARY)
            coarse+=int(d["coarse_saved"][families==0].sum())
            offers+=int(d["offers"].sum())
            for j,f in enumerate(FAMILIES):
                losses[f][0]+=int(d["strict_lost"][families==j].sum())
                losses[f][1]+=int(d["coarse_lost"][families==j].sum())
        candidates.append(dict(id=i,**asdict(rule),primary_saved=strict,strict_total=sum(strict),linear_coarse_all=coarse,
                     losses=losses,safe=not any(any(v) for v in losses.values()),offers=offers))
    def best(items):
        def rank(v):
            return min(Fraction(k,n) for k,n in zip(v["primary_saved"],denominator)),v["strict_total"],v["linear_coarse_all"],-v["offers"],-len(v["statuses"]),-v["id"]
        win=max((v for v in items if v["safe"]),key=rank)
        return win["id"] if win["strict_total"] else 0
    winner=best(candidates)
    champions={k:best([candidates[0],*(v for v in candidates if v["kind"]==k)]) for k in ("open",*design.KINDS)}
    write_json(out/"diagnosis.json",dict(by_primary_slot=diag,primary_slots=design.PRIMARY,by_slot_condition=design.CELLS,
               residuals=denominator,historical_sha256=input_hashes))
    write_json(out/"development.json",dict(candidates=candidates,safe_candidates=sum(v["safe"] for v in candidates),
               primary_slots=design.PRIMARY,denominator=denominator))
    write_json(out/"selection.json",dict(winner=winner,rule=asdict(design.RULES[winner]),champions=champions,
               development_sha256=sha(out/"development.json"),diagnosis_sha256=sha(out/"diagnosis.json"),
               input_sha256=input_hashes))
    print(winner,design.RULES[winner],candidates[winner]["strict_total"],"/",sum(denominator),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("out",type=Path)
    opt=p.parse_args();opt.out.mkdir(parents=True,exist_ok=True);select(opt.folder,opt.out)
