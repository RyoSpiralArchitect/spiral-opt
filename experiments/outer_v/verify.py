"""Cross-check the receipt, development lock, all public archives and the prior result."""
import argparse
from collections import Counter
import json
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.offset_v.verify import verify as parent_verify
from experiments.outer_v import HERE, RESULTS, archives, design, layout, ledger, parent, remainder, score

TAG = "outer-v-256-20261217"
HISTORY = {
    "parent":"a770413a57c730f3ae0ee5cd13f37f49e3f68dc0",
    "protocol":"ac2163796134767165cdf75ca950ed3c0d1867df",
    "selection":"0d56ca8696ab9cab096ba4ab25235e419f87ee09",
    "direction":"964c06d6ba96879fecac73f23c9e939ee1b3064a",
    "remainder":"3ac010dfc18e0faf236ca79c74b0ec9e759d8421"
}


def read(name,base=RESULTS):
    return json.loads((base/(name+".json")).read_text())


def manifest(files):
    sources = {p.name:sha(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.suffix in (".py",".md")}
    reports = {p.name:sha(p) for p in sorted(RESULTS.iterdir()) if p.is_file() and p.name!="run.json"}
    def cost(panels):
        rows = [read(p+"-pool") for p in panels]
        return dict(cases=sum(r["cases"] for r in rows),solver_calls_per_case=256,
                    comparison_endpoints=sum(r["extra_endpoints"] for r in rows),
                    calls_per_native_pass=sum(r["shared_calls"] for r in rows),passes=2)
    def replay(prefix):
        info = [read(prefix+p+"-replay") for p in layout.FRESH]
        return dict(opportunities=sum(r["opportunities"] for r in info),
                    calls_per_replay=sum(r["physical_calls"] for r in info),passes=2)
    return dict(study="Outer slopes before the last call",release_tag=TAG,commits=HISTORY,
                parent_run_sha256=sha(parent.RESULTS/"run.json"),parent_verified_files=list(parent_verify()),
                source_sha256=sources,result_sha256=reports,policies=len(design.RULES)-1,
                fresh_centers=read("parameters")["unique_new_centers"],
                main=cost(layout.PANELS),paired_stress=cost(layout.FRESH[:2]),stress_additional_centers=0,
                development_callbacks=replay("dev-"),fresh_callbacks=replay(""),
                sample_calls=sum(read(p+"-samples")["callback_calls"] for p in layout.FRESH),
                portability_calls_per_runtime=sum(read(p+"-portability")["callback_calls_per_runtime"] for p in layout.FRESH),
                remainder_calls={key:sum(read(p+"-remainder")[key] for p in layout.PANELS)
                                 for key in ("solver_calls","extra_calls")},
                remainder_b_prediction=remainder.predictions(read("confirm-b-remainder")["records"]),
                adopted_rule=read("adoption")["rule"],**files)


def check_panel(p,history,record):
    prefix = ("dev-" if history else "")+p
    r = read(prefix)
    a = read(prefix+"-pool")
    b = read(prefix+"-replay")
    n,m = layout.size(p,history),len(layout.cells(p))
    selection = read("selection")
    execs = read("execution")
    for row in (r,a):
        assert [row[k] for k in ("panel","history","centers","slots","cases")]==[p,history,n,m,n*m]
    assert b["panel"]==p and b["centers"]==n and b["keys_sha256"]==a["keys_sha256"]
    assert a["opportunities"]==b["opportunities"]==sum(c[5] for c in a["counts"])
    assert b["public_runs"]==(2 if history else 3)*a["opportunities"]
    assert b["physical_calls"]==b["public_runs"]*256
    assert b["ordered_sha256"]==execs["replayed_identically"][prefix]
    assert sum(c[6] for c in a["counts"])==a["extra_endpoints"]==a["shared_calls"]-n*m*256
    assert all(sum(c[:4])==n for c in a["counts"])
    assert r["selection_sha256"]==sha(RESULTS/"selection.json")
    assert r["controls"]==score.controls(selection)
    assert set(r["by_rule"])==set(r["mask_sha256"])==set(map(str,r["controls"].values()))
    active = r["by_rule"][str(selection["diagnostic"])]
    all_cases,linear = active["all"],active["linear"]
    assert a["opportunities"]==all_cases["eligible"]==r["by_rule"]["1"]["all"]["changed"]
    assert r["gates"]==score.checks(all_cases,linear,p.startswith("stress"))
    audit = read("audit")["development" if history else "fresh"][p]
    assert r["gates"]==audit["gates"] and a["opportunities"]==audit["observations"]
    assert linear["targets"]==sum(r["linear_target_overlap"].values())==sum(r["turns"]["targets"].values())
    assert linear["strict"]["gained"]==r["linear_target_overlap"]["both"]+r["linear_target_overlap"]["selected_only"]
    for row in r["by_rule"].values():
        total = row["all"]
        assert total["changed"]==sum(total[k] for k in ("better","equal","worse"))
        for key,_ in ledger.LEVELS:
            item = total[key]
            assert item["net"]==item["gained"]-item["lost"]==item["hits"]-item["parent"]
            for field in ("hits","parent","gained","lost"):
                assert item[field]==sum(row[k][key][field] for k in ("linear","quadratic","ripple_decoy"))
    for name,k in ledger.LEVELS:
        assert sum(sum(c[k:4]) for c in a["counts"])==all_cases[name]["parent"]
        for field in ("parent","hits","gained","lost"):
            assert sum(s[name][field] for s in r["by_slot"])==all_cases[name][field]
    archive = "development.tar.zst" if history else p+".tar.zst"
    folder = "dev/" if history else "first/"
    entries = record["uncompressed"][archive]
    assert entries[folder+p+".obs"]==dict(bytes=b["opportunities"]*ledger.ROW.size,sha256=b["features_sha256"])
    params = read("parameters",parent.RESULTS if history else RESULTS)["panels"]["confirm-"+p[-1]]
    assert b["params_sha256"]==params["sha256"]
    if history:
        assert b["diagnostic"] is None and b["selection_sha256"] is None
        assert selection["inputs"][p]==b["features_sha256"]
        prior = read(p+"-packing",parent.RESULTS)
        assert all(prior["streams"][k]==v for k,v in a["streams"].items())
        assert prior["ordered_groups_sha256"]==a["ordered_groups_sha256"]
        return
    assert b["selection_sha256"]==r["selection_sha256"] and b["diagnostic"]==selection["diagnostic"]
    assert b["changes"]==all_cases["changed"]
    for ext in ("groups","bins"):
        assert entries[folder+p+"."+ext]["sha256"]==a["streams"][ext]
    assert entries[folder+p+".groups"]["bytes"]==n//256*(32+16*m)
    assert entries[folder+p+".bins"]["bytes"]%5==0
    full = execs["full"]
    assert full["first"][p]["streams"]==full["repeat"][p]["streams"]
    assert full["first"][p]["streams"]["groups"]==a["streams"]["groups"]
    assert [full[k][p]["workers"] for k in ("first","repeat")]==[19,16]
    samples = read(p+"-samples")
    assert [g["group"] for g in samples["groups"]]==[0,n//256-1]
    assert samples["cases"]==512*m and samples["public_runs"]*256==samples["callback_calls"]
    cross = read(p+"-portability")
    assert cross["changed"]["cases"]==all_cases["changed"]
    assert cross["changed"]["cases"]+cross["other_opportunities"]["cases"]==b["opportunities"]
    assert cross["first_group"]["cases"]==256*m
    assert cross["callback_calls_per_runtime"]==256*(256*m+b["opportunities"])
    if p in layout.PANELS:
        rest = read(p+"-remainder")
        records = rest["records"]
        assert rest["params_sha256"]==params["sha256"]
        assert len(records)==rest["remaining"]==linear["curvature_targets"]-linear["strict"]["gained"]
        assert rest["cases"]==256*rest["groups_by_slot"] and rest["solver_calls"]==256*rest["cases"]
        assert rest["centers"]==len({q["center"] for q in records})
        assert rest["reasons"]==dict(Counter(q["reason"] for q in records))
        for field in ("early_level","late_level","improved"):
            assert rest[field]==sum(q[field] for q in records)
        assert len(records)==len({(q["center"],q["slot"]) for q in records})
        for q in records:
            assert 0<=q["center"]<n and 0<=q["slot"]<m and q["slot"]%6<2
            assert q["alternative"]<=.001<q["gap"]
            assert (q["expected"]==q["actual"])==(q["reason"]=="exact")
            for name in ("early","late"):
                err = min(abs(q[name]*32/t-1) for t in read("calibration",parent.RESULTS)["modes"]["raw"])
                assert q[name+"_level"]==(err<=2**-46)


def verify(assets=None):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    record = read("run")
    files = {k:record[k] for k in ("release_assets","uncompressed")}
    assert manifest(files)==record
    assert {k:set(v) for k,v in files["uncompressed"].items()}==archives.expected()
    archive_files = files["release_assets"]
    assert set(archive_files)==set(archives.expected())|{"SHA256SUMS"}
    sums = RESULTS/"SHA256SUMS"
    assert archives.file_info(sums)==archive_files["SHA256SUMS"]
    assert sums.read_text().splitlines()==[archive_files[n]["sha256"]+"  "+n for n in sorted(archives.expected())]
    if assets:
        assert archives.inventory(assets)==files
    lock,draws,execs = read("selection"),read("parameters"),read("execution")
    assert lock["candidate"]==lock["diagnostic"]==2 and lock["sweep"]["tested"]==30870
    assert lock["parent_sha256"]==record["parent_run_sha256"]
    assert lock["protocol_sha256"]==sha(HERE/"PROTOCOL.md") and lock["design_sha256"]==sha(HERE/"design.py")
    assert lock["development_sha256"]==sha(RESULTS/"development.csv")
    assert read("direction")["plan_sha256"]==sha(HERE/"DIRECTION.md")
    assert read("audit")["ranking"]["sweep"]==lock["sweep"]
    assert execs["published_solver_sha256"]==sha(HERE/"__init__.py")
    assert execs["full"]["public"]["commit"]==HISTORY["selection"]
    assert execs["full"]["public"]["sha256"]==draws["selection_sha256"]==sha(RESULTS/"selection.json")
    assert execs["binary_sha256"]==read("execution",parent.RESULTS)["binary_sha256"]
    assert draws["historical_centers"]==641_271_744
    assert record["fresh_centers"]==sum(n for n,seed in layout.PANELS.values())
    assert draws["unique_centers_including_history"]==641_271_744+record["fresh_centers"]
    assert draws["prior_manifests"]["experiments.offset_v.prepare"]==sha(parent.RESULTS/"parameters.json")
    for p,(n,seed) in layout.PANELS.items():
        assert n==draws["panels"][p]["centers"] and seed==draws["panels"][p]["seed"]
    for p in layout.FRESH:
        check_panel(p,True,record)
        check_panel(p,False,record)
    assert read("adoption")==score.adoption({p:read(p) for p in layout.FRESH},lock)
    assert read("adoption")["rule"]==read("audit")["adopted"]
    return len(record["source_sha256"]),len(record["result_sha256"])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archives",type=Path)
    ap.add_argument("--record",type=Path,help="build the run receipt from a verified inventory")
    a = ap.parse_args()
    if a.record:
        write_json(RESULTS/"run.json",manifest(json.loads(a.record.read_text())))
    print(*verify(a.archives))
