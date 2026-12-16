"""Check the evidence chain, frozen design, independent decisions and published files."""
import argparse
import json
from pathlib import Path
from experiments.affine_finish.common import sha, write_json
from experiments.turnback_v.verify import verify as parent
from experiments.offset_v import HERE, RESULTS, archives, design, layout, ledger, score, transfer

TAG = "offset-v-256-20261216"
HISTORY = {
    "parent":"3e0b01b1e57124defda14d04b08c09fb214cc22c",
    "protocol":"549298a3843afbceba613b0dce71c4dcaa641ec6",
    "calibration":"6390810b67fdd5d9bb3d2f9988e4a58f84557318",
    "selection":"28cbb5785adb16e5d40974d6eba9c653874ad8e3",
    "transfer_protocol":"edd732051202cb02d12d02f1ea889a2e196d436a",
    "recalibration":"0cd3bd84eb21f348e6478b55f15c20450b713dbb",
    "sensitivity_plan":"9e6b59a0f9c28f4799eb7cab8abf10bff3eb0567",
    "residual_plan":"0a4958ea50ec05bde2f4ab2bd50ead02e646626d"
}


def read(name):
    return json.loads((RESULTS/(name+".json")).read_text())


def manifest(assets):
    sources = {p.name:sha(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.suffix in (".py",".cpp",".md")}
    reports = {p.name:sha(p) for p in sorted(RESULTS.iterdir()) if p.is_file() and p.name!="run.json"}
    main = [read(p) for p in score.PANELS]
    extra = [read(p) for p in transfer.PANELS]
    def cost(panels):
        cases = sum(r["cases"] for r in panels)
        calls = sum(r["shared_evaluations"] for r in panels)
        return dict(cases=cases,solver_calls_per_case=256,comparison_endpoints=calls-256*cases,
                    calls_per_native_pass=calls,passes=2)
    return dict(study="Last V from an off-position observation",release_tag=TAG,commits=HISTORY,
                parent_run_sha256=sha(HERE.parent/"turnback_v/results/run.json"),parent_verified_files=list(parent()),
                source_sha256=sources,result_sha256=reports,policies=len(design.RULES)-1,
                fresh_centers=read("parameters")["unique_new_centers"],
                development_prefix_cases=layout.DEV*54*2,development_replayed_targets=sum(read(p+"-targets")["targets"] for p in layout.PANELS),
                main=cost(main),additional=cost(extra),additional_unique_centers=0,
                adopted_rule=read("adoption")["rule"],recalibration_passed=all(all(r["checks"].values()) for r in extra),
                **assets)


def verify_panel(panel,record):
    extended = panel in transfer.PANELS
    stress = panel.startswith("stress")
    m = 18 if stress else 54
    n = transfer.CENTERS if extended else design.STRESS if stress else layout.PANELS[panel][0]
    r = read(panel)
    assert (r["panel"],r["slots"],r["centers"],r["cases"])==(panel,m,n,m*n)
    assert r["selection_sha256"]==sha(RESULTS/"selection.json")
    assert r["shared_evaluations"]==r["cases"]*layout.BUDGET+r["extra_calls"]
    assert 0<=r["extra_calls"]<=r["cases"]
    stage = "transfer" if extended else "full"
    streams = read("execution")[stage]
    raw = streams["first"][panel]["streams"]
    assert raw==streams["repeat"][panel]["streams"]
    assert [streams[s][panel]["workers"] for s in ("first","repeat")]==([2,3] if extended else [19,16])
    if extended:
        assert r["offset"]==transfer.START==design.STRESS
        assert r["recalibration_sha256"]==sha(RESULTS/"recalibration.json")
        assert all(r["streams"][k]==v for k,v in raw.items())
        name,prefix,exts = "transfer.tar.zst","transfer/first/",("groups","rows")
    else:
        packed = read(panel+"-packing")
        assert packed["calibration_sha256"]==sha(RESULTS/"calibration.json")
        assert all(packed["streams"][k]==v for k,v in (raw|r["streams"]).items())
        assert raw["groups"]==r["streams"]["groups"]
        assert packed["ordered_groups_sha256"]==r["ordered_groups_sha256"]
        assert r["controls"]==read("selection")["controls"]
        name,prefix,exts = panel+".tar.zst","first/",("groups","bins","picked")
    data = record["uncompressed"][name]
    for k in exts:
        assert r["streams"][k]==data[prefix+panel+"."+k]["sha256"]
    assert data[prefix+panel+".groups"]["bytes"]==n//256*ledger.group(m).size
    key = "union" if extended else str(r["diagnostic"])
    active = r["by_rule"][key]
    a = active["all"]
    if not extended:
        assert data[prefix+panel+".bins"]["bytes"]==a["eligible"]*5
        assert data[prefix+panel+".picked"]["bytes"]==a["changed"]*ledger.RAW.size
        assert score.checks(a,active,r["by_slot"],stress)==r["checks"]
    else:
        assert data[prefix+panel+".rows"]["bytes"]==a["eligible"]*ledger.RAW.size
    assert a["changed"]==sum(r["final_gap"].values())
    for k,_ in ledger.LEVELS:
        for field in ("parent","hits","gained","lost","net"):
            assert sum(s[k][field] for s in r["by_slot"])==a[k][field]
        assert a[k]["net"]==a[k]["gained"]-a[k]["lost"]==a[k]["hits"]-a[k]["parent"]
    assert sum(r["location"]["linear"]["recovered"]["improved"])==active["linear"]["strict"]["gained"]
    trial = read(panel+"-audit")
    assert trial["panel_passed"]==all(r["checks"].values()) and trial["changed"]==a["changed"]
    assert trial["ordered_groups_sha256"]==r["ordered_groups_sha256"] and trial["eligible"]==a["eligible"]
    tests = read(panel+"-callbacks")
    assert [block["group"] for block in tests["groups"]]==[0,n//256-1]
    assert tests["cases"]==512*m and tests["public_runs"]==5*tests["cases"]
    changes = read(panel+"-changes")
    assert changes["cases"]==a["changed"] and changes["public_runs"]==2*a["changed"]
    assert all(t["callback_calls"]==256*t["public_runs"] for t in (changes,tests))
    if extended or not stress:
        portable = read(panel+"-portability")
        assert portable["first_group"]["cases"]==256*m
        assert portable["changed"]["cases"]==a["changed"]
        assert portable["callback_calls_per_runtime"]==256*sum(portable[k]["cases"] for k in ("first_group","changed","nearby_rejected"))
    nested = read("sensitivity")["panels"][panel]
    assert [s["relative_tolerance"] for s in nested]==list(design.TOLERANCE)
    assert [s["changed"] for s in nested]==sorted(s["changed"] for s in nested)
    assert nested[0]["changed"]==a["changed"]
    for k,_ in ledger.LEVELS:
        assert nested[0][k]=={j:a[k][j] for j in ("gained","lost")}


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
    assert lock["candidate"]==lock["diagnostic"]==2007 and lock["sweep"]["tested"]==8856
    assert lock["calibration_sha256"]==sha(RESULTS/"calibration.json")
    assert lock["development_sha256"]==sha(RESULTS/"development.json")
    assert lock["protocol_sha256"]==sha(HERE/"PROTOCOL.md")
    assert read("sensitivity")["plan_sha256"]==sha(HERE/"SENSITIVITY.md")
    assert read("residual")["plan_sha256"]==sha(HERE/"RESIDUAL.md")
    assert read("recalibration")["protocol_sha256"]==sha(HERE/"TRANSFER.md")
    for stage,name in (("full","selection"),("transfer","recalibration")):
        public = execs[stage]["public"]
        assert public["commit"]==HISTORY[name] and public["sha256"]==sha(RESULTS/(name+".json"))
    assert record["fresh_centers"]==sum(n for n,seed in layout.PANELS.values())
    assert draws["unique_centers_including_history"]==603_523_008+record["fresh_centers"]
    assert draws["historical_centers"]==603_523_008 and draws["selection_sha256"]==sha(RESULTS/"selection.json")
    assert read("adoption")==score.adoption(RESULTS)
    dev = files["uncompressed"]["development.tar.zst"]
    assert read("calibration")["inputs_sha256"]==dev["dev/calibration.bin"]["sha256"]
    calibration = files["uncompressed"]["transfer.tar.zst"]["transfer/calibration.bin"]
    assert read("recalibration")["inputs_sha256"]==calibration["sha256"]
    for p,(n,seed) in layout.PANELS.items():
        residuals = read("residual")["panels"][p]
        for key,row in residuals["location"].items():
            ref = read(p)["by_rule"]["2007"][key]
            assert row["targets"]==ref["targets"]==row["recovered"]+row["ineligible"]+row["eligible_residuals"]
            assert row["recovered"]==ref["strict"]["gained"]
            assert row["near"]==residuals["additional"][key]["strict"]["gained"]
        assert n==draws["panels"][p]["centers"] and seed==draws["panels"][p]["seed"]
        assert transfer.START+transfer.CENTERS<=n
        t = read(p+"-targets")
        assert t["queries_sha256"]==execs["historical_sources"][p+".queries"]
        assert t["rows_sha256"]==dev["dev/"+p+".targets"]["sha256"]
        for k in ("groups","bins"):
            assert read("dev-"+p+"-packing")["streams"][k]==dev["dev/"+p+"."+k]["sha256"]
    for p in (*score.PANELS,*transfer.PANELS):
        verify_panel(p,record)
    return len(record["source_sha256"]),len(record["result_sha256"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",type=Path)
    p.add_argument("--record",type=Path,help="build the run receipt from a verified inventory")
    a = p.parse_args()
    if a.record:
        write_json(RESULTS/"run.json",manifest(json.loads(a.record.read_text())))
    print(*verify(a.archives))
