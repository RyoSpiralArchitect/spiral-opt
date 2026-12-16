"""Verify the frozen policy, accounting, adoption, source chain and optional public assets."""
import argparse
import json
from pathlib import Path

from experiments.affine_finish.common import sha
from experiments.measured_v.verify import verify as parent
from experiments.turnback_v import HERE, adoption, archives, contrast, design, ledger, neighborhood, score


def sources():
    return {p.name:sha(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.suffix in (".py",".cpp",".md",".hpp")}


def reports():
    return {p.name:sha(p) for p in sorted((HERE/"results").iterdir()) if p.is_file() and p.name!="run.json"}


def verify(assets=None):
    results = HERE/"results"
    def read(name):
        return json.loads((results/(name+".json")).read_text())
    record = read("run")
    assert record["parent_verified_files"] == list(parent())
    assert record["parent_run_sha256"] == sha(HERE.parent/"measured_v/results/run.json")
    assert record["source_sha256"] == sources() and record["result_sha256"] == reports()
    assert record["budget"] == 256 and record["policies"] == len(design.WINDOWS)+len(contrast.GUARDS)
    old, chosen, draws = read("selection"),read("guard-selection"),read("parameters")
    assert old["development_sha256"] == sha(results/"development.json")
    assert old["diagnostic"] == chosen["base"] == contrast.BASE
    assert chosen["guard_development_sha256"] == sha(results/"guard-development.json")
    assert draws["selection_sha256"] == chosen["first_selection_sha256"] == sha(results/"selection.json")
    assert record["public_lock"]["selection_sha256"] == draws["selection_sha256"]
    assert record["public_lock"]["guard_selection_sha256"] == sha(results/"guard-selection.json")
    assert read("neighborhood") == neighborhood.study()
    decision = read("adoption")
    assert decision == adoption.decide(results)
    assert record["adopted_rule"] == decision["rule"]
    assert record["fresh_centers"] == draws["unique_new_centers"] == sum(n for n,_ in design.PANELS.values())
    assert record["fresh_cases"] == record["fresh_centers"]*ledger.SLOTS
    assert draws["unique_centers_including_history"] == draws["historical_centers"]+draws["unique_new_centers"]
    assert draws["historical_centers"] == 569_968_576
    manifest = record["release_assets"]
    assert set(manifest) == set(archives.expected()) | {"SHA256SUMS"}
    sums = results/"SHA256SUMS"
    assert manifest["SHA256SUMS"] == archives.file_info(sums)
    assert sums.read_text().splitlines() == [manifest[n]["sha256"]+"  "+n for n in sorted(archives.expected())]
    assert {k:set(v) for k,v in record["uncompressed"].items()} == archives.expected()
    if assets:
        assert archives.inventory(assets) == {k:record[k] for k in ("release_assets","uncompressed")}
    dev = record["uncompressed"]["development.tar.zst"]
    calls = 0
    for p,(n,seed) in design.PANELS.items():
        history = read(p+"-development")
        for path,field,count,size in (("dev/"+p+".rows","rows_sha256","actionable_grade_changes",ledger.ROW.size),
                                      ("old/"+p+".queries","query_sha256","queries",ledger.QUERY.size)):
            assert dev[path] == dict(bytes=history[count]*size,sha256=history[field])
        assert history["queries"] == history["replayed"]
        assert history["comparison_calls"] == history["replayed"]*257
        assert (n,seed) == (draws["panels"][p]["centers"],draws["panels"][p]["seed"])
        report = read(p)
        calls += report["shared_physical_calls"]
        name = p+".tar.zst"
        files = record["uncompressed"][name]
        for ext,size in (("groups",ledger.GROUP.size*report["groups"]),("rows",score.DETAIL.size*report["negative_actions"])):
            assert files["first/"+p+"."+ext] == dict(bytes=size,sha256=report["stream_sha256"][ext])
        for stage in ("first","repeat"):
            assert record["measurement_runs"][stage][p]["streams_sha256"] == report["stream_sha256"]
        assert record["measurement_runs"]["first"][p]["workers"] != record["measurement_runs"]["repeat"][p]["workers"]
        assert report["shared_physical_calls"] == report["extra_comparison_calls"] + n*ledger.SLOTS*256
        assert report["negative_actions"] == sum(s["negative_actions"] for s in report["per_slot"])
        assert report["extra_comparison_calls"] == sum(s["distinct"] for s in report["per_slot"])
        audit,location = read(p+"-audit"),read(p+"-location")
        assert audit["archive_sha256"] == manifest[name]["sha256"]
        assert audit["report_sha256"] == location["report_sha256"] == sha(results/(p+".json"))
        assert audit["gates"] == report["gates"]
        assert audit["coordinate_changes"] == {k:v["all"]["changed"] for k,v in report["policies"].items()}
        callbacks,actions,port = read(p+"-callbacks"),read(p+"-changes"),read(p+"-portability")
        assert [x["group"] for x in callbacks["groups"]] == [0,n//design.GROUP-1]
        assert callbacks["cases"] == 2*design.GROUP*ledger.SLOTS
        assert callbacks["callback_calls"] == callbacks["cases"]*4*256
        assert actions["cases"] == report["policies"]["response"]["all"]["changed"] == port["response_changes"]["cases"]
        assert actions["selected_changes"] == report["policies"]["guarded"]["all"]["changed"]
        assert actions["callback_calls"] == actions["cases"]*5*256
        depth = read(p+"-depth")
        assert depth["score_sha256"] == audit["report_sha256"]
        assert depth["targets"] == report["policies"]["guarded"]["depth"]["targets"]
        assert depth["targets"] == sum(depth["first_failed_condition"].values())
        assert depth["verified_negative_rows"] == report["policies"]["negative"]["depth"]["strict"]["gained"]
        assert depth["repeated_calls"] == n*2*256+sum(report["per_slot"][s]["distinct"] for s in (30,31))
        assert depth["public_replay_calls"] == depth["targets"]*257
        offsets = read(p+"-offsets")
        assert offsets["depth_sha256"] == sha(results/(p+"-depth.json"))
        assert offsets["overall"]["cases"] == depth["first_failed_condition"]["different_255"]
        assert offsets["rechecked_calls"] == depth["public_replay_calls"]
        footprint = read(p+"-footprint")
        assert footprint["report_sha256"] == audit["report_sha256"]
        assert footprint["targets"] == location["primary_targets"]
        assert footprint["actionable_targets"] == location["actionable_primary_targets"]["cases"]
        assert footprint["matches_to_four_decimals"] <= footprint["actionable_targets"]
        assert location["comparison_calls"] == report["negative_actions"]*257
        assert location["replayed"] == report["negative_actions"]
        assert port["first_group"]["cases"] == (design.GROUP*ledger.SLOTS if p=="confirm-a" else 0)
    assert record["physical_calls_per_full_paired_pass"] == calls
    return len(record["source_sha256"]),len(record["result_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",type=Path)
    print(*verify(p.parse_args().archives))
