"""Verify the source chain, adoption record, per-case ledger and optional release downloads."""
import argparse
import json
from pathlib import Path

from experiments.background_crossing.verify import digest, verify as verify_parent
from experiments.measured_v import HERE, archives, design


def verify(assets=None):
    results = HERE / "results"
    record = json.loads((results / "run.json").read_text())
    assert list(verify_parent()) == record["parent_verified_files"]
    assert digest(HERE.parent / "background_crossing/results/run.json") == record["parent_run_sha256"]
    sources = {p.name for p in HERE.iterdir() if p.suffix in (".py", ".cpp", ".md", ".hpp") and p.is_file()}
    reports = {p.name for p in results.iterdir() if p.is_file() and p.name != "run.json"}
    for folder, names, key in ((HERE, sources, "source_sha256"), (results, reports, "result_sha256")):
        assert names == set(record[key])
        for name in names:
            assert digest(folder / name) == record[key][name], name

    manifest = record["release_assets"]
    assert set(manifest) == set(archives.expected()) | {"SHA256SUMS"}
    sums = results / "SHA256SUMS"
    assert archives.file_info(sums) == manifest["SHA256SUMS"]
    assert {n: h for h, n in (line.split() for line in sums.read_text().splitlines())} == {
        name: manifest[name]["sha256"] for name in archives.expected()}
    if assets:
        assert archives.inventory(assets) == {k: record[k] for k in ("release_assets", "uncompressed")}

    selection = json.loads((results / "selection.json").read_text())
    decision = json.loads((results / "adoption.json").read_text())
    assert decision["rule"] == record["adopted_rule"]
    for panel, (n, seed) in design.PANELS.items():
        score = json.loads((results / (panel + ".json")).read_text())
        assert score["diagnostic"] == selection["diagnostic"]
        assert score["selection_sha256"] == record["result_sha256"]["selection.json"]
        assert score["cases"] == n * len(design.CELLS) == record["panels"][panel]["cases"]
        assert score["gates"] == decision["panels"][panel]["gates"]
        for ext, sha in score["stream_sha256"].items():
            assert sha == record["uncompressed"][panel + ".tar.zst"]["first/" + panel + "." + ext]["sha256"]
            assert sha == record["measurement_runs"]["first"][panel]["streams_sha256"][ext]
            assert sha == record["measurement_runs"]["repeat"][panel]["streams_sha256"][ext]
    return len(sources), len(reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path)
    print(*verify(parser.parse_args().archives))
