"""Verify the study receipt and the released, compressed decision streams."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

from experiments.valley_scale.verify import digest, verify as verify_parent

HERE = Path(__file__).resolve().parent


def contents(path):
    out = {}
    with subprocess.Popen(["zstd", "-qdc", path], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if (not member.isfile() or len(parts) != 2 or parts[0] not in {"first", "dev"}
                        or member.name != "/".join(parts) or member.name in out):
                    raise ValueError(f"unexpected archive member {member.name!r}")
                with archive.extractfile(member) as stream:
                    out[member.name] = dict(bytes=member.size,
                                            sha256=hashlib.file_digest(stream, "sha256").hexdigest())
        while proc.stdout.read(1 << 20):
            pass
        if proc.wait() != 0:
            raise ValueError(f"decompression failed for {path.name}")
    return out


def verify(archives=None):
    result = HERE / "results"
    receipt = json.loads((result / "run.json").read_text())
    parent = HERE.parent / "valley_scale" / "results" / "run.json"
    assert digest(parent) == receipt["parent_run_sha256"]
    previous_sources, previous_results = verify_parent()
    assert [previous_sources, previous_results] == receipt["parent_verified_files"]
    sources = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix in {".py", ".cpp", ".md"}}
    assert set(receipt["source_sha256"]) == sources
    for name, sha in receipt["source_sha256"].items():
        assert digest(HERE / name) == sha, name
    for name, sha in receipt["result_sha256"].items():
        assert digest(result / name) == sha, name
    assert set(receipt["result_sha256"]) == {p.name for p in result.iterdir() if p.is_file() and p.name != "run.json"}
    assets = receipt["release_assets"]
    assert set(assets) == {"development.tar.zst", "confirm-a.tar.zst", "confirm-b.tar.zst", "SHA256SUMS"}
    sums_path = result / "SHA256SUMS"
    assert assets["SHA256SUMS"] == dict(bytes=sums_path.stat().st_size, sha256=digest(sums_path))
    sums = {name: sha for sha, name in (line.split() for line in sums_path.read_text().splitlines())}
    assert sums == {name: m["sha256"] for name, m in assets.items() if name.endswith(".zst")}
    if archives:
        for name, meta in assets.items():
            path = archives / name
            assert path.stat().st_size == meta["bytes"] and digest(path) == meta["sha256"], name
            if name.endswith(".zst"):
                assert contents(path) == receipt["uncompressed"][name], name
    return len(receipt["source_sha256"]), len(receipt["result_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path)
    print(*verify(p.parse_args().archives))
