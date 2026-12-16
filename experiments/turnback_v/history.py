"""Recreate published old parameters and extract the complete set of potentially changed grades."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.affine_finish.common import sha, write_json
from experiments.measured_v import HERE, design as previous
from experiments.plateau_finish.prepare import draw


def regenerate(out, panel):
    record = json.loads((HERE / "results/parameters.json").read_text())["panels"][panel]
    # The complete historical registry is built independently before either new draw.
    skips = {float.fromhex(item["center_hex"]) for item in record["skipped_duplicates"]}
    actual = draw(*previous.PANELS[panel], skips, out / (panel + ".params"))
    assert actual == record


def extract(out, panel):
    import numpy as np
    from experiments.measured_v.archives import archive

    receipt = json.loads((HERE / "results/run.json").read_text())
    name = panel + ".tar.zst"
    assert sha(out / name) == receipt["release_assets"][name]["sha256"]
    n, _ = previous.PANELS[panel]
    slots = len(previous.CELLS)
    prior = json.loads((HERE / "results" / (panel + ".json")).read_text())
    baseline = np.zeros((slots,4), dtype="i8")
    keys = out / (panel + ".queries")
    count = 0
    with archive(out / name) as tar, keys.open("wb") as target:
        for entry in tar:
            if entry.name != "first/" + panel + ".codes":
                continue
            fp = tar.extractfile(entry)
            h = hashlib.sha256()
            for first in range(0,n,32768):
                rows = min(n - first, 32768)
                buf = fp.read(rows * slots * 4)
                h.update(buf)
                w = np.frombuffer(buf,dtype="<u4").reshape(rows,slots)
                parent = (w >> 4) & 3
                old_v = (w >> 8) & 3
                for k in range(4):
                    baseline[:,k] += (parent == k).sum(axis=0)
                # The previous offer rejected exact coincidence, so flag bit 16 must be clear.
                # A tied outcome grade cannot change any tracked threshold.
                center, slot = np.nonzero(((w & (1 << 16)) == 0) & (parent != old_v))
                packed = ((center + first).astype("<u8") | (slot.astype("<u8") << 32)
                          | (parent[center,slot].astype("<u8") << 40) | (old_v[center,slot].astype("<u8") << 48))
                target.write(packed.tobytes())
                count += len(center)
            assert not fp.read(1)
            assert h.hexdigest() == prior["stream_sha256"]["codes"]
    assert count and (baseline.sum(axis=1) == n).all()
    for slot, z in enumerate(prior["per_slot"]):
        for j, k in enumerate(("coarse","strict","ultra"),1):
            assert z["hits"]["parent"][k] == int(baseline[slot,j:].sum())
    write_json(out/(panel+"-history.json"), dict(panel=panel, centers=n, cases=n*slots, queries=count,
               archive_sha256=receipt["release_assets"][name]["sha256"], codes_sha256=h.hexdigest(),
               query_sha256=sha(keys), parent_grades=baseline.tolist()))
    print(panel, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("regenerate","extract"))
    p.add_argument("out", type=Path)
    p.add_argument("panel", choices=tuple(previous.PANELS))
    a = p.parse_args()
    (regenerate if a.mode=="regenerate" else extract)(a.out, a.panel)
