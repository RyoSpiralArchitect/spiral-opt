"""Reproduce the first callback commitment mismatch and its byte-order correction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import struct

from experiments.affine_finish.common import write_json
from experiments.background_crossing import design
from experiments.background_crossing.reference import GROUP_BYTES, verify_case
from experiments.three_valleys.prepare import PARAM

PANEL = "confirm-b"
GROUP = 49_151
FIRST_DIGEST = "6b77a976bcfaeb660a50f4245c5f5e35c1f2d3951180db152610aaf30eda30ef"
ORIGINAL_COMMIT = "3cf2ef37d79ffd6d8d329deff32ebcf65d4391e7"


def center_digests(job):
    idx, raw = job
    current = hashlib.sha256(b"spiral-opt/background-crossing/center/v1\0" + raw)
    previous = current.copy()
    changed = []
    for slot in range(len(design.CELLS)):
        blob, row, guard, _ = verify_case(raw, idx, slot)
        offset = 11 + 257 * 16 + len(row) + len(guard)
        if row:
            offset += 6 * 3 * 8
        count = blob[offset]
        prefix, tail = blob[:offset + 1], blob[offset + 1:]
        assert len(tail) == 16 * count
        endpoints = list(struct.iter_unpack("<dd", tail))
        old_tail = b"".join(struct.pack(">dd", x, y) for x, y in endpoints)
        old_blob = prefix + old_tail
        previous.update(old_blob)
        current.update(blob)
        if old_blob != blob:
            assert list(struct.iter_unpack(">dd", old_tail)) == endpoints
            changed.append(dict(center=idx, slot=slot, identical_prefix_bytes=len(prefix),
                                different_bytes=sum(a != b for a, b in zip(old_tail, tail)),
                                additional_endpoints=endpoints, callback_before_sha256=hashlib.sha256(old_blob).hexdigest(),
                                native_and_corrected_sha256=hashlib.sha256(blob).hexdigest()))
    return previous.digest(), current.digest(), changed


def reproduce(folder, params, out, workers):
    first = GROUP * design.GROUP
    tag = b"spiral-opt/background-crossing/group/v1\0confirm-b\0" + struct.pack("<Q", first)
    old = hashlib.sha256(tag)
    corrected = old.copy()
    changed = []
    with params.open("rb") as stream:
        stream.seek(first * PARAM.size)
        jobs = [(first+i, stream.read(PARAM.size)) for i in range(design.GROUP)]
    with ProcessPoolExecutor(workers) as pool:
        for a, b, cases in pool.map(center_digests, jobs, chunksize=4):
            old.update(a)
            corrected.update(b)
            changed.extend(cases)
    with (folder / (PANEL + ".groups")).open("rb") as src:
        src.seek(GROUP * GROUP_BYTES)
        expected = src.read(32)
    assert FIRST_DIGEST == old.hexdigest() != expected.hex()
    assert corrected.digest() == expected
    assert [(c["center"], c["slot"]) for c in changed] == [(12_582_766, 20), (12_582_766, 23)]
    write_json(out, dict(first_check="failed", original_scoring_commit=ORIGINAL_COMMIT,
                         panel=PANEL, group=GROUP, checked_cases=len(jobs)*len(design.CELLS),
                         first_callback_digest=old.hexdigest(), native_digest=expected.hex(),
                         corrected_callback_digest=corrected.hexdigest(), cases_with_different_bytes=changed,
                         correction="Encode separately measured diagnostic (x, y) pairs in the native little-endian binary64 format. "
                                    "The common paid observations keep their original big-endian format.",
                         measured_values_changed=0, optimizer_coordinates_changed=0,
                         score_or_adoption_changed=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("streams", type=Path)
    parser.add_argument("params", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", default=3, type=int)
    args = parser.parse_args()
    reproduce(args.streams, args.params, args.out, args.workers)
