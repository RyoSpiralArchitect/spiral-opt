"""Array layout and input checks shared by the experiment analysis."""
import json
from pathlib import Path
import numpy as np
from experiments.affine_finish.common import sha
from experiments.long_slope.design import ROW

DTYPE = np.dtype([("center", "<u4"), ("cell", "u1"), ("code", "u1"), ("side", "i1"), ("reserved", "u1"),
                  ("ratio", "<f8"), ("long", "<f8"), ("short", "<f8")])
PARENT_RESULTS = Path(__file__).resolve().parents[1] / "inner_band" / "results"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    assert DTYPE.itemsize == ROW.size and path.stat().st_size % ROW.size == 0
    data = np.fromfile(path, dtype=DTYPE)
    keys = data["center"].astype(np.int64) * 6 + data["cell"]
    assert np.all(keys[1:] > keys[:-1]) and np.all(data["cell"] < 6)
    assert np.all(np.abs(data["side"]) == 1) and not data["reserved"].any()
    assert np.isfinite(data["ratio"]).all() and np.all(data["ratio"] != 0.)
    assert np.all(data["long"] >= 4.) and np.all(data["long"] > data["short"])
    assert np.all((data["code"] & 240) == 112)
    return data


def check_development(folder, panel):
    receipt = read(PARENT_RESULTS / (panel + "-evidence.json"))
    previous = read(PARENT_RESULTS / (panel + ".json"))
    for suffix, expected in ((".bin",receipt["raw_sha256"]), (".params",receipt["parameters_sha256"]),
                             (".combined",previous["combined_sha256"])):
        assert sha(folder / (panel + suffix)) == expected, (panel, suffix)
    n = receipt["centers"]
    combined = np.memmap(folder/(panel+".combined"), dtype="u1", mode="r", shape=(n//64,1024))
    exterior = np.memmap(folder/(panel+".ext"), dtype="u1", mode="r", shape=(n//64,48))
    assert np.array_equal(exterior, combined[:,896:944])
    a = rows(folder/(panel+".slopes"))
    p = a["center"].astype(np.int64) % 64 * 6 + a["cell"]
    g = a["center"] // 64
    assert np.array_equal(combined[g,p], a["code"])
    assert not np.any((exterior[g,p//8] >> (p%8)) & 1)
    strict_linear = (a["cell"]//2 == 0) & ((a["code"] & 3) < 2) & (((a["code"] >> 2) & 3) == 2)
    residual = previous["groups"]["linear_well"]["strict"]["policies"]["exterior_window"]["still_missed"]
    assert int(np.count_nonzero(strict_linear)) == residual
    return a, residual
