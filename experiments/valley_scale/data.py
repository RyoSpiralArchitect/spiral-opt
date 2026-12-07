"""Case-level formats shared by development, held-out scoring and callback verification."""
import struct
import numpy as np

ROW = struct.Struct("<IBBBB12d")
DTYPE = np.dtype([("center","<u4"),("slot","u1"),("code","u1"),("flags","u1"),("pad","u1"),("data","<f8",12)])
GROUP = 64


def rows(path, slots):
    assert path.stat().st_size % ROW.size == 0 and DTYPE.itemsize == ROW.size
    a = np.fromfile(path, dtype=DTYPE)
    key = a["center"].astype("u8")*slots + a["slot"]
    assert np.all(np.diff(key.astype("i8")) > 0) and np.all(a["slot"] < slots)
    assert np.all(a["pad"] == 0) and np.all(a["code"] & 240 == 112) and np.all(a["flags"] & 3 == 2)
    assert np.isfinite(a["data"]).all()
    return a


def picks(rule, a, calibration):
    if rule.kind == "parent":
        return np.zeros(len(a), dtype=bool)
    return rule.accepts(a["data"][:,:6].T, calibration)
