"""All qualifying cases, including grade ties. Each feature row has 120 bytes."""
import struct
from experiments.outer_v import FEATURES

KEY = struct.Struct("<IBBB")
ROW = struct.Struct("<IBBBB14d")
TURNS = ("tie","flip","same")
LEVELS = (("coarse",1),("strict",2),("ultra",3))


def encode(key,f,pg,vg):
    return ROW.pack(*key,TURNS.index(f["turn"]),*(f[k] for k in FEATURES),pg,vg)


def dtype():
    import numpy as np
    return np.dtype([("center","<u4"),("slot","u1"),("parent","u1"),("vertex","u1"),("turn","u1"),
                     *((k,"<f8") for k in (*FEATURES,"parent_gap","vertex_gap"))])


def grade(gap):
    return sum(gap<=t for t in (.01,.001,1e-8))
