"""Layouts for paid comparisons and reusable integer threshold bins."""
import struct

RAW = struct.Struct("<IBBBB7d")
NAMES = ("distance","error","local","raw","scaled")
LEVELS = (("coarse",1),("strict",2),("ultra",3))


def dtype():
    import numpy as np
    return np.dtype([("center","<u4"),("slot","u1"),("parent","u1"),("vertex","u1"),("improved","u1"),
                     *((name,"<f8") for name in (*NAMES,"parent_gap","vertex_gap"))])


def group(slots):
    return struct.Struct("<32s"+"H"*(slots*8))


def encode(i,s,pc,vc,obs,pg,vg):
    return RAW.pack(i,s,pc,vc,obs["improved"],*(obs[k] for k in NAMES),pg,vg)


def grade(gap):
    return sum(gap<=q for q in (.01,.001,1e-8))
