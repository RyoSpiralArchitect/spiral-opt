"""Decode one little-endian outcome word per paired case."""
from pathlib import Path
import numpy as np
from experiments.measured_v import design

SLOTS = len(design.CELLS)
GROUP = np.dtype([("digest","u1",32),("old_distinct","<u4"),("old_extra","<u4"),("probe_extra","<u4")])
CHALLENGE = np.dtype([("center","<u4"),("slot","u1"),("parent","u1"),("vertex","u1"),("pad","u1"),("word","<u4")])
GRADES = ("prefix254", "natural255", "parent", "probe", "old_v", "half", "full", "anchor")
LEVELS = (("coarse",1), ("strict",2), ("ultra",3))


def slots():
    pop = {"primary": design.PRIMARY}
    for i, name in enumerate(design.REGIMES):
        pop[name] = tuple(j for j,(t,f,w,v) in enumerate(design.CELLS) if t==1 and f==0 and v==i)
    return pop


def decode(words):
    a = {name: ((words >> (2*i)) & 3).astype("u1") for i,name in enumerate(GRADES)}
    flags = (words>>16) & 127
    a["flags"] = (flags | (((flags & (32|8))!=0).astype("u4")<<7)).astype("u1")
    a["distance"] = ((words>>23)&3).astype("u1")
    a["balance"] = ((words>>25)&3).astype("u1")
    a["window"] = ((words>>27)&7).astype("u1")
    a["half_ok"] = (words & (1<<30))!=0
    a["full_ok"] = (words & (1<<31))!=0
    a["return"] = np.maximum(a["probe"], a["natural255"])
    return a


def choose(a, idx):
    if not idx:
        no = np.zeros_like(a["parent"],dtype=bool)
        return a["parent"],no,no
    s,d,b,cap,act = design.RULES[idx]
    use = ((a["flags"] & (1<<s))!=0) & (a["distance"]>=d) & (a["balance"]>=b)
    action = design.ACTIONS[act]
    correct = use & (a["window"]<=cap) & a[action+"_ok"] if act else np.zeros_like(use)
    outcome = np.where(correct,a[action],np.where(use,a["return"],a["parent"]))
    return outcome,use,correct


def codes(path):
    size=path.stat().st_size
    n,rest=divmod(size,4*SLOTS)
    assert n and not rest and n%design.GROUP==0
    return np.memmap(path,mode="r",dtype="<u4",shape=(n,SLOTS))


def histogram(path, challenge=False):
    if challenge:
        a=np.fromfile(path,dtype=CHALLENGE)
        assert len(a) and (a["pad"]==0).all()
        assert ((a["word"]>>4)&3==a["parent"]).all() and ((a["word"]>>8)&3==a["vertex"]).all()
    else:
        a=codes(path)
    keys=[]; weights=[]; cells=[]
    for slot in range(SLOTS):
        word=a["word"][a["slot"]==slot] if challenge else a[:,slot]
        k,w=np.unique(word,return_counts=True)
        keys.append(k); weights.append(w); cells.append(np.full(len(w),slot,dtype="u1"))
    return decode(np.concatenate(keys)),np.concatenate(weights).astype("i8"),np.concatenate(cells)
