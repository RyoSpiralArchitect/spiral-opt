"""Binary layouts and sufficient counts for the final-choice comparison."""
import numpy as np
from experiments.flank_reopen import design

ROW=np.dtype([("center","<u4"),("slot","u1"),("code","u1"),("status","u1"),("pad","u1"),("bits","<u4")])
GEOM=np.dtype([("center","<u4"),("slot","u1"),("code","u1"),("status","u1"),("pad","u1"),("spans","<f8",6)])
METRICS=("distinct","parent_strict","parent_coarse","curvature_residual_strict","curvature_residual_coarse",
         "previous_saved_strict","previous_saved_coarse","closed","old_eligible","parent_v")
GROUP=np.dtype([("digest","u1",32),("totals","<u2",(len(design.CELLS),len(METRICS)))])


def read_rows(path):
    assert path.stat().st_size % ROW.itemsize == 0
    rows=np.fromfile(path,dtype=ROW)
    if len(rows):
        key=rows["center"].astype("i8")*len(design.CELLS)+rows["slot"]
        assert (np.diff(key)>0).all()
        assert np.isin(rows["status"],design.STATUSES).all() and np.all(rows["slot"]<len(design.CELLS))
        assert np.all(rows["pad"]==0) and np.all((rows["code"]&240)==112)
        assert np.all(rows["bits"]&1) and np.all(rows["bits"]<1<<19)
        assert np.all((rows["code"]&3)<3) and np.all(((rows["code"]>>2)&3)<3)
    return rows


def histogram(rows):
    masks,idx=np.unique(rows["bits"],return_inverse=True)
    native=rows["code"]&3
    vertex=(rows["code"]>>2)&3
    key=(((idx*5+rows["status"])*len(design.CELLS)+rows["slot"])*3+native)*3+vertex
    shape=(len(masks),5,len(design.CELLS),3,3)
    hist=np.bincount(key,minlength=int(np.prod(shape))).reshape(shape)
    return masks,hist


def policy_counts(rule,masks,hist):
    selected=np.isin(np.arange(5),rule.statuses)[None,:] & ((masks[:,None] & (1<<rule.bit))!=0)
    m=hist[selected].sum(axis=0)
    return dict(offers=m.sum(axis=(1,2)), strict_saved=m[:,:2,2].sum(axis=1),
                strict_lost=m[:,2,:2].sum(axis=1),coarse_saved=m[:,0,1:].sum(axis=1),coarse_lost=m[:,1:,0].sum(axis=1))


def choose(rule,rows):
    return np.isin(rows["status"],rule.statuses) & ((rows["bits"]&(1<<rule.bit))!=0)
