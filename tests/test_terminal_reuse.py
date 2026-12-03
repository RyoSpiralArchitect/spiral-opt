import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import math, sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import spiral_opt as s
sp=importlib.util.spec_from_file_location('baseline016session',ROOT/'baseline/spiral_opt_v016.py')
old=importlib.util.module_from_spec(sp);sys.modules[sp.name]=old;sp.loader.exec_module(old)

F=lambda x:math.sin(2*x)+.5*math.cos(5*x)+.05*(x-2)**2

def stable(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))

@pytest.mark.parametrize('polisher',['lbfgsb','contract_both','contract_secant'])
@pytest.mark.parametrize('budget',[128,256,512,1024])
@pytest.mark.parametrize('seed',[0,3])
def test_full_trace_parity(polisher,budget,seed):
    kw=dict(polisher=polisher,max_requests=budget,seed=seed,reuse='tail',deterministic=True,objective_revision='f1',trace=True,requested_gap=1e-6)
    a=old.minimize_tail_reuse_1d(F,**kw)
    b=s.minimize_terminal_reuse_1d(F,session_reuse=True,**kw)
    assert stable(a['logical_result'])==stable(b['logical_result'])
    assert a['accounting']==b['accounting']
    assert a['tail_sessions']==b['tail_sessions']
    assert a['nfev']==b['nfev']
    assert b['quality']['status']=='unverified' and b['global_certified'] is False
    sa=b['session_accounting']
    assert sa['executed_solver_calls']+sa['replayed_sessions']==4
    assert sa['executed_njev']+sa['reused_njev']==sa['logical_njev']
    assert sa['replayed_sessions']<=2
    assert sum(bool(r.get('session_replayed')) for r in b['oracle_trace'])==sa['replayed_requests']
    for q0,q1 in zip(a['oracle_trace'],b['oracle_trace']):
        assert all(q1[k]==v for k,v in q0.items())

@pytest.mark.parametrize('enabled',[False,True])
@pytest.mark.parametrize('polisher',['lbfgsb','contract_both','contract_secant'])
def test_count_actual_solver_dispatches(monkeypatch,enabled,polisher):
    count=[];orig=s._integrated_polish
    def tracked(*args,**kwargs):count.append(args[1]);return orig(*args,**kwargs)
    monkeypatch.setattr(s,'_integrated_polish',tracked)
    r=s.minimize_terminal_reuse_1d(F,polisher=polisher,max_requests=512,reuse='tail',session_reuse=enabled,deterministic=True,objective_revision='v')
    assert len(count)==r['session_accounting']['executed_solver_calls']
    assert len(count)==(2 if enabled else 4)

@pytest.mark.parametrize('mode',['off','session'])
def test_require_tail_scope(mode):
    with pytest.raises(ValueError):
        s.minimize_terminal_reuse_1d(F,reuse=mode,session_reuse=True,deterministic=True,objective_revision='v')

@pytest.mark.parametrize('bad',[None,0,1,'yes'])
def test_reject_nonbool(bad):
    with pytest.raises(TypeError):s.minimize_terminal_reuse_1d(F,session_reuse=bad)

@pytest.mark.parametrize('mode',['off','session','tail'])
def test_disabled_exact_old(mode):
    kw=dict(max_requests=128,reuse=mode,deterministic=True,objective_revision='v',trace=True)
    a=old.minimize_tail_reuse_1d(F,**kw);b=s.minimize_terminal_reuse_1d(F,**kw)
    for k in a:
        if k!='version':assert a[k]==b[k]
    assert b['session_accounting']['replayed_sessions']==0


def setup_manager():
    oracle=s.ExactTailOracle(lambda x:7.,mode='tail',deterministic=True,objective_revision='v1',max_requests=128,record_trace=True)
    state=s._proposal_create(oracle,0,128)
    oracle.bind_phase(lambda:state.ev.phase)
    state.ticket=16
    mgr=s._TerminalSessionReuse(enabled=True,oracle=oracle)
    return state,oracle,mgr,s.UnitMap1D((-16.,16.),False,2.,7.),s.LocalContract1D()

def perform(state,oracle,mgr,u,c,n=1):
    oracle.begin_tail_session(n)
    try:mgr.execute(state,'reserve_fallback','contract_secant',u,c,1e-6,tail_number=n)
    finally:oracle.end_tail_session()

@pytest.mark.parametrize('change', ['kind','cap','x','f','scale','offset','bounds','gtol','floor','step','gap','fd','revision'])
def test_key_covers_contract(change):
    st,o,m,u,c=setup_manager();k=m.key(st,'contract_secant',u,c,1e-6)
    kind='contract_secant';gap=1e-6
    if change=='kind':kind='contract_both'
    elif change=='cap':st.ticket-=1
    elif change=='x':st.ev.best_x=math.nextafter(st.ev.best_x,1.)
    elif change=='f':st.ev.best_f=math.nextafter(st.ev.best_f,0.)
    elif change=='scale':u=replace(u,value_scale=4.)
    elif change=='offset':u=replace(u,offset=8.)
    elif change=='bounds':u=s.UnitMap1D((-15.,16.))
    elif change=='gtol':c=replace(c,gradient_tolerance=1e-7)
    elif change=='floor':c=replace(c,curvature_floor=2e-3)
    elif change=='step':c=replace(c,step_radius=2.)
    elif change=='gap':gap=1e-7
    elif change=='fd':st.ev.fd_relative=2e-5
    elif change=='revision':o._revision='v2' # test-only immutable revision mutation
    assert k!=m.key(st,kind,u,c,gap)


def test_signed_zero_identity():
    assert s._terminal_exact(0.)!=s._terminal_exact(-0.)
    assert s._terminal_exact(1.)!=s._terminal_exact(math.nextafter(1.,2.))

@pytest.mark.parametrize('field,value',[('native_success',False),('calls',16),('calls',0),('verification_calls',1),('end_best_x',.1),('after_f',6.)])
def test_ineligible_not_memoized(field,value):
    rec=dict(native_success=True,calls=3,cap=16,verification_calls=0,start_x=0.,end_best_x=0.,before_f=7.,after_f=7.)
    rec[field]=value
    yes,_=s._TerminalSessionReuse.eligibility(rec,[[0.,7.,'p']]*3)
    assert not yes

@pytest.mark.parametrize('invalidation',['clear','corrupt','changed_settings'])
def test_preflight_falls_back_without_partial_replay(invalidation):
    st,o,m,u,c=setup_manager();perform(st,o,m,u,c)
    assert len(m.entries)==1
    if invalidation=='clear':o.clear()
    elif invalidation=='corrupt':
        key=next(iter(o._cache));v,*rest=o._cache[key];o._cache[key]=(v+1,*rest)
        # A corrupt raw-value cache cannot be silently trusted by session replay.
        assert all(not m._preflight(st,entry) for entry in m.entries.values())
        return
    else:c=replace(c,gradient_tolerance=1e-7)
    perform(st,o,m,u,c,2)
    assert m.replays==0 and m.solver_calls==2


def test_cache_is_run_local():
    a,oa,ma,u,c=setup_manager();perform(a,oa,ma,u,c)
    b,ob,mb,ub,cb=setup_manager();perform(b,ob,mb,ub,cb)
    assert ma.replays==mb.replays==0
    assert oa.n_evaluations==ob.n_evaluations

@pytest.mark.parametrize('fun',[lambda x:7.,lambda x:x,lambda x:-x,lambda x:1e-8*(x-.3)**2])
def test_constant_boundary_scale(fun):
    kw=dict(max_requests=128,polisher='contract_secant',reuse='tail',deterministic=True,objective_revision='edge',trace=True)
    a=old.minimize_tail_reuse_1d(fun,**kw);b=s.minimize_terminal_reuse_1d(fun,session_reuse=True,**kw)
    assert stable(a['logical_result'])==stable(b['logical_result'])
    assert a['nfev']==b['nfev']

@pytest.mark.parametrize('scale',[1e-8,1.,1e8])
def test_local_representation_parity(scale):
    f=lambda x:.5*(x-.7)**2+100*(x-.7)**4
    kw=dict(max_requests=256,polisher='contract_secant',reuse='tail',deterministic=True,objective_revision='quartic',trace=True,polish_scale_multiplier=scale)
    a=old.minimize_tail_reuse_1d(f,**kw);b=s.minimize_terminal_reuse_1d(f,session_reuse=True,**kw)
    assert stable(a['logical_result'])==stable(b['logical_result'])


def test_cached_trace_includes_no_new_solver_gradient_computation(monkeypatch):
    st,o,m,u,c=setup_manager();perform(st,o,m,u,c)
    n=o.n_evaluations
    def forbid(*a,**kw):raise AssertionError('solver called on replay')
    monkeypatch.setattr(s,'_integrated_polish',forbid)
    perform(st,o,m,u,c,2)
    assert m.replays==1 and o.n_evaluations==n
    assert st.sessions[-1]['native_success'] is True
    assert st.sessions[-1]['quality']['status']=='unverified'
