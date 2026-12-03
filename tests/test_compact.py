import sys,math,json,struct,dataclasses
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import spiral_opt as s

F=lambda x:math.sin(2*x)+.5*math.cos(5*x)+.05*(x-2)**2

def stable(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)

@pytest.mark.parametrize('polisher', ['lbfgsb','contract_both','contract_secant','contract_fixed'])
@pytest.mark.parametrize('budget',[64,128,256,512,1024])
@pytest.mark.parametrize('seed',[0,3])
def test_three_way_full_parity(polisher,budget,seed):
    kw=dict(polisher=polisher,max_requests=budget,seed=seed,reuse='tail',
            deterministic=True,objective_revision='f1',trace=True,requested_gap=1e-6)
    a=s.minimize_tail_reuse_1d(F,**kw)
    b=s.minimize_terminal_reuse_1d(F,session_reuse=True,**kw)
    c=s.minimize_compact_terminal_1d(F,session_reuse=True,**kw)
    assert stable(a['logical_result'])==stable(b['logical_result'])==stable(c['logical_result'])
    assert a['accounting']==b['accounting']==c['accounting']
    assert a['tail_sessions']==b['tail_sessions']==c['tail_sessions']
    assert b['oracle_trace']==c['oracle_trace']
    for field in ('executed_solver_calls','replayed_sessions','replayed_requests','logical_njev','executed_njev','reused_njev'):
        assert b['session_accounting'][field]==c['session_accounting'][field]
    assert c['session_accounting']['fixed_scope_builds']==1
    assert c['global_certified'] is False and c['quality']['status']=='unverified'

@pytest.mark.parametrize('trace',[False,True])
@pytest.mark.parametrize('enabled',[False,True])
@pytest.mark.parametrize('polisher',['lbfgsb','contract_both','contract_secant'])
def test_actual_solver_call_count(monkeypatch,trace,enabled,polisher):
    calls=[];orig=s._integrated_polish
    def track(*args,**kw):
        calls.append(args[1]);return orig(*args,**kw)
    monkeypatch.setattr(s,'_integrated_polish',track)
    out=s.minimize_compact_terminal_1d(F,session_reuse=enabled,polisher=polisher,max_requests=512,
        reuse='tail',deterministic=True,objective_revision='x',trace=trace)
    assert len(calls)==out['session_accounting']['executed_solver_calls']
    assert len(calls)==(2 if enabled else 4)


def setup():
    o=s.ExactTailOracle(lambda x:7.,mode='tail',deterministic=True,objective_revision='v1',max_requests=128,record_trace=True)
    st=s._proposal_create(o,0,128);st.ticket=16
    o.bind_phase(lambda:st.ev.phase)
    u=s.UnitMap1D((-16.,16.),False,2.,7.);c=s.LocalContract1D()
    m=s._CompactTerminalSessionReuse(enabled=True,oracle=o)
    m.bind(st,'contract_secant',u,c,1e-6)
    return st,o,m,u,c

def perform(st,o,m,n=1):
    o.begin_tail_session(n)
    try:m.execute(st,'reserve_fallback',tail_number=n)
    finally:o.end_tail_session()


def test_fixed_scope_is_owned_and_single_bind():
    st,o,m,u,c=setup()
    assert m.scope.units is not u and m.scope.contract is not c and m.scope.cfg is not st.cfg
    assert m.scope.units==u and m.scope.contract==c
    with pytest.raises(dataclasses.FrozenInstanceError):m.scope.kind='x'
    with pytest.raises(RuntimeError):m.bind(st,'contract_secant',u,c,1e-6)

@pytest.mark.parametrize('change',['kind','scale','offset','gtol','floor','step','gap','fd','revision','bounds'])
def test_new_scope_for_configuration_change(change):
    st,o,m,u,c=setup();perform(st,o,m)
    digest=m.scope.digest
    kind='contract_secant';gap=1e-6
    if change=='kind':kind='contract_both'
    elif change=='scale':u=dataclasses.replace(u,value_scale=5.)
    elif change=='offset':u=dataclasses.replace(u,offset=6.)
    elif change=='gtol':c=dataclasses.replace(c,gradient_tolerance=1e-8)
    elif change=='floor':c=dataclasses.replace(c,curvature_floor=.02)
    elif change=='step':c=dataclasses.replace(c,step_radius=2.)
    elif change=='gap':gap=1e-7
    elif change=='fd':st.ev.fd_relative=2e-5
    elif change=='revision':o._revision='v2'
    elif change=='bounds':u=s.UnitMap1D((-15.,16.))
    new=s._CompactTerminalSessionReuse(enabled=True,oracle=o)
    new.bind(st,kind,u,c,gap)
    assert new.scope.digest!=digest
    assert new.entry is None and new.replays==0

@pytest.mark.parametrize('changed',['cap','x','f'])
def test_dynamic_key_exact(changed):
    st,o,m,u,c=setup();k=m.key(st)
    if changed=='cap':st.ticket+=1
    elif changed=='x':st.ev.best_x=math.nextafter(st.ev.best_x,1.)
    else:st.ev.best_f=math.nextafter(st.ev.best_f,0.)
    assert m.key(st)!=k


def test_signed_zero_dynamic_key():
    st,o,m,u,c=setup();st.ev.best_x=0.;a=m.key(st);st.ev.best_x=-0.;assert m.key(st)!=a
    st.ev.best_f=0.;a=m.key(st);st.ev.best_f=-0.;assert m.key(st)!=a


def test_missing_raw_cache_computes_instead():
    st,o,m,u,c=setup();perform(st,o,m);o.clear();before=o.n_evaluations
    perform(st,o,m,2)
    assert m.replays==0 and m.solver_calls==2 and o.n_evaluations>before


def test_corrupt_raw_cache_rejects_before_mutating():
    st,o,m,u,c=setup();perform(st,o,m)
    k=next(iter(o._cache));v,*rest=o._cache[k];o._cache[k]=(v+1,*rest)
    n,q,h=st.ev.nfev,o.n_requests,st.ev.query_hash.hexdigest()
    o.begin_tail_session(2)
    with pytest.raises(RuntimeError,match='corrupted'):
        m.execute(st,'reserve_fallback',tail_number=2)
    o.end_tail_session()
    assert (st.ev.nfev,o.n_requests,st.ev.query_hash.hexdigest())==(n,q,h)


def test_preflight_insufficient_remaining_no_mutation():
    st,o,m,u,c=setup();perform(st,o,m);o.begin_tail_session(2)
    before=(o.n_requests,st.ev.nfev)
    o.max_requests=o.n_requests+1
    assert not m._preflight(st,m.entry)
    assert (o.n_requests,st.ev.nfev)==before
    o.end_tail_session()


def test_no_solver_or_deepcopy_on_hit(monkeypatch):
    st,o,m,u,c=setup();perform(st,o,m)
    before=o.n_evaluations
    def fail(*args,**kw):raise AssertionError('forbidden expensive work')
    monkeypatch.setattr(s,'_integrated_polish',fail)
    monkeypatch.setattr(s.copy,'deepcopy',fail)
    perform(st,o,m,2);m.finish_reports(st)
    assert m.replays==1 and o.n_evaluations==before
    assert st.sessions[-1]=={**st.sessions[-1]}


def test_result_trees_are_not_aliased():
    r=s.minimize_compact_terminal_1d(F,max_requests=512,polisher='contract_secant',reuse='tail',
      session_reuse=True,deterministic=True,objective_revision='v',trace=True)
    sessions=r['logical_result']['polish_sessions']
    assert r['session_accounting']['replayed_sessions']==2
    old=stable(sessions[1]);other=stable(sessions[3])
    sessions[2]['local_trace'].append({'mutation':True})
    sessions[2]['quality']['status']='edited'
    assert stable(sessions[1])==old and stable(sessions[3])==other

@pytest.mark.parametrize('fun',[lambda x:7.,lambda x:x,lambda x:-x,lambda x:1e-8*(x-.3)**2,lambda x:(x-15.999)**2])
def test_edge_paths(fun):
    kw=dict(max_requests=256,polisher='contract_secant',reuse='tail',deterministic=True,objective_revision='edge',trace=True)
    a=s.minimize_terminal_reuse_1d(fun,session_reuse=True,**kw)
    b=s.minimize_compact_terminal_1d(fun,session_reuse=True,**kw)
    assert stable(a['logical_result'])==stable(b['logical_result'])
    assert a['oracle_trace']==b['oracle_trace']

@pytest.mark.parametrize('scale',[1e-8,1.,1e8])
@pytest.mark.parametrize('polisher',['lbfgsb','contract_both','contract_secant'])
def test_scale_and_bounds_parity(scale,polisher):
    f=lambda x:.5*(x-.7)**2+100*(x-.7)**4
    kw=dict(max_requests=256,bounds=(-2.,3.),polisher=polisher,reuse='tail',deterministic=True,objective_revision='q',trace=True,polish_scale_multiplier=scale)
    a=s.minimize_terminal_reuse_1d(f,session_reuse=True,**kw)
    b=s.minimize_compact_terminal_1d(f,session_reuse=True,**kw)
    assert stable(a['logical_result'])==stable(b['logical_result'])
    assert a['accounting']==b['accounting']

@pytest.mark.parametrize('bad',[None,1,0,'yes'])
def test_bad_bool(bad):
    with pytest.raises(TypeError):s.minimize_compact_terminal_1d(F,session_reuse=bad)

@pytest.mark.parametrize('mode',['off','session'])
def test_wrong_scope(mode):
    with pytest.raises(ValueError):s.minimize_compact_terminal_1d(F,reuse=mode,session_reuse=True,deterministic=True,objective_revision='v')


def test_capsule_hash_bytes_are_original_transcript():
    st,o,m,u,c=setup();perform(st,o,m)
    q=m.entry.rows
    assert m.entry.query_bytes==b''.join(struct.pack('<dd',x,f) for x,f,_ in q)


def test_source_old_api_byte_preservation():
    old=(ROOT/'baseline_v017/spiral_opt.py').read_text()
    new=(ROOT/'spiral_opt.py').read_text()
    prefix=old[:old.index('\ndef _cli():')]
    assert new.startswith(prefix)
