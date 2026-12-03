import importlib.util
from pathlib import Path
import math
import struct
import sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import spiral_opt as s
spec=importlib.util.spec_from_file_location('baseline016',ROOT/'baseline/spiral_opt_v016.py')
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)

def make(fun=lambda x:x*x,mode='tail',**kw):
    return s.ExactTailOracle(fun,mode=mode,deterministic=True,objective_revision='test-v1',**kw)

def test_exact_signed_zero_and_neighbors():
    calls=[]
    def f(x):calls.append(x);return math.copysign(1.,x)
    o=make(f);o.begin_tail_session(1)
    assert o(0.)==1. and o(-0.)==-1.
    assert o(0.)==1. and o(-0.)==-1.
    o(math.nextafter(0.,1.));o(math.nextafter(0.,1.))
    assert len(calls)==3 and o.n_hits==3
    assert len(o._cache)==3

@pytest.mark.parametrize('mode,expected', [('off',6),('session',4),('tail',3)])
def test_scope(mode,expected):
    o=make(mode=mode)
    o(1.);o.begin_tail_session(1);o(1.);o(1.);o.end_tail_session()
    o.begin_tail_session(2);o(1.);o(1.);o.end_tail_session();o(1.)
    assert o.n_evaluations==expected
    assert o.n_requests==6==o.n_evaluations+o.n_hits

@pytest.mark.parametrize('mode',s.TAIL_REUSE_MODES)
def test_no_cross_objective_or_run_reuse(mode):
    a=make(lambda x:x+1,mode);b=make(lambda x:x+9,mode)
    a.begin_tail_session(1);b.begin_tail_session(1)
    assert a(2)==3 and b(2)==11 and a.n_evaluations==b.n_evaluations==1

@pytest.mark.parametrize('bad',[None,'',0])
def test_revision_required(bad):
    with pytest.raises((ValueError,TypeError)):
        s.ExactTailOracle(lambda x:x,mode='tail',deterministic=True,objective_revision=bad)

def test_deterministic_required():
    with pytest.raises(ValueError):s.ExactTailOracle(lambda x:x,mode='tail',objective_revision='v1')

def test_readonly_revision():
    o=make()
    with pytest.raises(AttributeError):o.objective_revision='v2'

@pytest.mark.parametrize('field', ['max_requests','max_evaluations'])
@pytest.mark.parametrize('value',[0,-1,True,1.5])
def test_bad_limits(field,value):
    with pytest.raises(ValueError):make(**{field:value})

def test_request_cap_stops_even_all_hits():
    o=make(max_requests=3,max_evaluations=1);o.begin_tail_session(1)
    assert o(2)==o(2)==o(2)==4
    with pytest.raises(s.OracleBudgetReached):o(2)
    assert o.n_requests==3 and o.n_evaluations==1

def test_eval_cap_with_hits():
    o=make(max_requests=5,max_evaluations=1);o.begin_tail_session(1);o(2)
    with pytest.raises(s.OracleBudgetReached):o(3)
    assert o(2)==4 and o.n_requests==2 and o.n_evaluations==1

@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_never_cached(value):
    o=make(lambda x:value);o.begin_tail_session(1)
    for _ in range(2):
        with pytest.raises(FloatingPointError):o(1)
    assert o.n_evaluations==2 and o.n_hits==0 and not o._cache

def test_exception_charged_not_cached():
    def f(x):raise LookupError('bad')
    o=make(f,record_trace=True);o.begin_tail_session(1)
    with pytest.raises(LookupError):o(1)
    assert o.n_requests==o.n_evaluations==o.n_errors==1 and not o._cache
    assert 'error' in o.records[0]

def test_clear_recalculates():
    o=make();o.begin_tail_session(1);o(2);o.clear();o(2)
    assert o.n_evaluations==2

@pytest.mark.parametrize('sequence',[(2,),(1,1),(1,3)])
def test_session_order(sequence):
    o=make()
    with pytest.raises(RuntimeError):
        for k in sequence:o.begin_tail_session(k);o.end_tail_session()

def test_nested_session():
    o=make();o.begin_tail_session(1)
    with pytest.raises(RuntimeError):o.begin_tail_session(2)

def test_raw_reused_through_changed_units():
    o=make(lambda x:3*x+2);o.begin_tail_session(1)
    raw=o(2); f1=(raw-1)/2
    o.end_tail_session();o.begin_tail_session(2);f2=(o(2)-6)/4
    assert f1==3.5 and f2==.5 and o.n_evaluations==1

@pytest.mark.parametrize('polisher',['lbfgsb','contract_both','contract_secant'])
@pytest.mark.parametrize('budget',[128,512,1024])
@pytest.mark.parametrize('reuse',s.TAIL_REUSE_MODES)
def test_whole_policy_parity(polisher,budget,reuse):
    f=lambda x:math.sin(2*x)+.5*math.cos(5*x)+.05*(x-2)**2
    a=old.minimize_contract_1d(f,polisher=polisher,max_evals=budget,trace=True,requested_gap=1e-6)
    b=s.minimize_tail_reuse_1d(f,polisher=polisher,max_requests=budget,reuse=reuse,
        deterministic=True,objective_revision='original1',trace=True,requested_gap=1e-6)
    assert a==b['logical_result']
    assert b['n_requests']==budget==b['nfev']+b['n_cache_hits']
    assert len(b['oracle_trace'])==budget
    assert b['accounting']['request_phase_counts']==a['phase_counts']
    assert b['quality']['status']=='unverified' and not b['global_certified']
    assert b['accounting']['peak_cache_entries']<=3*a['polish_cap_each']
    for q,z in zip(a['queries'],b['oracle_trace']):
        assert struct.pack('!dd',q[0],q[1])==struct.pack('!dd',z['x'],z['value'])
        assert q[2]==z['phase']
        if z['cache_hit']:
            assert z['session']>0 and z['source_request']<z['request']
    if reuse=='off':assert b['n_cache_hits']==0
    if reuse=='session':assert b['accounting']['cross_session_hits']==0

@pytest.mark.parametrize('polisher',['lbfgsb','contract_both','contract_secant'])
def test_old_public_unchanged(polisher):
    f=lambda x:(x-.4)**2
    assert old.minimize_contract_1d(f,max_evals=128,polisher=polisher,trace=True)==s.minimize_contract_1d(f,max_evals=128,polisher=polisher,trace=True)

@pytest.mark.parametrize('multiplier',[1e-8,1.,1e8])
def test_units_parity(multiplier):
    f=lambda x:(x-.73)**2+100*(x-.73)**4
    a=old.minimize_contract_1d(f,max_evals=256,polisher='contract_secant',trace=True,polish_scale_multiplier=multiplier)
    b=s.minimize_tail_reuse_1d(f,max_requests=256,polisher='contract_secant',trace=True,
        polish_scale_multiplier=multiplier,reuse='tail',deterministic=True,objective_revision='quartic1')
    assert a==b['logical_result']

@pytest.mark.parametrize('f',[lambda x:7.,lambda x:x,lambda x:-x,lambda x:1e-8*(x-1)**2])
def test_boundary_constant_and_scale(f):
    a=old.minimize_contract_1d(f,max_evals=128,polisher='contract_secant',trace=True)
    b=s.minimize_tail_reuse_1d(f,max_requests=128,polisher='contract_secant',reuse='tail',
         deterministic=True,objective_revision='edge',trace=True)
    assert a==b['logical_result']


def test_hit_trace_provenance():
    o=make(record_trace=True);o.begin_tail_session(1);o(1);o(1);o.end_tail_session()
    o.begin_tail_session(2);o(1);o.end_tail_session();o(1)
    assert [r['evaluation'] for r in o.records]==[1,1,1,2]
    assert o.same_session_hits==o.cross_session_hits==1
    assert o.records[2]['source_session']==1 and o.records[2]['session']==2
