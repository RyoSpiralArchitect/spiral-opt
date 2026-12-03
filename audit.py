"""Read every request independently; verify reuse provenance and unchanged state."""
from collections import Counter
import gzip,hashlib,json,math,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parent
KEY=('task','block','condition','seed','budget','polisher','mode')

def key(r):return tuple(r[k] for k in KEY)
def bits(x):return struct.pack('!d',float(x))
def encoded(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(o):return hashlib.sha256(encoded(o)).hexdigest()
def filehash(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for a in iter(lambda:f.read(1024*1024),b''):h.update(a)
 return h.hexdigest()
def main():
 with gzip.open(ROOT/'results/runs.jsonl.gz','rt') as f:rows=[json.loads(s) for s in f]
 lookup={key(r):r for r in rows};assert len(rows)==len(lookup)
 totals=Counter();seen=set();groups={}
 with gzip.open(ROOT/'results/query_traces.jsonl.gz','rt') as f:
  for line in f:
   tr=json.loads(line);k=key(tr);assert k not in seen;seen.add(k);row=lookup[k];assert row['error'] is None
   records=tr['requests'];assert len(records)==row['n_requests']==row['budget']
   physical={};requesthash=hashlib.sha256();physicalhash=hashlib.sha256();phase=Counter();evalphase=Counter();hitphase=Counter()
   best=math.inf;bx=None;improvements=[];queries=[];replayed=Counter();nhits=ncalls=0
   sessions={i:s for i,s in enumerate(row['logical_result']['polish_sessions'][1:],1)}
   assert len(sessions)==3
   for i,q in enumerate(records,1):
    assert q['request']==i
    x,v=q['x'],q['value'];assert math.isfinite(x) and math.isfinite(v) and -16<=x<=16
    payload=struct.pack('<dd',x,v);requesthash.update(payload);phase[q['phase']]+=1
    sn=next((j for j,s in sessions.items() if s['n_start']<i<=s['n_end']),0)
    assert q['session']==sn
    if q['cache_hit']:
     nhits+=1;hitphase[q['phase']]+=1
     assert row['mode']!='cold' and sn>0 and q['source_request']<i
     source=physical[q['evaluation']]
     for attr in ('x','value'):assert bits(source[attr])==bits(q[attr])
     assert source['request']==q['source_request']
     assert source['session']==q['source_session']>0
    else:
     ncalls+=1;assert q['evaluation']==ncalls and q['source_request']==i and q['source_session']==sn
     physical[ncalls]=q;physicalhash.update(payload);evalphase[q['phase']]+=1
    if q.get('session_replayed'):
     assert row['mode'] in ('heavy','compact') and q['cache_hit']
     replayed[sn]+=1;assert q['source_terminal_session']<sn
    if v<best:best=v;bx=x;improvements.append([i,x,v,q['phase']])
    queries.append([x,v,q['phase']])
   assert ncalls==row['nfev']==row['external_physical_calls'];assert nhits==row['n_cache_hits']
   assert ncalls+nhits==len(records)
   ac=row['accounting'];assert requesthash.hexdigest()==ac['request_sha256']
   assert physicalhash.hexdigest()==ac['evaluation_sha256']==row['external_physical_sha256']
   assert dict(phase)==ac['request_phase_counts'] and dict(evalphase)==ac['evaluation_phase_counts'] and dict(hitphase)==ac['hit_phase_counts']
   lr=dict(row['logical_result']);assert bits(lr['x'])==bits(bx) and bits(lr['fun'])==bits(best)
   assert lr['improvements']==improvements
   lr['queries']=queries;assert digest(lr)==row['logical_result_sha256']
   sa=row['session_accounting'];assert sa['logical_polish_sessions']==4
   assert sa['executed_solver_calls']+sa['replayed_sessions']==4
   assert sum(replayed.values())==sa['replayed_requests']
   logs={l['tail_session']:l for l in sa['session_records']}
   for sn,n in replayed.items():
    m=logs[sn];assert m['mode']=='replayed' and m['requests']==n
    source_sn=m['source_session'];origin=logs[source_sn]
    assert origin['mode']=='computed' and origin['eligibility']=='completed_exact_noop'
    if row['mode']=='heavy':
     assert origin['terminal_key_sha256']==m['terminal_key_sha256']
    else:
     assert origin['dynamic_key_hex']==m['dynamic_key_hex']
     assert origin['allowance']==m['allowance']
     assert sa['fixed_scope_builds']==1 and len(sa['fixed_scope_sha256'])==64
    a,b=sessions[source_sn],sessions[sn]
    assert a['native_success'] and 0<a['calls']<a['cap']
    assert bits(a['start_x'])==bits(a['end_best_x']) and bits(a['before_f'])==bits(a['after_f'])
    assert not a.get('verification_calls',0)
    qa=queries[a['n_start']:a['n_end']];qb=queries[b['n_start']:b['n_end']]
    assert encoded(qa)==encoded(qb)
    shifted={'n_start','n_end','query_prefix_start','query_prefix_end'}
    assert encoded({k:v for k,v in a.items() if k not in shifted})==encoded({k:v for k,v in b.items() if k not in shifted})
   group=k[:-1]
   if group in groups:assert groups[group]==(row['logical_result_sha256'],row['external_physical_sha256'])
   else:groups[group]=(row['logical_result_sha256'],row['external_physical_sha256'])
   totals['runs']+=1;totals['requests']+=len(records);totals['physical_calls']+=ncalls;totals['cache_hits']+=nhits
   totals['replayed_sessions']+=len(replayed);totals['replayed_requests']+=sum(replayed.values())
   if totals['runs']%576==0:print(dict(totals),flush=True)
 assert seen==set(lookup)
 completion=json.loads((ROOT/'results/completion.json').read_text())
 assert filehash(ROOT/'results/runs.jsonl.gz')==completion['results_sha256']
 assert filehash(ROOT/'results/query_traces.jsonl.gz')==completion['traces_sha256']
 assert totals['requests']==completion['logical_requests'] and totals['physical_calls']==completion['actual_objective_calls']
 result=dict(totals,paired_groups=len(groups),violations=0,checks=['exact request bits/phases','backend provenance','session key and eligibility','session transcript restoration','complete logical result hash','budget/phase counts','quality unchanged','frozen output checksums'])
 (ROOT/'results/trace_audit.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
