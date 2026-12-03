from pathlib import Path
import json,math
import spiral_opt as s
ROOT=Path(__file__).resolve().parent
f=lambda x:math.sin(2*x)+.5*math.cos(5*x)+.05*(x-2)**2
kw=dict(max_requests=512,seed=0,polisher='contract_secant',reuse='tail',deterministic=True,objective_revision='original-v1',requested_gap=1e-6,trace=True)
a=s.minimize_tail_reuse_1d(f,**kw)
b=s.minimize_terminal_reuse_1d(f,session_reuse=True,**kw)
c=s.minimize_compact_terminal_1d(f,session_reuse=True,**kw)
assert a['logical_result']==b['logical_result']==c['logical_result']
assert a['accounting']==b['accounting']==c['accounting']
assert b['oracle_trace']==c['oracle_trace']
rows={}
for name,r in [('values',a),('heavy',b),('compact',c)]:
 rows[name]={k:r[k] for k in ('x','fun','n_requests','nfev','n_cache_hits','quality','tail_sessions')}
 rows[name]['logical_query_sha256']=r['logical_result']['query_sha256']
 rows[name]['session_accounting']=r.get('session_accounting',{'executed_solver_calls':4,'replayed_sessions':0})
(ROOT/'results/original_demo.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
