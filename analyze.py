from collections import Counter,defaultdict
import gzip,json
from pathlib import Path
import numpy as np
from experiment import dump,check_freeze,MODES,POLISHERS
ROOT=Path(__file__).resolve().parent

def aggregate(rows):
 out={}
 for mode in MODES:
  rs=[r for r in rows if r['mode']==mode]
  sc=[r['session_accounting']['executed_solver_calls'] for r in rs]
  pc=[sum(s['n_evaluations'] for s in r['tail_sessions']) for r in rs]
  rp=[r['session_accounting']['replayed_sessions'] for r in rs]
  out[mode]=dict(runs=len(rs),n_requests=sum(r['n_requests'] for r in rs),actual_calls=sum(r['nfev'] for r in rs),mean_actual_calls=float(np.mean([r['nfev'] for r in rs])),tail_actual_calls=sum(pc),mean_tail_actual_calls=float(np.mean(pc)),solver_invocations=sum(sc),tail_solver_invocations=sum(x-1 for x in sc),mean_tail_solver_invocations=float(np.mean(sc)-1),replayed_sessions=sum(rp),runs_with_replay=sum(n>0 for n in rp),replayed_requests=sum(r['session_accounting']['replayed_requests'] for r in rs),fixed_scope_builds=sum(r['session_accounting'].get('fixed_scope_builds',0) for r in rs),eligibility=dict(Counter(s['eligibility'] for r in rs for s in r['session_accounting']['session_records'] if s['mode']=='computed')))
 return out

def main():
 check_freeze()
 with gzip.open(ROOT/'results/runs.jsonl.gz','rt') as f:rs=[json.loads(line) for line in f]
 if any(r['error'] for r in rs):raise RuntimeError('failed runs block aggregate')
 by=defaultdict(dict)
 for r in rs:by[(r['task'],r['seed'],r['budget'],r['polisher'])][r['mode']]=r
 for group in by.values():
  assert set(group)==set(MODES)
  assert len({r['logical_result_sha256'] for r in group.values()})==1
  assert len({r['external_physical_sha256'] for r in group.values()})==1
 primary=[r for r in rs if r['condition']=='far_fine' and r['budget']==512 and r['polisher']=='contract_secant']
 out=dict(runs=len(rs),paired_groups=len(by),logical_mismatches=0,physical_mismatches=0,all=aggregate(rs),primary=aggregate(primary),by_stratum={})
 for cond in sorted({r['condition'] for r in rs}):
  out['by_stratum'][cond]={str(b):{pol:aggregate([r for r in rs if r['condition']==cond and r['budget']==b and r['polisher']==pol]) for pol in POLISHERS} for b in (512,1024)}
 dump(ROOT/'results/summary.json',out)
 print(json.dumps({k:out[k] for k in ('runs','paired_groups','all','primary')},indent=2))
if __name__=='__main__':main()
