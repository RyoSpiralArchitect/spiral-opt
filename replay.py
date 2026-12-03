"""Archived rows and mechanical replays; not additional performance samples."""
import gzip,json
from pathlib import Path
from experiment import ROOT,opt,dump,stable,one_group,check_freeze
from panel import Function

def prepare_fixture():
 old=ROOT/'baseline_v017'
 tasks=json.loads((old/'manifest.json').read_text());selected={}
 for i,p in enumerate(tasks):
  selected[(p['name'],0,512 if i%2==0 else 1024,('lbfgsb','contract_both','contract_secant')[i%3])]=p
 fixtures=[]
 with gzip.open(old/'results/runs.jsonl.gz','rt') as f:
  for row in map(json.loads,f):
   k=(row['task'],row['seed'],row['budget'],row['polisher'])
   if row['mode']=='terminal' and k in selected:fixtures.append(dict(parameters=selected[k],row=row))
 assert len(fixtures)==48
 with gzip.open(ROOT/'fixtures_v017.jsonl.gz','wt') as f:
  for item in fixtures:f.write(json.dumps(item,separators=(',',':'))+'\n')

def legacy():
 if not (ROOT/'fixtures_v017.jsonl.gz').exists():prepare_fixture()
 rows=[];cost=0
 with gzip.open(ROOT/'fixtures_v017.jsonl.gz','rt') as f:
  for item in map(json.loads,f):
   p=item['parameters'];r=item['row']
   out=opt.minimize_compact_terminal_1d(Function(p),seed=r['seed'],max_requests=r['budget'],polisher=r['polisher'],reuse='tail',session_reuse=True,deterministic=True,objective_revision=p['name']+':manifest-v017',requested_gap=1e-6,trace=False)
   assert stable(out['logical_result'])==stable(r['logical_result'])
   assert out['accounting']==r['accounting'] and out['tail_sessions']==r['tail_sessions']
   for k in ('executed_solver_calls','replayed_sessions','replayed_requests','logical_njev','executed_njev','reused_njev'):
    assert out['session_accounting'][k]==r['session_accounting'][k]
   cost+=out['nfev'];rows.append(dict(task=p['name'],polisher=r['polisher'],budget=r['budget'],query_sha256=out['logical_result']['query_sha256']))
 dump(ROOT/'results/legacy_identity.json',dict(archived_cases=len(rows),mismatches=0,actual_audit_calls=cost,cases=rows))
 print('legacy',len(rows),cost,flush=True)

def new():
 check_freeze()
 with gzip.open(ROOT/'results/runs.jsonl.gz','rt') as f:
  expected={(r['task'],r['seed'],r['budget'],r['polisher'],r['mode']):r for r in map(json.loads,f)}
 tasks=[p for p in json.loads((ROOT/'manifest.json').read_text()) if p['block'] in (0,5,11)]
 rows=[];cost=0
 for p in tasks:
  for b in (512,1024):
   for pol in ('lbfgsb','contract_both','contract_secant'):
    for r in one_group((p,3,b,pol)):
     assert r['error'] is None
     prev=expected[(p['name'],3,b,pol,r['mode'])]
     for field in ('logical_result_sha256','external_physical_sha256','accounting','tail_sessions','session_accounting','nfev'):
      assert stable(r[field])==stable(prev[field]),field
     cost+=r['nfev'];rows.append(dict(task=p['name'],budget=b,polisher=pol,mode=r['mode']))
 dump(ROOT/'results/replay_audit.json',dict(replays=len(rows),mismatches=0,actual_audit_calls=cost,selection='blocks 0,5,11; all variants; seed3; both budgets; all polishers/modes',cases=rows))
 print('replays',len(rows),cost,flush=True)
if __name__=='__main__':legacy();new()
