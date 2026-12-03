"""New paired cost/parity panel, no objective-quality ranking."""
from __future__ import annotations
import argparse,gzip,hashlib,importlib.util,json,platform,sys,time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,scipy
import spiral_opt as opt
from panel import generate,Function,GENERATOR_SEED
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('baseline017',ROOT/'baseline_v017/spiral_opt.py')
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
BLOCKS=12;SEEDS=tuple(range(4));BUDGETS=(512,1024)
POLISHERS=('lbfgsb','contract_both','contract_secant');MODES=('values','heavy','compact')
def dump(p,o):p.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
 return h.hexdigest()
def stable(o):return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False)
def objhash(o):return hashlib.sha256(stable(o).encode()).hexdigest()
def prepare():
 if (ROOT/'manifest.json').exists():raise FileExistsError('manifest exists')
 names=['spiral_opt.py','baseline_v017/spiral_opt.py','panel.py','experiment.py','analyze.py','timing.py','PROTOCOL.md']
 dump(ROOT/'freeze.json',dict(time_utc=datetime.now(timezone.utc).isoformat(),hashes={n:sha(ROOT/n) for n in names},blocks=BLOCKS,seeds=SEEDS,budgets=BUDGETS,polishers=POLISHERS,modes=MODES,generator_seed=GENERATOR_SEED,environment=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform())))
 dump(ROOT/'manifest.json',generate(BLOCKS));dump(ROOT/'manifest_seal.json',dict(sha256=sha(ROOT/'manifest.json'),functions=4*BLOCKS))
def check_freeze():
 for p,h in json.loads((ROOT/'freeze.json').read_text())['hashes'].items():
  if sha(ROOT/p)!=h:raise RuntimeError('frozen source changed: '+p)
 if sha(ROOT/'manifest.json')!=json.loads((ROOT/'manifest_seal.json').read_text())['sha256']:raise RuntimeError('manifest changed')
def execute(mode,fun,kw):
 if mode=='values':return old.minimize_tail_reuse_1d(fun,**kw)
 if mode=='heavy':return old.minimize_terminal_reuse_1d(fun,session_reuse=True,**kw)
 if mode=='compact':return opt.minimize_compact_terminal_1d(fun,session_reuse=True,**kw)
 raise ValueError(mode)
class Counted:
 def __init__(self,p):self.fun=Function(p);self.calls=0;self.digest=hashlib.sha256()
 def __call__(self,x):
  v=self.fun(x);self.calls+=1;self.digest.update(np.asarray([x,v],dtype='<f8').tobytes());return v

def one_group(job):
 p,seed,budget,polisher=job
 key=dict(task=p['name'],block=p['block'],condition=p['condition'],seed=seed,budget=budget,polisher=polisher)
 result=[];reference=None;heavy=None
 for mode in MODES:
  f=Counted(p);t=time.perf_counter()
  try:
   kw=dict(seed=seed,max_requests=budget,polisher=polisher,reuse='tail',deterministic=True,objective_revision=p['name']+':manifest-v018',requested_gap=1e-6,trace=True)
   out=execute(mode,f,kw)
   if f.calls!=out['nfev'] or f.digest.hexdigest()!=out['accounting']['evaluation_sha256']:raise RuntimeError('physical accounting mismatch')
   if reference is None:reference=out
   changes=[k for k in reference['logical_result'] if stable(reference['logical_result'][k])!=stable(out['logical_result'].get(k))]
   if set(reference['logical_result'])!=set(out['logical_result']):changes.append('keys')
   if changes:raise RuntimeError('logical mismatch: '+','.join(changes))
   for field in ('accounting','tail_sessions','nfev','n_cache_hits'):
    if stable(reference[field])!=stable(out[field]):raise RuntimeError('physical parity mismatch: '+field)
   if mode=='values':
    out['session_accounting']=dict(logical_polish_sessions=len(out['logical_result']['polish_sessions']),executed_solver_calls=len(out['logical_result']['polish_sessions']),replayed_sessions=0,replayed_requests=0,logical_njev=out['logical_result']['njev'],executed_njev=out['logical_result']['njev'],reused_njev=0,cached_terminal_entries=0,session_records=[])
   if mode=='heavy':heavy=out
   if mode=='compact':
    for field in ('executed_solver_calls','replayed_sessions','replayed_requests','logical_njev','executed_njev','reused_njev'):
     if out['session_accounting'][field]!=heavy['session_accounting'][field]:raise RuntimeError('replay work mismatch: '+field)
    if stable(out['oracle_trace'])!=stable(heavy['oracle_trace']):raise RuntimeError('replay provenance mismatch')
   out.update(**key,mode=mode,error=None,parity_mismatches=changes,logical_result_sha256=objhash(out['logical_result']),external_physical_calls=f.calls,external_physical_sha256=f.digest.hexdigest(),elapsed_seconds=time.perf_counter()-t)
   result.append(out)
  except Exception as exc:result.append(dict(**key,mode=mode,error=f'{type(exc).__name__}: {exc}',external_physical_calls=f.calls,elapsed_seconds=time.perf_counter()-t))
 return result

def run(workers):
 check_freeze();dest=ROOT/'results'
 paths=[dest/'runs.jsonl.gz',dest/'query_traces.jsonl.gz',dest/'completion.json']
 if any(p.exists() for p in paths):raise FileExistsError('primary results exist')
 tasks=json.loads((ROOT/'manifest.json').read_text());jobs=[(p,s,b,pol) for p in tasks for s in SEEDS for b in BUDGETS for pol in POLISHERS]
 count=nr=ne=0;fail=[];t=time.perf_counter()
 with gzip.open(paths[0],'wt',encoding='utf8',compresslevel=3) as f,gzip.open(paths[1],'wt',encoding='utf8',compresslevel=3) as q,ProcessPoolExecutor(max_workers=workers) as pool:
  for group in pool.map(one_group,jobs,chunksize=2):
   for row in group:
    key={k:row[k] for k in ('task','block','condition','seed','budget','polisher','mode')};trace=row.pop('oracle_trace',[])
    if 'logical_result' in row:row['logical_result'].pop('queries',None)
    q.write(json.dumps(dict(**key,requests=trace),separators=(',',':'),allow_nan=False)+'\n');f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    count+=1;nr+=row.get('n_requests',0);ne+=row['external_physical_calls']
    if row['error']:fail.append(dict(**key,error=row['error']))
   if count%288==0:print('runs',count,'requests',nr,'actual',ne,'failures',len(fail),flush=True)
 dump(paths[2],dict(runs=count,logical_requests=nr,actual_objective_calls=ne,failures=fail,elapsed_seconds=time.perf_counter()-t,results_sha256=sha(paths[0]),traces_sha256=sha(paths[1])))
 print('DONE',count,nr,ne,'failures',len(fail),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 if a.prepare:prepare()
 if a.run:run(a.workers)
