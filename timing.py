"""Predeclared serial timing. Full calls, GC enabled, output work included."""
from collections import defaultdict
import gc,json,math,os,time,platform
from pathlib import Path
import numpy as np
from experiment import execute,dump,check_freeze,MODES,POLISHERS,stable
from panel import Function
ROOT=Path(__file__).resolve().parent
BATCHES=3;REPS=21

def main():
 check_freeze()
 path=ROOT/'results/timing.json'
 if path.exists():raise FileExistsError(path)
 original_affinity=None;pin=None
 if hasattr(os,'sched_getaffinity'):
  original_affinity=sorted(os.sched_getaffinity(0))
  try:pin=original_affinity[0];os.sched_setaffinity(0,{pin})
  except OSError:pin=None
 gc.enable()
 params=json.loads((ROOT/'manifest.json').read_text())[:8]
 tasks=[('original',lambda x:math.sin(2*x)+.5*math.cos(5*x)+.05*(x-2)**2)]+[(p['name'],Function(p)) for p in params]
 rows=[];rng=np.random.default_rng(202611051803)
 warm_calls=0
 for name,f in tasks:
  for pol in POLISHERS:
   kw=dict(max_requests=512,polisher=pol,reuse='tail',deterministic=True,objective_revision=name,seed=0,trace=False,requested_gap=1e-6)
   for mode in MODES:warm_calls+=execute(mode,f,kw)['nfev']
 for batch in range(BATCHES):
  cases=[(name,f,pol) for name,f in tasks for pol in POLISHERS]
  for ci in rng.permutation(len(cases)):
   name,f,pol=cases[int(ci)]
   kw=dict(max_requests=512,polisher=pol,reuse='tail',deterministic=True,objective_revision=name,seed=0,trace=False,requested_gap=1e-6)
   for rep in range(REPS):
    block={}
    for mode in rng.permutation(MODES):
     cpu0=time.process_time_ns();t0=time.perf_counter_ns()
     result=execute(str(mode),f,kw)
     elapsed=time.perf_counter_ns()-t0;cpu=time.process_time_ns()-cpu0
     row=dict(task=name,polisher=pol,batch=batch,rep=rep,mode=str(mode),elapsed_ns=elapsed,cpu_ns=cpu,requests=result['n_requests'],nfev=result['nfev'],query_sha256=result['logical_result']['query_sha256'],solver_calls=result.get('session_accounting',{}).get('executed_solver_calls',4))
     rows.append(row);block[str(mode)]=(row,result)
    assert len({r[0]['query_sha256'] for r in block.values()})==1
    assert len({r[0]['nfev'] for r in block.values()})==1
    assert stable(block['values'][1]['logical_result'])==stable(block['compact'][1]['logical_result'])
  print('timing batch',batch+1,'complete',len(rows),flush=True)
 def groups(sub):
  by=defaultdict(list)
  for r in sub:by[(r['task'],r['polisher'])].append(r)
  cases=[]
  for (task,pol),data in sorted(by.items()):
   med={m:float(np.median([r['elapsed_ns'] for r in data if r['mode']==m])) for m in MODES}
   cpu={m:float(np.median([r['cpu_ns'] for r in data if r['mode']==m])) for m in MODES}
   cases.append(dict(task=task,polisher=pol,median_ms={m:med[m]/1e6 for m in MODES},median_cpu_ms={m:cpu[m]/1e6 for m in MODES},heavy_vs_values=med['heavy']/med['values'],compact_vs_values=med['compact']/med['values'],compact_vs_heavy=med['compact']/med['heavy'],compact_cpu_vs_values=cpu['compact']/cpu['values']))
  out={}
  for pol in ('all',)+POLISHERS:
   c=[r for r in cases if pol=='all' or r['polisher']==pol]
   out[pol]=dict(cases=len(c),**{key:dict(median_ratio=float(np.median([r[key] for r in c])),min_ratio=min(r[key] for r in c),max_ratio=max(r[key] for r in c),faster_cases=sum(r[key]<1 for r in c)) for key in ('heavy_vs_values','compact_vs_values','compact_vs_heavy','compact_cpu_vs_values')})
  return dict(by_case=cases,by_polisher=out)
 out=dict(runs=len(rows),batches=BATCHES,repeats_per_batch=REPS,actual_objective_calls=sum(r['nfev'] for r in rows),warmup_calls=warm_calls,affinity_cpu=pin,affinity_original=original_affinity,gc_enabled=gc.isenabled(),platform=platform.platform(),notes='Cheap objectives, serial, complete public API calls including setup, misses, hashing and report materialization. Host-specific descriptive ratios, not a universal speed claim.',aggregate=groups(rows),by_batch={str(b):groups([r for r in rows if r['batch']==b]) for b in range(BATCHES)},rows=rows)
 dump(path,out)
 if pin is not None:os.sched_setaffinity(0,set(original_affinity))
 print(json.dumps(out['aggregate']['by_polisher'],indent=2))
if __name__=='__main__':main()
