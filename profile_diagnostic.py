"""Post-outcome call attribution, NOT native timing or optimization tuning."""
import cProfile,pstats,math,json
from pathlib import Path
from experiment import execute,dump
ROOT=Path(__file__).resolve().parent

def main():
 f=lambda x:math.sin(2*x)+.5*math.cos(5*x)+.05*(x-2)**2
 out=dict(status='Post-outcome diagnosis. Profiled times are not the serial native timing endpoint. No implementation retuning.',data={})
 for mode in ('values','heavy','compact'):
  kw=dict(max_requests=512,seed=0,polisher='contract_secant',reuse='tail',deterministic=True,objective_revision='profile-original',trace=False,requested_gap=1e-6)
  p=cProfile.Profile();p.enable()
  for _ in range(100):execute(mode,f,kw)
  p.disable();stats=pstats.Stats(p);rows=[]
  names={'deepcopy','_terminal_exact','key','bind','_preflight','_replay','execute','finish_reports','_compact_report_copy','_integrated_polish','polish_contract_1d'}
  for (file,line,name),(cc,nc,tt,ct,callers) in stats.stats.items():
   if name in names:rows.append(dict(file=Path(file).name,line=line,name=name,primitive_calls=cc,calls=nc,own_seconds=tt,cumulative_seconds=ct))
  out['data'][mode]=dict(runs=100,records=sorted(rows,key=lambda r:(r['name'],r['file'])))
 dump(ROOT/'results/profile_diagnostic.json',out)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
