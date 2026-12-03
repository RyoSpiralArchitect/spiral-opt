"""Build a compact ZIP, test extraction and standalone monolith, then repack."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
ROOT=Path(__file__).resolve().parent
ZIP=ROOT.parent/'spiral_opt_v0_18.zip'

def files():
 for p in ROOT.rglob('*'):
  if not p.is_file():continue
  rel=p.relative_to(ROOT)
  if any(x in ('__pycache__','.pytest_cache') for x in rel.parts):continue
  if p.suffix=='.pyc' or rel.name in ('run_process.json','timing_process.json'):continue
  if str(rel)=='results/query_traces.jsonl.gz':continue
  if rel.parts[0]=='baseline_v017' and str(rel) not in ('baseline_v017/spiral_opt.py','baseline_v017/PROTOCOL.md','baseline_v017/REPORT.md','baseline_v017/README.md'):continue
  yield p,rel

def pack():
 with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p,rel in files():z.write(p,str(Path(ROOT.name)/rel))

def main():
 env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');env.pop('PYTHONPATH',None)
 pack()
 with tempfile.TemporaryDirectory(prefix='spiral018_package_') as tmp:
  tmp=Path(tmp)
  with zipfile.ZipFile(ZIP) as z:z.extractall(tmp)
  project=tmp/ROOT.name
  run=subprocess.run([sys.executable,'-m','pytest','-q','tests'],cwd=project,env=env,text=True,capture_output=True)
  (ROOT/'results/extracted_tests.txt').write_text(run.stdout+run.stderr)
  if run.returncode:raise RuntimeError('extracted package tests failed')
  freeze=subprocess.run([sys.executable,'-c','from experiment import check_freeze;check_freeze();print("freeze verified")'],cwd=project,env=env,text=True,capture_output=True,check=True)
  empty=tmp/'alone';empty.mkdir();shutil.copy2(ROOT/'spiral_opt.py',empty/'spiral_opt.py')
  code='''import math,json
from spiral_opt import minimize_1d,minimize_compact_terminal_1d
f=lambda x:math.sin(2*x)+.5*math.cos(5*x)+.05*(x-2)**2
r=minimize_compact_terminal_1d(f,max_requests=512,seed=0,polisher="contract_secant",reuse="tail",session_reuse=True,deterministic=True,objective_revision="standalone",requested_gap=1e-6)
a=minimize_1d(f,max_evals=128)
assert (r["n_requests"],r["nfev"],r["session_accounting"]["executed_solver_calls"],r["session_accounting"]["replayed_sessions"])==(512,506,2,2)
assert r["quality"]["status"]=="unverified" and not r["global_certified"]
assert a["nfev"]==128
print(json.dumps({"x":r["x"],"fun":r["fun"],"n_requests":r["n_requests"],"nfev":r["nfev"],"solver_calls":r["session_accounting"]["executed_solver_calls"],"replayed":r["session_accounting"]["replayed_sessions"],"quality":r["quality"]["status"]}))
'''
  alone=subprocess.run([sys.executable,'-c',code],cwd=empty,env=env,text=True,capture_output=True,check=True)
  info=dict(extracted_test_returncode=run.returncode,extracted_test_summary=run.stdout.strip().splitlines()[-1],source_sha256=hashlib.sha256((ROOT/'spiral_opt.py').read_bytes()).hexdigest(),freeze_check=freeze.stdout.strip(),single_file_result=json.loads(alone.stdout),runtime_files_in_standalone=['spiral_opt.py'],not_a_formal_equivalence_proof=True)
  (ROOT/'results/extracted_package_check.json').write_text(json.dumps(info,indent=2))
 pack()
 with zipfile.ZipFile(ZIP) as z:
  assert hashlib.sha256(z.read(ROOT.name+'/spiral_opt.py')).hexdigest()==info['source_sha256']
 print(json.dumps(dict(zip=str(ZIP),bytes=ZIP.stat().st_size,**info),indent=2))
if __name__=='__main__':main()
