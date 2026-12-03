"""Build a compact ZIP, test extraction and standalone monolith, then repack."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
ROOT=Path(__file__).resolve().parent
RELEASE_ROOT = "spiral_opt_v0_18"
ZIP = ROOT.parent / f"{RELEASE_ROOT}.zip"

# The v0.18 compact release has a fixed inventory, including its historical results.
RELEASE_FILES = (
    "DECISIONS.md",
    "PROTOCOL.md",
    "README.md",
    "REPORT.md",
    "SOURCES.md",
    "SOURCE_DIFF.patch",
    "analyze.py",
    "audit.py",
    "baseline/spiral_opt_v016.py",
    "baseline_v017/PROTOCOL.md",
    "baseline_v017/README.md",
    "baseline_v017/REPORT.md",
    "baseline_v017/spiral_opt.py",
    "build_extension.py",
    "build_report.py",
    "compact_extension.txt",
    "demo.py",
    "experiment.py",
    "fixtures_v017.jsonl.gz",
    "freeze.json",
    "manifest.json",
    "manifest_seal.json",
    "package_check.py",
    "panel.py",
    "plot_results.py",
    "profile_diagnostic.py",
    "replay.py",
    "requirements-dev.txt",
    "requirements.txt",
    "results/analysis_log.txt",
    "results/audit.json",
    "results/completion.json",
    "results/demo_log.txt",
    "results/extracted_package_check.json",
    "results/extracted_tests.txt",
    "results/legacy_identity.json",
    "results/original_demo.json",
    "results/package_log.txt",
    "results/profile_diagnostic.json",
    "results/profile_log.txt",
    "results/replay_audit.json",
    "results/replay_log.txt",
    "results/run_log.txt",
    "results/runs.jsonl.gz",
    "results/runtime_comparison.png",
    "results/summary.json",
    "results/test_results.txt",
    "results/timing.json",
    "results/timing_log.txt",
    "results/trace_audit.json",
    "results/trace_audit_log.txt",
    "spiral_opt.py",
    "tests/test_compact.py",
    "tests/test_inherited.py",
    "tests/test_terminal_reuse.py",
    "timing.py",
)


def files():
    for name in RELEASE_FILES:
        rel = Path(name)
        yield ROOT / rel, rel


def pack():
 with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p,rel in files():z.write(p,f'{RELEASE_ROOT}/{rel.as_posix()}')

def main():
 env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');env.pop('PYTHONPATH',None)
 pack()
 with tempfile.TemporaryDirectory(prefix='spiral018_package_') as tmp:
  tmp=Path(tmp)
  with zipfile.ZipFile(ZIP) as z:z.extractall(tmp)
  project=tmp/RELEASE_ROOT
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
  assert hashlib.sha256(z.read(RELEASE_ROOT+'/spiral_opt.py')).hexdigest()==info['source_sha256']
 print(json.dumps(dict(zip=str(ZIP),bytes=ZIP.stat().st_size,**info),indent=2))
if __name__=='__main__':main()
