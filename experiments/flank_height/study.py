"""Run the registered height gate with the same independently paid controls and cost checks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.flank_gate import study as slopes
from experiments.flank_height import fit, solver

c=slopes.c
RESULTS=Path(__file__).with_name("results")
SOURCES=(*slopes.SOURCES,*[p for p in fit.SOURCES if p not in slopes.SOURCES],
         "experiments/flank_height/__init__.py","experiments/flank_height/study.py")
SPEC={k:(split,domain,n,seed+100) for k,(split,domain,n,seed) in slopes.SPEC.items()}


def using(function,**dependencies):
    """Reuse immutable campaign functions with private policy bindings, including in spawned workers."""
    return FunctionType(function.__code__,dict(function.__globals__,**dependencies),function.__name__,
                        function.__defaults__,function.__closure__)


def load_lock(path):
    from experiments.flank_height import LOCKED_RULE,SELECTION_SHA256
    m=json.loads(path.read_text())
    c.require(c.sha(path)==SELECTION_SHA256 and m["winner"]==LOCKED_RULE and m["sources"]==c.source_hashes(fit.SOURCES) and
              m["clauses"]==json.loads(json.dumps(solver.parse(LOCKED_RULE))),"wrong height selection or geometry")
    return LOCKED_RULE


def block_hash(domain,policy,block):
    return hashlib.sha256(b"spiral-opt/flank-height/block/v1\0"+solver.finish.canonical([domain,policy,block])+b"\0")


active=using(slopes.active,solver=solver)
case=using(slopes.case,solver=solver,active=active,run_gate=using(slopes.run_gate,solver=solver))
_measure=using(slopes.measure,active=active,case=case,block_hash=block_hash)


def measure(folder,start,blocks,domain,policy):
    return _measure(folder,start,blocks,domain,policy)


run=using(slopes.run,load_lock=load_lock,SPEC=SPEC,SOURCES=SOURCES,measure=measure)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=SPEC);p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=5);p.add_argument("--selection",type=Path,default=RESULTS/"selection/selection.json")
    args=p.parse_args();run(args.stage,args.output,args.workers,args.selection)
