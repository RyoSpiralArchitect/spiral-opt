"""Build the extension against the immutable paid-case sources and verified predecessor locks."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from experiments import plateau_finish as plateau
from experiments.affine_finish.common import sha
from experiments.local_ripple.prepare import verify_selection
from experiments.local_ripple import lock as curvature
from experiments.short_flank import geometry,lock


def build(output):
    verify_selection();plateau.bilateral.veto_lock.verify();plateau.bilateral.lock.verify();plateau.lock.verify();lock.verify()
    assert lock.RULE==geometry.Rule(2,"exact","half",10.,0.,"none",0.)
    assert plateau.lock.RULE==plateau.geometry.Rule(2,1,0.,4.,"both","flat")
    b=plateau.bilateral.lock.RULE
    assert b==plateau.bilateral.geometry.Rule("apex",1,1,True,2**-20,1-2**-20)
    assert curvature.ATOMS==(("peak_curvature",64),) and curvature.RADIUS==1.
    terms=plateau.bilateral.veto_lock.TERMS
    metrics=[(plateau.bilateral.veto_geometry.METRICS.index(k),op,v) for k,op,v in terms]
    assert set(metrics)=={(2,"ge",.5),(4,"ge",.375)}
    here=Path(__file__).resolve().parent;repo=here.parents[1]
    old=here.parent/"plateau_finish";basis=here.parent/"bilateral_finish"
    receipt=json.loads((old/"results"/"run.json").read_text())
    for path in (basis/"measure.cpp",old/"measure.cpp"):
        assert sha(path)==receipt["source_sha256"][str(path.relative_to(repo))]
    output=output.resolve();output.parent.mkdir(parents=True,exist_ok=True)
    flags=["g++","-std=c++20","-O3","-fopenmp","-ffp-contract=off","-fno-builtin-pow","-Wall","-Wextra"]
    def array(typ,key,items):
        return f"constexpr {typ} {key}[]={{"+",".join(map(str,items))+"};\n"
    def digest(key,value): return array("unsigned char",key,bytes.fromhex(value))
    with TemporaryDirectory(dir=output.parent) as temp:
        tmp=Path(temp)
        (tmp/"selected.hpp").write_text("constexpr double radius=1.;\n"+array("int","keys",[3])+array("double","cutoffs",[64])
                                    +digest("selection",curvature.SELECTION_SHA256))
        (tmp/"veto.hpp").write_text(array("int","metric",[k for k,_,_ in metrics])+array("int","ge",[int(op=="ge") for _,op,_ in metrics])
                                    +array("double","threshold",[a for _,_,a in metrics])+digest("selection_hash",plateau.bilateral.veto_lock.SELECTION_SHA256))
        (tmp/"bilateral.hpp").write_text("constexpr int toward_index=6,away_index=7;\nconstexpr bool sorted_thresholds=true;\n"
                +f"constexpr double weak_threshold={b.a!r},strong_threshold={b.b!r};\n"+digest("selected_hash",plateau.bilateral.lock.SELECTION_SHA256))
        (tmp/"short.hpp").write_text(digest("short_hash",lock.SELECTION_SHA256))
        # Include the archived case and geometry definitions up to their group writers.
        bilateral_core=(basis/"measure.cpp").read_text().split("struct Center {",1)[0]
        plateau_src=(old/"measure.cpp").read_text()
        plateau_core=plateau_src[plateau_src.index("double read_double("):plateau_src.index("void plateau_header(")]
        (tmp/"paid.hpp").write_text(bilateral_core+plateau_core)
        objects=[]
        for i,folder in enumerate(("three_valleys","local_ripple","veto_finish")):
            obj=tmp/(folder+".o")
            subprocess.run([*flags,"-I",tmp,"-c",here.parent/folder/"measure.cpp","-o",obj],check=True)
            subprocess.run(["objcopy","--redefine-sym",f"main=archived_short_flank_cli_{i}",obj],check=True);objects.append(obj)
        subprocess.run([*flags,"-I",tmp,"-I",basis,here/"measure.cpp",*objects,"-l:libcrypto.so.3","-o",tmp/"measure"],check=True)
        (tmp/"measure").replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    build(p.parse_args().output)
