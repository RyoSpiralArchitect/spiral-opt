"""Build the fixed-budget kernel using the three archived native libraries."""
import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.bilateral_finish import geometry, lock
from experiments.local_ripple import lock as curvature
from experiments.local_ripple.prepare import verify_selection
from experiments.veto_finish import geometry as veto_geometry, lock as veto


def build(output):
    verify_selection()
    veto.verify()
    lock.verify()
    assert curvature.ATOMS==(("peak_curvature",64),) and curvature.RADIUS==1.
    terms=[(veto_geometry.METRICS.index(k),op,v) for k,op,v in veto.TERMS]
    assert set(terms)=={(2,"ge",.5),(4,"ge",.375)}
    here=Path(__file__).resolve().parent
    output=output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    flags=["g++","-std=c++20","-O3","-fopenmp","-ffp-contract=off","-fno-builtin-pow","-Wall","-Wextra"]
    def array(typ,key,values):
        return f"constexpr {typ} {key}[]={{"+",".join(map(str,values))+"};\n"
    with TemporaryDirectory(dir=output.parent) as temp:
        path=Path(temp)
        (path/"selected.hpp").write_text("constexpr double radius=1.;\n"+array("int","keys",[3])
            +array("double","cutoffs",[64])+array("unsigned char","selection",bytes.fromhex(curvature.SELECTION_SHA256)))
        (path/"veto.hpp").write_text(array("int","metric",[a for a,_,_ in terms])
            +array("int","ge",[int(op=="ge") for _,op,_ in terms])+array("double","threshold",[v for _,_,v in terms])
            +array("unsigned char","selection_hash",bytes.fromhex(veto.SELECTION_SHA256)))
        rule=lock.RULE
        ti=2*geometry.SPECS.index((rule.model,rule.toward_depth))
        ai=2*geometry.SPECS.index((rule.model,rule.away_depth))+1
        (path/"bilateral.hpp").write_text(array("unsigned char","selected_hash",bytes.fromhex(lock.SELECTION_SHA256))
            +f"constexpr int toward_index={ti},away_index={ai};\nconstexpr bool sorted_thresholds={int(rule.ordered)};\n"
            +f"constexpr double weak_threshold={rule.a!r},strong_threshold={rule.b!r};\n")
        objs=[]
        for i,folder in enumerate(("three_valleys","local_ripple","veto_finish")):
            obj=path/(folder+".o")
            subprocess.run([*flags,"-I",path,"-c",here.parent/folder/"measure.cpp","-o",obj],check=True)
            subprocess.run(["objcopy","--redefine-sym",f"main=bilateral_archived_cli_{i}",obj],check=True)
            objs.append(obj)
        subprocess.run([*flags,"-I",path,here/"measure.cpp",*objs,"-l:libcrypto.so.3","-o",path/"measure"],check=True)
        (path/"measure").replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    build(p.parse_args().output)
