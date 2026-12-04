"""Compile the new runner with the original paid case and all four frozen selections."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from experiments import bilateral_finish as previous
from experiments.local_ripple.prepare import verify_selection
from experiments.local_ripple import lock as curvature
from experiments.plateau_finish import geometry,lock


def build(output):
    lock.verify()
    previous.lock.verify()
    previous.veto_lock.verify()
    verify_selection()
    assert lock.RULE==geometry.Rule(2,1,0.,4.,"both","flat")
    assert previous.lock.RULE==previous.geometry.Rule("apex",1,1,True,2**-20,1-2**-20)
    assert curvature.ATOMS==(("peak_curvature",64),) and curvature.RADIUS==1.
    terms=[(previous.veto_geometry.METRICS.index(k),op,v) for k,op,v in previous.veto_lock.TERMS]
    assert set(terms)=={(2,"ge",.5),(4,"ge",.375)}
    here=Path(__file__).resolve().parent
    output=output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    flags=["g++","-std=c++20","-O3","-fopenmp","-ffp-contract=off","-fno-builtin-pow","-Wall","-Wextra"]
    def array(typ,key,items):
        return f"constexpr {typ} {key}[]={{"+",".join(map(str,items))+"};\n"
    def digest(name,hex_text):
        return array("unsigned char",name,bytes.fromhex(hex_text))
    with TemporaryDirectory(dir=output.parent) as tmp:
        path=Path(tmp)
        (path/"selected.hpp").write_text("constexpr double radius=1.;\n"+array("int","keys",[3])+array("double","cutoffs",[64])
                +digest("selection",curvature.SELECTION_SHA256))
        (path/"veto.hpp").write_text(array("int","metric",[i for i,_,_ in terms])+array("int","ge",[op=="ge" and 1 or 0 for _,op,_ in terms])
                +array("double","threshold",[t for _,_,t in terms])+digest("selection_hash",previous.veto_lock.SELECTION_SHA256))
        b=previous.lock.RULE
        (path/"bilateral.hpp").write_text("constexpr int toward_index=6,away_index=7;\nconstexpr bool sorted_thresholds=true;\n"
                +f"constexpr double weak_threshold={b.a!r},strong_threshold={b.b!r};\n"+digest("selected_hash",previous.lock.SELECTION_SHA256))
        (path/"plateau.hpp").write_text(digest("plateau_hash",lock.SELECTION_SHA256))
        objects=[]
        for i,folder in enumerate(("three_valleys","local_ripple","veto_finish")):
            obj=path/(folder+".o")
            subprocess.run([*flags,"-I",path,"-c",here.parent/folder/"measure.cpp","-o",obj],check=True)
            subprocess.run(["objcopy","--redefine-sym",f"main=plateau_archived_cli_{i}",obj],check=True)
            objects.append(obj)
        subprocess.run([*flags,"-I",path,here/"measure.cpp",*objects,"-l:libcrypto.so.3","-o",path/"measure"],check=True)
        (path/"measure").replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    build(p.parse_args().output)
