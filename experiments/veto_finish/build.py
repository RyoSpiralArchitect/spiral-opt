"""Link the archived paid fork and the archived curvature extractor to the veto runner."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from experiments.local_ripple import lock as previous
from experiments.local_ripple.prepare import verify_selection
from experiments.veto_finish import geometry, lock


def build(output):
    verify_selection()
    lock.verify()
    here = Path(__file__).resolve().parent
    flags = ["g++", "-std=c++20", "-O3", "-fopenmp", "-ffp-contract=off", "-fno-builtin-pow", "-Wall", "-Wextra"]
    output = output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    def array(type_, name, values):
        return f"constexpr {type_} {name}[]={{" + ",".join(map(str,values)) + "};\n"
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)
        assert previous.ATOMS == (("peak_curvature",64),) and previous.RADIUS == 1.
        (path/"selected.hpp").write_text("constexpr double radius=1.;\n" + array("int","keys",[3])
            + array("double","cutoffs",[64]) + array("unsigned char","selection",bytes.fromhex(previous.SELECTION_SHA256)))
        (path/"veto.hpp").write_text(array("int","metric",[geometry.METRICS.index(k) for k,_,_ in lock.TERMS])
            + array("int","ge",[int(op=="ge") for _,op,_ in lock.TERMS])
            + array("double","threshold",[x for _,_,x in lock.TERMS])
            + array("unsigned char","selection_hash",bytes.fromhex(lock.SELECTION_SHA256)))
        objects = []
        for i, folder in enumerate(("three_valleys","local_ripple")):
            obj = path/(folder+".o")
            subprocess.run([*flags,"-I",path,"-c",here.parent/folder/"measure.cpp","-o",obj],check=True)
            subprocess.run(["objcopy","--redefine-sym",f"main=archived_cli_{i}",obj],check=True)
            objects.append(obj)
        subprocess.run([*flags,"-I",path,here/"measure.cpp",*objects,"-l:libcrypto.so.3","-o",path/"measure"],check=True)
        (path/"measure").replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    build(p.parse_args().output)
