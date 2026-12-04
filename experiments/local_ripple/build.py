"""Link the previously published physical measurement kernel to the registered local gate."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from experiments.local_ripple import geometry, lock
from experiments.local_ripple.prepare import verify_selection


def build(output):
    verify_selection()
    here=Path(__file__).resolve().parent
    previous=here.parent/"three_valleys"
    atom_keys=[geometry.METRICS.index(k) for k,t in lock.ATOMS]
    cutoffs=[t for k,t in lock.ATOMS]
    flags=["g++","-O3","-std=c++20","-fopenmp","-ffp-contract=off","-fno-builtin-pow","-Wall","-Wextra"]
    output=output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        tmp=Path(tmp)
        text=(f"constexpr double radius={lock.RADIUS!r};\n"
              +"constexpr int keys[]={"+",".join(map(str,atom_keys))+"};\n"
              +"constexpr double cutoffs[]={"+",".join(map(str,cutoffs))+"};\n"
              +"constexpr unsigned char selection[]={"+",".join(map(str,bytes.fromhex(lock.SELECTION_SHA256)))+"};\n")
        (tmp/"selected.hpp").write_text(text)
        # Keep the original translation unit and physical solver byte-for-byte intact.
        subprocess.run([*flags,"-c",previous/"measure.cpp","-o",tmp/"fork.o"],check=True)
        subprocess.run(["objcopy","--redefine-sym","main=previous_campaign_cli",tmp/"fork.o"],check=True)
        subprocess.run([*flags,"-I",tmp,here/"measure.cpp",tmp/"fork.o","-l:libcrypto.so.3","-o",tmp/"measure"],check=True)
        (tmp/"measure").replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    build(p.parse_args().output)
