"""Compose the new comparison with the content-verified native parent."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace

from experiments.flank_reopen import build as parent
from experiments.flank_reopen.verify import verify as verify_parent

HERE = Path(__file__).resolve().parent


def inherited():
    text = parent.previous.inherited()
    marker = "Result evaluate("
    text = parent.replace(text, marker, (HERE/"objective.hpp").read_text()+"\n"+marker)
    original = "        double u=(x-p[0])/width, t=(x-p[2])/p[3];"
    return parent.replace(text, original, "        if (landscape.regime) return altered_value(p, family, width, x);\n"+original)


def build(target):
    verify_parent()
    target = target.resolve()
    target.parent.mkdir(exist_ok=True, parents=True)
    upstream = (parent.HERE/"measure.cpp").read_text()
    helpers = upstream[upstream.index("uint32_t evidence("):upstream.index("struct CenterRecord")]
    source = '#include "inherited.hpp"\n' + helpers + (HERE/"crossing.hpp").read_text() + (HERE/"guard.hpp").read_text() + (HERE/"measure.cpp").read_text()
    with TemporaryDirectory(dir=target.parent) as temp:
        experiments = Path(temp)/"experiments"
        here = experiments/"flank_reopen"
        here.mkdir(parents=True)
        for path in parent.HERE.parent.iterdir():
            if path.is_dir() and path.name != here.name:
                (experiments/path.name).symlink_to(path, target_is_directory=True)
        (here/"measure.cpp").write_text(source)
        # Bind only the input paths and extended objective; the parent's compiler verifies its own dependencies.
        upstream_build = SimpleNamespace(HERE=experiments/"valley_scale", PREVIOUS=experiments/"phase_slope", inherited=inherited)
        compile_parent = FunctionType(parent.build.__code__, vars(parent) | {"HERE": here, "previous": upstream_build})
        compile_parent(target)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("target",type=Path)
    build(p.parse_args().target)
