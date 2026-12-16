"""Compose the verified incumbent with an observation-only extension."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType

from experiments.background_crossing import build as crossing
from experiments.measured_v import HERE as measured
from experiments.turnback_v import HERE as parent
from experiments.turnback_v.verify import verify

HERE = Path(__file__).resolve().parent


def build(target):
    verify()
    target = target.resolve()
    target.parent.mkdir(exist_ok=True,parents=True)
    base = (crossing.HERE/"measure.cpp").read_text()
    assert base.count("    std::vector<Point> extras;") == 1
    base = base.split("    std::vector<Point> extras;",1)[0] + "    return out;\n}\n"
    probes = (measured/"measure.cpp").read_text()
    probes = probes[probes.index("Point at("):probes.index("struct Adjust")]
    kernel = (parent/"measure.cpp").read_text().split("struct Center {",1)[0]
    assert kernel.count("fresh_cells[slot]") == 1
    kernel = kernel.replace("fresh_cells[slot]","study_cell(slot)")
    extension = (HERE/"measure.cpp").read_text()
    controls, study = extension.split("// BEGIN STUDY\n")
    with TemporaryDirectory(dir=target.parent) as temp:
        src = Path(temp)
        for name in ("crossing.hpp","guard.hpp"):
            (src/name).symlink_to(crossing.HERE/name)
        (src/"measure.cpp").write_text(base+controls+"namespace turnback {\n"+probes+kernel+"}\n"+study)
        compiler = FunctionType(crossing.build.__code__,vars(crossing) | {"HERE":src})
        compiler(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path)
    build(p.parse_args().target)
