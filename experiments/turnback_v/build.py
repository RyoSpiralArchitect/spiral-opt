"""Compile the verified common parent and its original symmetric V observation geometry."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType

from experiments.background_crossing import build as crossing
from experiments.measured_v import HERE as measured
from experiments.measured_v.verify import verify
from experiments.turnback_v import HERE


def build(target,depth_only=False):
    verify()
    target = target.resolve()
    target.parent.mkdir(exist_ok=True,parents=True)
    # The previous comparator already computes rule 119, both paid endpoints, their
    # grades and the byte stream. Stop before its unrelated background projections.
    base = (crossing.HERE/"measure.cpp").read_text()
    assert base.count("    std::vector<Point> extras;") == 1
    base = base.split("    std::vector<Point> extras;",1)[0] + "    return out;\n}\n"
    probes = (measured/"measure.cpp").read_text()
    probes = probes[probes.index("Point at("):probes.index("struct Adjust")]
    kernel = (HERE/"measure.cpp").read_text()
    if depth_only:
        assert kernel.count("int main(") == 1
        kernel = kernel.split("int main(",1)[0] + (HERE/"depth.cpp").read_text()
    with TemporaryDirectory(dir=target.parent) as temp:
        src = Path(temp)
        for name in ("crossing.hpp","guard.hpp"):
            (src/name).symlink_to(crossing.HERE/name)
        (src/"measure.cpp").write_text(base + "namespace turnback {\n" + probes + kernel)
        compiler = FunctionType(crossing.build.__code__,vars(crossing) | {"HERE":src})
        compiler(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path)
    p.add_argument("--depth-only",action="store_true")
    args = p.parse_args()
    build(args.target,args.depth_only)
