"""Compile the new paired measurement with the verified previous numerical kernel."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from experiments.background_crossing import build as crossing
from experiments.background_crossing.verify import verify

HERE = Path(__file__).resolve().parent


def build(target):
    verify()
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        src = Path(temp)
        for name in ("crossing.hpp", "guard.hpp"):
            (src/name).symlink_to(crossing.HERE/name)
        previous = (crossing.HERE/"measure.cpp").read_text()
        assert previous.count("void history(") == 1
        (src/"measure.cpp").write_text(previous.split("void history(", 1)[0] + (HERE/"measure.cpp").read_text())
        compile_source = FunctionType(crossing.build.__code__, vars(crossing) | {"HERE":src})
        compile_source(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    build(parser.parse_args().target)
