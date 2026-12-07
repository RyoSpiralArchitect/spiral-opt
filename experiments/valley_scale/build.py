"""Compile the verified paid parent with eighth-grid support and a parameterized competitor."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from experiments.affine_finish.common import sha

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "phase_slope"


def inherited():
    source = PREVIOUS/"measure.cpp"
    receipt = json.loads((PREVIOUS/"results/run.json").read_text())["source_sha256"]
    for file in (source, PREVIOUS/"build.py"):
        assert sha(file) == receipt[str(file.relative_to(HERE.parents[1]))]
    text = source.read_text().split("constexpr char center_tag[]",1)[0]
    def replace(old,new):
        nonlocal text
        assert text.count(old) == 1,old
        text = text.replace(old, new)
    replace("std::array<int,4> ticks{0,-1,1,2}", "std::array<int,7> ticks{0,-2,2,4,-3,1,3}")
    replace("double(tick)/4", "double(tick)/8")
    replace("int pi, int cell, Bytes& record)", "int pi, int cell, Bytes& record, double width, double depth)")
    begin = text.index("    double width=cell%2")
    end = text.index("    bool curvature=",begin)
    body = """    Result r;
    r.code=pay_case([&](double x) {
        double u=(x-p[0])/width, t=(x-p[2])/p[3];
        double well=family==0 ? std::abs(u)-1. : u*u-1.;
        if (family==2) well+=p[4]*std::pow(std::sin(p[5]*u),2.);
        return std::min({1.-std::exp(-x*x),std::pow(t,2.)-depth,well});
    },record,ticks[pi]);
"""
    return text[:begin]+body+text[end:]


def build(target, anchors=False):
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        experiments = Path(temp)/"experiments"
        folder = experiments/"phase_slope"
        folder.mkdir(parents=True)
        for other in HERE.parent.iterdir():
            if other.is_dir() and other.name != "phase_slope":
                (experiments/other.name).symlink_to(other, target_is_directory=True)
        shutil.copyfile(PREVIOUS/"build.py", folder/"build.py")
        header = inherited()
        source = (HERE/"measure.cpp").read_text()
        if anchors:
            shutil.copyfile(HERE/"shoulder.hpp", folder/"shoulder.hpp")
            header = header.replace("Result evaluate(", "bool changed_background=false;\nResult evaluate(")
            original = "return std::min({1.-std::exp(-x*x),std::pow(t,2.)-depth,well});"
            assert header.count(original) == 1
            header = header.replace(original, """double bg=1.-std::exp(-x*x);
        if(changed_background && std::abs(x)<1.) {
            double z=x*x, h=1.-z;
            bg+=.05*z*z*h*h*h;
        }
        return std::min({bg,std::pow(t,2.)-depth,well});""")
            source = source.replace("const auto cells=[]", "auto cells=[]")
            source = '#define main valley_scale_original_main\n' + source + '\n#undef main\n' + (HERE/"anchor_measure.cpp").read_text()
        (folder/"inherited.hpp").write_text(header)
        (folder/"measure.cpp").write_text(source)
        spec = importlib.util.spec_from_file_location("valley_scale_native_build", folder/"build.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.build(target)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("target", type=Path)
    args.add_argument("--anchors", action="store_true")
    opt=args.parse_args()
    build(opt.target,opt.anchors)
