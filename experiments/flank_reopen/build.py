"""Build on the byte-verified prior solver, exposing its intermediate flank status."""
import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.affine_finish.common import sha
from experiments.valley_scale import build as previous
from experiments.valley_scale import rules, shoulder

HERE = Path(__file__).resolve().parent


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected parent source at "+old)
    return text.replace(old,new)


def build(target):
    old = previous.HERE
    receipt = json.loads((old/"results/run.json").read_text())
    for name in ("build.py","measure.cpp","shoulder.hpp"):
        assert sha(old/name)==receipt["source_sha256"][str((old/name).relative_to(HERE.parents[1]))]
    rule,cal = rules.locked("selected")
    wing,integrate = shoulder.locked()
    assert rule.kind=="basin" and rule.limits==(2.**-46,) and wing==("one",0,2.**-46) and integrate
    header = previous.inherited()
    header = replace(header,"    Slope slope{};", "    Slope slope{};\n    unsigned char status=255;\n    std::array<double,6> geometry{-1.,-1.,-1.,-1.,-1.,-1.};")
    header = replace(header, "auto profile=short_profile(data,v,features);",
                     """auto profile=short_profile(data,v,features);
    r.status=profile.status;
    std::copy(profile.initial.begin(),profile.initial.end(),r.geometry.begin());
    if(profile.status==4) { r.geometry[4]=profile.runs[1][0]; r.geometry[5]=profile.runs[1][1]; }""")
    header = replace(header, "double width, double depth)", "double width, double depth, bool deformed)")
    header = replace(header, "return std::min({1.-std::exp(-x*x),std::pow(t,2.)-depth,well});", """double bg=1.-std::exp(-x*x);
        if(deformed && std::abs(x)<1.) {
            double z=x*x,h=1.-z;
            bg+=.05*z*z*h*h*h;
        }
        return std::min({bg,std::pow(t,2.)-depth,well});""")
    text=(old/"measure.cpp").read_text()
    observe=text[text.index("struct Row {"):text.index("constexpr char center_tag[]")]
    observe=replace(observe,"Row describe(","std::optional<Row> describe(")
    observe=replace(observe,'require(i>=3 && i+3<255,"eligible flank incomplete");',
                    "if(i<3 || i+3>=255) return std::nullopt;")
    observe=replace(observe,'require(half>0. && relief>0.,"invalid width");',
                    "if(!(steep>0. && half>0. && relief>0.) || !std::isfinite(half) || !std::isfinite(relief)) return std::nullopt;")
    observe=replace(observe,"return {id,slot,result.code","return Row{id,slot,result.code")
    target=target.resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as td:
        folder=Path(td)/"experiments"/"phase_slope"
        folder.mkdir(parents=True)
        for sibling in HERE.parent.iterdir():
            if sibling.is_dir() and sibling.name!="phase_slope":
                (folder.parent/sibling.name).symlink_to(sibling,target_is_directory=True)
        (folder/"inherited.hpp").write_text(header+"\n#include <optional>\n"+observe+
            "\nconstexpr double basin_calibration="+float(cal["basin"]).hex()+";\n"+(old/"shoulder.hpp").read_text())
        (folder/"measure.cpp").write_bytes((HERE/"measure.cpp").read_bytes())
        path=folder/"build.py"
        path.write_bytes((previous.PREVIOUS/"build.py").read_bytes())
        spec=importlib.util.spec_from_file_location("flank_parent_builder",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.build(target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path)
    build(p.parse_args().target)
