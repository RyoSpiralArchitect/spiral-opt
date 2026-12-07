"""Build the phase runner from the same verified objective and decision routines."""
import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.affine_finish.common import sha
from experiments import bilateral_finish
from experiments.local_ripple.lock import RADIUS
from experiments.long_slope import fine, lock
from experiments.phase_slope import design

def build(target):
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    receipt = json.loads((here.parent/"long_slope/results/run.json").read_text())
    def part(folder, first, after):
        path = here.parent/folder/"measure.cpp"
        assert sha(path) == receipt["source_sha256"][str(path.relative_to(root))]
        source = path.read_text()
        return source[source.index(first):source.index(after, source.index(first))]
    def replace_once(s, old, new):
        assert s.count(old) == 1
        return s.replace(old, new)
    for n in ("cases","solver"):
        file = here.parent/"three_valleys"/(n+".hpp")
        assert sha(file) == receipt["source_sha256"][str(file.relative_to(root))]
    lock.verify()
    b = bilateral_finish.lock.RULE
    assert b == bilateral_finish.geometry.Rule("apex", 1, 1, True, 2**-20, 1-2**-20)
    fine_rule = lock.RULES["fine"]
    options = f"""
constexpr bool sorted_thresholds = true;
constexpr double radius = {RADIUS.hex()};
constexpr int toward_index = 6, away_index = 7;
constexpr double weak_threshold = {b.a.hex()}, strong_threshold = {b.b.hex()};
constexpr double fine_low = {fine.edge(fine_rule.low).hex()}, fine_high = {fine.edge(fine_rule.high).hex()};
constexpr double raw_low = {design.RAW_LOW.hex()}, raw_high = {design.RAW_HIGH.hex()};
"""
    core = part("bilateral_finish","struct Segment {","struct Center {")
    core = replace_once(core,"pay_case(F objective,Bytes& ledger)","pay_case(F objective,Bytes& ledger,int tick)")
    core = replace_once(core,"state.scout(pay);","scout(state,pay,tick);")
    fragments = [
        options,part("three_valleys","void append(Bytes& dest","void measure_case("),
        part("local_ripple","struct Sample {","Bytes local_block(").replace("Features","LocalFeatures"),
        part("veto_finish","Evidence veto_features(","Bytes block_record("),
        core,part("plateau_finish","using FeatureRow=","void plateau_header("),
        part("short_flank","struct Profile {","void short_header(")]
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        tmp = Path(temp)
        (tmp/"paid.hpp").write_text("\n".join(fragments))
        subprocess.run(["g++","-std=c++20","-O3","-fopenmp","-ffp-contract=off","-fno-builtin-pow",
                        "-Wall","-Wextra","-I",tmp,here/"measure.cpp","-l:libcrypto.so.3","-o",tmp/"measure"],check=True)
        (tmp/"measure").replace(target)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    build(p.parse_args().target)
