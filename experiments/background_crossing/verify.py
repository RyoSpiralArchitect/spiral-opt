"""Check the public source chain, result hashes and optional released archives."""
import argparse
import json
from pathlib import Path
from experiments.flank_reopen.verify import contents,digest,verify as verify_parent
from experiments.background_crossing import HERE


def verify(archives=None):
    result=HERE/"results"
    record=json.loads((result/"run.json").read_text())
    assert digest(HERE.parent/"flank_reopen/results/run.json")==record["parent_run_sha256"]
    assert list(verify_parent())==record["parent_verified_files"]
    sources={p.name for p in HERE.iterdir() if p.is_file() and p.suffix in (".py",".cpp",".hpp",".md")}
    reports={p.name for p in result.iterdir() if p.is_file() and p.name!="run.json"}
    for folder,seen,key in ((HERE,sources,"source_sha256"),(result,reports,"result_sha256")):
        assert seen==set(record[key])
        for name,expected in record[key].items(): assert digest(folder/name)==expected,name
    assets=record["release_assets"]
    assert set(assets)=={"development.tar.zst","confirm-a.tar.zst","confirm-b.tar.zst","SHA256SUMS"}
    sums=result/"SHA256SUMS"
    assert assets["SHA256SUMS"]==dict(bytes=sums.stat().st_size,sha256=digest(sums))
    assert {n:h for h,n in (line.split() for line in sums.read_text().splitlines())}=={n:m["sha256"] for n,m in assets.items() if n.endswith(".zst")}
    if archives:
        for name,meta in assets.items():
            path=archives/name
            assert path.stat().st_size==meta["bytes"] and digest(path)==meta["sha256"],name
            if name.endswith(".zst"): assert contents(path)==record["uncompressed"][name],name
    return len(sources),len(reports)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archives",type=Path)
    print(*verify(p.parse_args().archives))
