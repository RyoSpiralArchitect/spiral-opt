"""Verify every member and the complete published asset set."""
import argparse
from pathlib import Path

from experiments.affine_finish.common import write_json
from experiments.measured_v.archives import archive, file_info, metadata
from experiments.turnback_v import design


def expected():
    dev = {folder+"/"+p+"."+ext for folder,ext in (("dev","rows"),("old","queries")) for p in design.PANELS}
    return {"development.tar.zst":dev,
            **{p+".tar.zst":{"first/"+p+"."+e for e in ("groups","rows")} for p in design.PANELS}}


def inventory(assets,raw=None):
    packed, unpacked = {},{}
    for name, files in expected().items():
        path = assets/name
        packed[name] = file_info(path)
        members = {}
        with archive(path) as tar:
            for item in tar:
                assert item.isfile() and item.name in files and item.name not in members
                info = metadata(tar.extractfile(item))
                assert info["bytes"] == item.size
                if raw:
                    assert info == file_info(raw/item.name),item.name
                members[item.name] = info
        assert set(members) == files
        unpacked[name] = members
    sums = assets/"SHA256SUMS"
    assert sums.read_text().splitlines() == [packed[n]["sha256"]+"  "+n for n in sorted(packed)]
    packed["SHA256SUMS"] = file_info(sums)
    return dict(release_assets=packed,uncompressed=unpacked)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--raw",type=Path)
    a = p.parse_args()
    write_json(a.out,inventory(a.assets,a.raw))
