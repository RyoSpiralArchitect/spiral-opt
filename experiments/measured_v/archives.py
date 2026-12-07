"""Verify compressed release assets and all of their uncompressed case and commitment streams."""
import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import tarfile
from experiments.affine_finish.common import write_json


def metadata(fp):
    h=hashlib.sha256();n=0
    while block:=fp.read(2**20):
        h.update(block);n+=len(block)
    return dict(bytes=n,sha256=h.hexdigest())


def file_info(path):
    with path.open("rb") as f:
        return metadata(f)


@contextmanager
def archive(path):
    try:
        import zstandard
        def reader(fp): return zstandard.ZstdDecompressor().stream_reader(fp)
    except ImportError:
        from compression import zstd
        def reader(fp): return zstd.ZstdFile(fp,"rb")
    with path.open("rb") as source,reader(source) as decoded,tarfile.open(fileobj=decoded,mode="r|") as f:
        yield f


def expected():
    panels=("confirm-a","confirm-b")
    dev={folder+"/"+p+"."+ext for folder,exts in (("dev",("codes","groups")),("challenge",("queries","cases")))
         for p in panels for ext in exts}
    return {"development.tar.zst":dev,**{p+".tar.zst":{"first/"+p+"."+e for e in ("groups","codes")} for p in panels}}


def inventory(assets, raw=None):
    packed={};unpacked={}
    for name,files in expected().items():
        path=assets/name
        packed[name]=file_info(path);members={}
        with archive(path) as f:
            for item in f:
                assert item.isfile() and item.name in files and item.name not in members
                got=metadata(f.extractfile(item))
                assert got["bytes"]==item.size
                if raw: assert got==file_info(raw/item.name),item.name
                members[item.name]=got
        assert set(members)==files
        unpacked[name]=members
    sums=assets/"SHA256SUMS"
    assert {n:h for h,n in (line.split() for line in sums.read_text().splitlines())}=={n:d["sha256"] for n,d in packed.items()}
    packed["SHA256SUMS"]=file_info(sums)
    return dict(release_assets=packed,uncompressed=unpacked)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("assets",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--raw",type=Path)
    a=p.parse_args();write_json(a.out,inventory(a.assets,a.raw))
