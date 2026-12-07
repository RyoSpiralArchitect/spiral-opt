"""Check the public source/result hashes and optionally verify each released observation stream."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def archive_members(path):
    members={}
    with subprocess.Popen(["zstd","-qdc",path],stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode="r|") as tf:
            for member in tf:
                assert member.isfile() and Path(member.name).name==member.name and member.name not in members
                stream=tf.extractfile(member)
                members[member.name]=dict(bytes=member.size,sha256=hashlib.file_digest(stream,"sha256").hexdigest())
        # tarfile stops at the first padding block. Drain the decompressor before checking its exit status.
        while proc.stdout.read(1024*1024):
            pass
        assert proc.wait()==0
    return members

def verify(archives=None):
    folder=HERE/"results"
    receipt=json.loads((folder/"run.json").read_text())
    for file,sha in receipt["source_sha256"].items(): assert digest(ROOT/file)==sha,file
    for file,sha in receipt["result_sha256"].items(): assert digest(folder/file)==sha,file
    actual={p.name for p in folder.iterdir() if p.is_file() and p.name!="run.json"}
    assert actual==set(receipt["result_sha256"])
    if archives:
        for name,meta in receipt["release_assets"].items():
            path=archives/name
            assert path.stat().st_size==meta["bytes"] and digest(path)==meta["sha256"],name
            if name.endswith(".zst"):
                assert archive_members(path)==receipt["uncompressed"][name],name
    return len(receipt["source_sha256"]),len(actual)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archives",type=Path)
    print(*verify(p.parse_args().archives))
