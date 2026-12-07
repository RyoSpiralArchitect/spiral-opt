"""Stream A in wire order and independently reproduce every binary64 lookup boundary."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import struct
from experiments.affine_finish.common import sha, write_json
from experiments.phase_slope.design import PHASE_TICKS

HEADER = struct.Struct("<IBBBB")
def check(path,lookup,destination):
    bins = defaultdict(list)
    qualifying=0
    with path.open("rb") as stream:
        while rows:=stream.read(104*16384):
            assert len(rows)%104==0
            for pos in range(0,len(rows),104):
                _,pi,cell,code,flags=HEADER.unpack_from(rows,pos)
                if cell//2!=0 or code%4>=2 or (code//4)%4!=2:continue
                assert flags&2
                number=struct.unpack_from("<d",rows,pos+16)[0]
                key=rows[pos+72:pos+104].hex()
                bins[PHASE_TICKS[pi],key].append(number)
                qualifying+=1
    independent={str(t):{} for t in PHASE_TICKS}
    for (phase,key),values in bins.items():
        values.sort()
        independent[str(phase)][key]=[values[0].hex(),values[-1].hex(),len(values)]
    assert independent==json.loads(lookup.read_text())
    write_json(destination, dict(lookup_sha256=sha(lookup),sparse_A_sha256=sha(path),strict_eligible_opportunities=qualifying,
        learned_intervals_by_phase={key:len(v) for key,v in independent.items()},all_hexadecimal_bounds_and_counts_verified=True))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("slopes",type=Path)
    p.add_argument("lookup",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();check(a.slopes,a.lookup,a.output)
