"""Binary case records and the fixed slot populations."""
import struct

from experiments.turnback_v import design

QUERY = struct.Struct("<IBBBB")
ROW = struct.Struct("<IBBBB5d")
LEVELS = (("coarse",1), ("strict",2), ("ultra",3))
FAMILIES = ("linear","quadratic","ripple_decoy")
SLOTS = len(design.CELLS)
# Four parent grades, strict targets, eligible negative responses, distinct old V endpoints.
METRICS = 7
GROUP = struct.Struct("<32s" + "H" * (SLOTS * METRICS))


def populations():
    groups = {"primary":design.PRIMARY, "all":tuple(range(SLOTS))}
    for i, family in enumerate(FAMILIES):
        groups[family] = tuple(s for s,c in enumerate(design.CELLS) if c[1] == i)
    for i,name in enumerate(design.REGIMES):
        groups[name] = tuple(s for s,(tick,f,_,r) in enumerate(design.CELLS) if tick == 1 and f == 0 and r == i)
    return groups


def grade(gap):
    return int(gap <= .01) + int(gap <= .001) + int(gap <= 1e-8)


def record(center, slot, pc, vc, evidence, pgap, vgap):
    return ROW.pack(center,slot,pc,vc,evidence["flags"],evidence["response"],
                    evidence["predicted"],evidence["drop"],pgap,vgap)
