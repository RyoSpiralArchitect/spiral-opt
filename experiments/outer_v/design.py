"""An ordered, finite family on the unclaimed part of offset rule 84."""
from dataclasses import dataclass
from itertools import product

TURNS = ("any","flip","same")
CAPS = (None,1/8,1/32,1/128,1/512,2**-16,0.)
BENDS = (None,0.,1/64,1/32,1/16,1/8,1/4)
CROSS = (None,1/4,1/8,1/16,1/32,1/64,1/256)
ASYMMETRY = (0.,1/64,1/32,1/16,1/8,1/4)
PRIORS = (("none",0.),("scaled",2**-46),("raw",2**-46),("scaled",2**-24),("raw",2**-24))


@dataclass(frozen=True)
class Gate:
    turn: str
    cap: float | None
    bend: float | None
    cross: float | None
    asymmetry: float
    prior: tuple

    def accepts(self,f):
        if not f:
            return False
        return ((self.turn=="any" or self.turn==f["turn"]) and
                (self.cap is None or f["cap"]<=self.cap) and
                (self.bend is None or f["bend"]>=self.bend) and
                (self.cross is None or f["cross"]<=self.cross) and
                f["asymmetry"]>=self.asymmetry and
                (self.prior[0]=="none" or f[self.prior[0]]<=self.prior[1]))

    def complexity(self):
        return sum((self.turn!="any",self.cap is not None,self.bend is not None,
                    self.cross is not None,self.asymmetry>0,self.prior[0]!="none"))


RULES = (None,*(Gate(*v) for v in product(TURNS,CAPS,BENDS,CROSS,ASYMMETRY,PRIORS)))


def matched(i,**changes):
    from dataclasses import replace
    return RULES.index(replace(RULES[i],**changes))


def accept(i,f):
    return bool(i and RULES[i].accepts(f))
