"""Fresh nonconvex functions; optimizer never receives this metadata."""
from __future__ import annotations
from decimal import Decimal, localcontext, ROUND_CEILING
import math
import numpy as np

GENERATOR_SEED=202611051801
CONDITIONS=('near_coarse','near_fine','far_coarse','far_fine')

def generate(n_blocks=16):
    rng=np.random.default_rng(GENERATOR_SEED)
    def draw(a,b):return f'{rng.uniform(a,b):.8f}'
    tasks=[]
    for block in range(n_blocks):
        base=dict(q=draw(.008,.018),A0=draw(.8,1.2),s0=draw(.9,1.4),s=draw(.55,.90),D=draw(1.8,2.2),
                  amplitudes=[draw(.06,.12) for _ in range(4)],frequencies=[draw(1.5,5.) for _ in range(4)],
                  phases=[draw(-math.pi,math.pi) for _ in range(4)])
        sign=int(rng.choice([-1,1]))
        positions={'near':str(sign*Decimal(draw(2.5,3.5))), 'far':str(sign*Decimal(draw(8,12)))}
        for condition in CONDITIONS:
            distance,roughness=condition.split('_')
            p=dict(base,block=block,condition=condition,name=f'b{block:02d}_{condition}',mu=positions[distance])
            p['frequencies']=[str(Decimal(k)*(6 if roughness=='fine' else 1)) for k in base['frequencies']]
            with localcontext() as c:
                c.prec=80
                q,mu=Decimal(p['q']),Decimal(p['mu'])
                A=Decimal(p['D'])+q*mu**2
                p['A']=str(A)
                p['floor']=str(-Decimal(p['A0'])-A-sum(map(Decimal,p['amplitudes'])))
                c.rounding=ROUND_CEILING
                M=2*q+2*Decimal(p['A0'])/Decimal(p['s0'])**2+2*A/Decimal(p['s'])**2
                M+=sum(Decimal(a)*Decimal(k)**2 for a,k in zip(p['amplitudes'],p['frequencies']))
                # Strict positive cushion, not relied on to fix floating computations.
                p['curvature_bound']=str(M+Decimal('1e-40'))
            tasks.append(p)
    return tasks

class Function:
    def __init__(self,p):
        self.p=p
        self.q=float(p['q']);self.A0=float(p['A0']);self.s0=float(p['s0']);self.s=float(p['s'])
        self.mu=float(p['mu']);self.A=float(p['A'])
        self.terms=list(zip(map(float,p['amplitudes']),map(float,p['frequencies']),map(float,p['phases'])))
    def __call__(self,x):
        x=float(x);t0=x/self.s0;t=(x-self.mu)/self.s
        return self.q*x*x-self.A0*math.exp(-t0*t0)-self.A*math.exp(-t*t)+sum(a*math.sin(k*(x-self.mu)+ph) for a,k,ph in self.terms)
    def gradient(self,x):
        t0=x/self.s0;t=(x-self.mu)/self.s
        return 2*self.q*x+2*self.A0*t0/self.s0*math.exp(-t0*t0)+2*self.A*t/self.s*math.exp(-t*t)+sum(a*k*math.cos(k*(x-self.mu)+ph) for a,k,ph in self.terms)
    def hessian(self,x):
        t0=x/self.s0;t=(x-self.mu)/self.s
        return 2*self.q+2*self.A0/self.s0**2*(1-2*t0*t0)*math.exp(-t0*t0)+2*self.A/self.s**2*(1-2*t*t)*math.exp(-t*t)-sum(a*k*k*math.sin(k*(x-self.mu)+ph) for a,k,ph in self.terms)

def interval_fun(p):
    def fun(iv,x):
        q,A0,s0,A,s,mu=[iv.mpf(p[n]) for n in ('q','A0','s0','A','s','mu')]
        z=q*x*x-A0*iv.exp(-(x/s0)**2)-A*iv.exp(-((x-mu)/s)**2)
        for a,k,ph in zip(p['amplitudes'],p['frequencies'],p['phases']):
            z+=iv.mpf(a)*iv.sin(iv.mpf(k)*(x-mu)+iv.mpf(ph))
        return z
    return fun
