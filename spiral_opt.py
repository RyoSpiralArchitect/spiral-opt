"""Spiral Opt 0.15: preserved core plus explicit global/local contract integration.

Public API:
    minimize_1d: v0.11-compatible bounded global-search heuristic (standard).
    polish_2d: budgeted local rank-compression experiment, NOT global search.

Runtime dependencies: Python standard library, NumPy, SciPy only.
No prior project directory, benchmark, reference solution, sys.path modification,
or dynamically evaluated embedded module is needed. Experimental methods are
explicit options; L-BFGS-B stays the default. No global certificate is claimed.
The 1D block is statically extracted with source-qualified private names to
preserve original arithmetic, query order, accounting and RNG streams.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, field
from itertools import product
from typing import Callable
import copy
import hashlib
import json
import math
import warnings
import numpy as np
from scipy.optimize import minimize, OptimizeWarning

__version__ = "0.15.0"



# ========================================================================
# 1D: raw
# ========================================================================

_raw_FD_H = 1e-05

class _raw_BudgetExhausted(Exception):
    """Raised BEFORE an objective call would exceed its budget."""

class _raw_Ledger:
    """All calls count, including duplicates, FD probes and rejected proposals.

    best_* is an external anytime archive, never fed back to a contestant.
    No caching is used to discount repeated objective calls.
    """

    def __init__(self, fun, budget):
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError('budget must be a positive integer')
        self._fun = fun
        self.budget = budget
        self.nfev = 0
        self.njev = 0
        self.best_x = None
        self.best_f = math.inf
        self.improvements = []
        self.points = set()
        self.phase = 'initial'
        self.counts = Counter()
        self.events = []
        self.current_x = None
        self.current_f = None

    def __call__(self, x):
        if self.nfev >= self.budget:
            raise _raw_BudgetExhausted
        array = np.asarray(x, dtype=float)
        if array.size != 1:
            raise ValueError('this first benchmark is scalar only')
        x = float(array.reshape(-1)[0])
        if not math.isfinite(x):
            raise FloatingPointError('nonfinite query point')
        self.nfev += 1
        self.counts[self.phase] += 1
        self.points.add(x)
        fx = float(self._fun(x))
        if not math.isfinite(fx):
            raise FloatingPointError('nonfinite objective value')
        if fx < self.best_f:
            self.best_x, self.best_f = (x, fx)
            self.improvements.append([self.nfev, x, fx, self.phase])
        return fx

    def gradient(self, x):
        self.njev += 1
        x = float(np.asarray(x).reshape(-1)[0])
        phase = self.phase
        self.phase = phase + '/fd'
        try:
            g = (self(x + _raw_FD_H) - self(x - _raw_FD_H)) / (2 * _raw_FD_H)
        finally:
            self.phase = phase
        return np.array([g])

    def event(self, kind, **kwargs):
        self.events.append({'kind': kind, 'nfev': self.nfev, **kwargs})


# ========================================================================
# 1D: box
# ========================================================================

_R0, _GROWTH, _GOLDEN_TOL = (2.0, 2.5, 1e-05)

class _box_Ledger(_raw_Ledger):

    def __init__(self, fun, budget, bounds=None):
        super().__init__(fun, budget)
        self.bounds = bounds
        self.query_hash = hashlib.sha256()
        self.blocked_postbudget = 0
        self.outside_requests = 0
        self.max_abs_x = 0.0

    def __call__(self, x):
        xx = float(np.asarray(x).reshape(-1)[0])
        if self.bounds is not None and (not self.bounds[0] <= xx <= self.bounds[1]):
            self.outside_requests += 1
            raise ValueError('contestant requested a point outside common bounds')
        value = super().__call__(x)
        self.query_hash.update(np.asarray([xx, value], dtype='<f8').tobytes())
        self.max_abs_x = max(self.max_abs_x, abs(xx))
        return value

    def gradient(self, x):
        if self.bounds is None:
            return super().gradient(x)
        self.njev += 1
        x = float(np.asarray(x).reshape(-1)[0])
        a, b = self.bounds
        xm, xp = (max(a, x - _raw_FD_H), min(b, x + _raw_FD_H))
        phase = self.phase
        self.phase = phase + '/fd'
        try:
            return np.array([(self(xp) - self(xm)) / (xp - xm)])
        finally:
            self.phase = phase

def _box_golden_nominal_calls(radius):
    """Exact-arithmetic call count for legacy golden: 2 seeds + n shrinks + final.

    At the radii reached by golden within this experiment this matches observed
    costs (tested). It is a nominal, not a floating-point pathwise, equality.
    """
    if radius <= 0 or not math.isfinite(radius):
        raise ValueError('radius must be positive and finite')
    n = max(0, math.ceil(math.log(radius / _GOLDEN_TOL) / -math.log((math.sqrt(5) - 1) / 2)))
    return 3 + min(300, n)


# ========================================================================
# 1D: sched
# ========================================================================

@dataclass(frozen=True)
class _sched_Config:
    r0: float = 2.0
    growth: float = 2.5
    clock_calls: int = 256
    fd_relative: float = 1e-05
    n_tickets: int = 4
    polish_fraction: float = 0.125
    event_improvement: float = 1e-05
    event_continue: float = 0.0001
    event_warmup_fraction: float = 0.125
    event_cooldown_fraction: float = 0.0625

class _sched_SliceExhausted(Exception):
    pass

class _sched_Ledger(_box_Ledger):

    def __init__(self, fun: Callable[[float], float], budget: int, bounds=None, *, relative: bool=True, fd_relative: float=1e-05):
        super().__init__(fun, budget, bounds)
        self.limit = budget
        self.relative = relative
        self.fd_relative = fd_relative
        self.fd_collapses = 0
        self.fd_representability_fixes = 0
        self.fd_nonfinite = 0
        self.slice_best_x = None
        self.slice_best_f = math.inf

    def __call__(self, x):
        if self.nfev >= self.limit:
            raise _sched_SliceExhausted
        xx = float(np.asarray(x).reshape(-1)[0])
        v = super().__call__(xx)
        if v < self.slice_best_f:
            self.slice_best_x, self.slice_best_f = (xx, v)
        return v

    def begin_slice(self, limit: int):
        self.limit = min(self.budget, int(limit))
        self.slice_best_x, self.slice_best_f = (None, math.inf)

    def gradient(self, x):
        self.njev += 1
        x = float(np.asarray(x).reshape(-1)[0])
        h = self.fd_relative * (max(1.0, abs(x)) if self.relative else 1.0)
        xm, xp = (x - h, x + h)
        if self.bounds is not None:
            xm, xp = (max(self.bounds[0], xm), min(self.bounds[1], xp))
        if self.relative:
            if xm == x and (self.bounds is None or x > self.bounds[0]):
                xm = math.nextafter(x, -math.inf)
                self.fd_representability_fixes += 1
            if xp == x and (self.bounds is None or x < self.bounds[1]):
                xp = math.nextafter(x, math.inf)
                self.fd_representability_fixes += 1
        self.fd_collapses += int(xp == xm)
        if self.relative and (not (math.isfinite(xm) and math.isfinite(xp) and (xp > xm))):
            raise FloatingPointError('finite-difference stencil is not representable')
        phase = self.phase
        self.phase = phase + '/fd'
        try:
            fp, fm = (self(xp), self(xm))
            den = xp - xm if self.relative or self.bounds is not None else 2 * h
            g = (fp - fm) / den
            if not math.isfinite(g):
                self.fd_nonfinite += 1
                raise FloatingPointError('nonfinite finite-difference estimate')
            return np.array([g])
        finally:
            self.phase = phase

def _sched_radius_at(nfev: int, cfg: _sched_Config) -> float:
    """Same radius at the same charged evaluation count, not same cycle."""
    r = cfg.r0 * cfg.growth ** (nfev / cfg.clock_calls)
    if not math.isfinite(r):
        raise FloatingPointError('radius overflow')
    return r

def _sched_short_local(ev: _sched_Ledger, x: float) -> float:
    """The declared legacy 5-step, damped positive-curvature 1D BFGS update."""
    ev.phase = 'explore_local'
    H = 1.0
    for _ in range(5):
        g = float(ev.gradient(x)[0])
        if abs(g) < 1e-06:
            break
        xn = x - 0.1 * H * g
        if ev.bounds is not None:
            xn = min(ev.bounds[1], max(ev.bounds[0], xn))
        gn = float(ev.gradient(xn)[0])
        s, y = (xn - x, gn - g)
        if abs(y) > 1e-08 and s * y > 0:
            H = s / y
        x = xn
    fx = ev(x)
    ev.current_x, ev.current_f = (x, fx)
    return x

def _sched_full_local(ev: _sched_Ledger, x: float, phase: str) -> dict:
    ev.phase = phase
    opts = {'maxiter': 100, 'gtol': 1e-06}
    if ev.bounds is None:
        r = minimize(ev, [x], method='BFGS', jac=ev.gradient, options=opts)
    else:
        opts.update(ftol=1e-12)
        r = minimize(ev, [x], method='L-BFGS-B', jac=ev.gradient, bounds=[ev.bounds], options=opts)
    ev.current_x, ev.current_f = (float(r.x[0]), float(r.fun))
    return {'native_success': bool(r.success), 'nit': int(r.nit), 'message': str(r.message)}


# ========================================================================
# 1D: state
# ========================================================================

_state_BOX = (-16.0, 16.0)

class _state_Ledger(_sched_Ledger):
    """Exact underlying evaluator, with a query log added without new f calls."""

    def __init__(self, fun: Callable, budget: int, bounds=_state_BOX):
        super().__init__(fun, budget, bounds)
        self.queries = []

    def __call__(self, x):
        val = super().__call__(x)
        self.queries.append([float(np.asarray(x).reshape(-1)[0]), val, self.phase])
        return val

    def clone(self):
        child = object.__new__(type(self))
        for name, value in self.__dict__.items():
            if name == '_fun':
                setattr(child, name, value)
            elif name == 'query_hash':
                setattr(child, name, value.copy())
            else:
                setattr(child, name, copy.deepcopy(value))
        return child

@dataclass
class _state_State:
    ev: _state_Ledger
    x: float
    signs: np.random.Generator
    distances: np.random.Generator
    cfg: _sched_Config = field(default_factory=_sched_Config)
    remaining: int = 4
    ticket: int = 32
    finalizing: bool = False
    cycles: int = 0
    last_polish_best: float = math.inf
    last_polish_n: int = 0
    last_gain: float = 0.0
    last_used_cap: bool = False
    sessions: list = field(default_factory=list)

    def clone(self):
        out = copy.copy(self)
        out.ev = self.ev.clone()
        out.signs = copy.deepcopy(self.signs)
        out.distances = copy.deepcopy(self.distances)
        out.sessions = copy.deepcopy(self.sessions)
        return out

    def metadata(self):
        e = self.ev
        return dict(nfev=e.nfev, x=self.x, best_x=e.best_x, best_f=e.best_f, remaining=self.remaining, ticket=self.ticket, finalizing=self.finalizing, cycles=self.cycles, last_polish_best=self.last_polish_best, last_polish_n=self.last_polish_n, last_gain=self.last_gain, last_used_cap=self.last_used_cap, signs=copy.deepcopy(self.signs.bit_generator.state), distances=copy.deepcopy(self.distances.bit_generator.state), query_prefix_sha256=e.query_hash.hexdigest(), phase_counts=dict(e.counts), sessions=copy.deepcopy(self.sessions), current_x=e.current_x, current_f=e.current_f, next_radius=_sched_radius_at(e.nfev, self.cfg))

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.metadata(), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def _state_polish(s: _state_State, reason: str):
    if s.remaining <= 0:
        raise ValueError('no polish ticket remains')
    e = s.ev
    n0, f0, x0 = (e.nfev, e.best_f, e.best_x)
    prefix = e.query_hash.hexdigest()
    e.begin_slice(n0 + s.ticket)
    info = {'native_success': False, 'message': 'slice_exhausted'}
    try:
        info = _sched_full_local(e, x0, 'polish')
    except _sched_SliceExhausted:
        pass
    calls = e.nfev - n0
    s.last_gain = (f0 - e.best_f) / max(1.0, abs(f0))
    s.last_used_cap = calls == s.ticket
    s.last_polish_n, s.last_polish_best = (e.nfev, e.best_f)
    s.x = e.best_x
    s.sessions.append(dict(n_start=n0, n_end=e.nfev, cap=s.ticket, calls=calls, before_f=f0, after_f=e.best_f, start_x=x0, end_best_x=s.x, reason=reason, relative_gain=s.last_gain, query_prefix_start=prefix, query_prefix_end=e.query_hash.hexdigest(), **info))
    s.remaining -= 1
    e.begin_slice(e.budget)

def _state_result(s: _state_State, *, include_queries=True):
    e = s.ev
    return dict(nfev=e.nfev, njev=e.njev, best_x=e.best_x, best_f=e.best_f, final_x=s.x, query_sha256=e.query_hash.hexdigest(), phase_counts=dict(e.counts), improvements=e.improvements, polish_sessions=s.sessions, polish_calls=sum((z['calls'] for z in s.sessions)), tickets_remaining=s.remaining, fd_collapses=e.fd_collapses, outside_requests=e.outside_requests, max_abs_x=e.max_abs_x, cycles=s.cycles, **{'queries': e.queries} if include_queries else {})


# ========================================================================
# 1D: proposal
# ========================================================================

_proposal_METHODS = ('legacy', 'grow33', 'full33', 'medium33', 'no_small33', 'mix33', 'no_full33')

_proposal_BOX = (-16.0, 16.0)

_proposal_K = 33

def _proposal_scale_label(method: str, index: int, rotation: int=0) -> str:
    if method not in _proposal_METHODS:
        raise ValueError('unknown proposal method')
    if method in ('legacy', 'grow33'):
        return 'growing'
    if method == 'full33':
        return 'full'
    if method == 'medium33':
        return 'medium'
    label = ('small', 'medium', 'full')[(index + rotation) % 3]
    if method == 'no_full33' and label == 'full':
        return 'medium'
    return 'full' if method == 'no_small33' and label == 'small' else label

def _proposal_offered_radius(label: str, width: float, growing: float) -> float:
    if label == 'growing':
        return growing
    if label == 'small':
        return width / 64
    if label == 'medium':
        return width / 8
    if label == 'full':
        return width
    raise ValueError('unknown scale label')

def _proposal_create(fun: Callable[[float], float], seed: int, budget: int, bounds=_proposal_BOX, x0=0.0) -> _state_State:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 64:
        raise ValueError('budget must be an integer >=64')
    if not callable(fun):
        raise TypeError('objective must be callable')
    if len(bounds) != 2:
        raise ValueError('exactly two bounds required')
    a, b = map(float, bounds)
    if not (math.isfinite(a) and math.isfinite(b) and (a < b) and math.isfinite(b - a)):
        raise ValueError('finite ordered bounds with finite width required')
    if not math.isfinite(x0) or not a <= x0 <= b:
        raise ValueError('x0 outside bounds')
    ev = _state_Ledger(fun, budget, (a, b))
    ev(float(x0))
    return _state_State(ev, float(x0), np.random.default_rng(seed), np.random.default_rng(seed + 2000003), ticket=budget // 8 // 4)

def _proposal_propose(s: _state_State, method: str, rotation: int, logs: list) -> float:
    """All 33-call arms share signed direction and uniform-distance streams.

    'Full' is the full AVAILABLE segment in the randomly chosen direction,
    not a uniform draw over the entire two-sided box. This preserves the
    inherited direction selection and boundary rule in every arm.
    """
    e = s.ev
    x = s.x
    a, b = e.bounds
    width = b - a
    direction = float(s.signs.choice([-1, 1]))
    available = b - x if direction > 0 else x - a
    if available <= 0:
        direction = -direction
        available = b - x if direction > 0 else x - a
    if not available > 0:
        raise FloatingPointError('empty directional interval')
    grow = _sched_radius_at(e.nfev, s.cfg)
    planned = _box_golden_nominal_calls(min(grow, available)) if method == 'legacy' else _proposal_K
    row = dict(n_start=e.nfev, base=x, direction=direction, available=available, growing_radius=grow, planned=planned, rotation=rotation, n_end=e.nfev, actual=0, complete=False, winner_scale=None, winner_x=None)
    logs.append(row)
    e.phase = 'proposal_randomK'
    bx, bf, win = (None, math.inf, None)
    try:
        for j in range(planned):
            label = _proposal_scale_label(method, j, rotation)
            r = min(_proposal_offered_radius(label, width, grow), available)
            xx = x + direction * float(s.distances.uniform(0.0, r))
            xx = min(b, max(a, xx))
            fx = e(xx)
            if fx < bf:
                bx, bf, win = (xx, fx, label)
        e.current_x, e.current_f = (bx, bf)
        row['complete'] = True
        return bx
    finally:
        row.update(n_end=e.nfev, actual=e.nfev - row['n_start'], winner_scale=win, winner_x=bx)


# ========================================================================
# 1D: base
# ========================================================================

_base_POLISHERS = ('lbfgsb', 'projected_gradient', 'absolute_curvature')

@dataclass(frozen=True)
class _base_PolishConfig:
    curvature_floor: float = 0.001
    curvature_relative_step: float = float(np.finfo(float).eps ** 0.25)
    radius_fraction: float = 1 / 8
    gtol: float = 1e-06
    ftol: float = 1e-12
    armijo: float = 0.0001
    shrink: float = 0.5
    max_backtracks: int = 20
    max_iter: int = 100

    def __post_init__(self):
        for key in ('curvature_floor', 'curvature_relative_step', 'radius_fraction', 'gtol', 'ftol'):
            v = getattr(self, key)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f'{key} must be positive and finite')
        if not 0 < self.armijo < 1 or not 0 < self.shrink < 1:
            raise ValueError('invalid line-search settings')
        for key in ('max_backtracks', 'max_iter'):
            v = getattr(self, key)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f'invalid {key}')

_base_DEFAULT = _base_PolishConfig()

def _base_clip(x: float, a: float, b: float) -> float:
    return min(b, max(a, x))

def _base_quadratic_step(x: float, g: float, metric: float, bounds, delta: float) -> float:
    """Exact 1D minimizer of g*d + metric*d**2/2 on feasible step interval."""
    a, b = bounds
    if not all((math.isfinite(z) for z in (x, g, metric, a, b, delta))) or metric <= 0 or delta <= 0 or (not a <= x <= b) or (not a < b):
        raise ValueError('invalid scalar convex subproblem')
    lo, hi = (max(a - x, -delta), min(b - x, delta))
    return _base_clip(-g / metric, lo, hi)

def _base_curvature_stencil(x: float, bounds, relative_step: float):
    a, b = bounds
    if not a <= x <= b or not a < b or (not relative_step > 0):
        raise ValueError('invalid stencil')
    h = min(relative_step * max(1.0, abs(x)), (b - a) / 4)
    if x - h >= a and x + h <= b:
        x1, x2 = (x - h, x + h)
    elif b - x >= x - a:
        x1, x2 = (x + h, x + 2 * h)
    else:
        x1, x2 = (x - h, x - 2 * h)
    if not a <= x1 <= b or not a <= x2 <= b or x1 == x or (x2 == x) or (x1 == x2):
        raise FloatingPointError('curvature stencil not representable within bounds')
    return (float(x1), float(x2))

def _base_estimate_curvature(ev, x: float, fx: float, cfg: _base_PolishConfig=_base_DEFAULT) -> tuple[float, tuple[float, float]]:
    x1, x2 = _base_curvature_stencil(x, ev.bounds, cfg.curvature_relative_step)
    phase = ev.phase
    ev.phase = 'polish/curvature'
    try:
        f1, f2 = (ev(x1), ev(x2))
    finally:
        ev.phase = phase
    hess = 2 * ((f2 - fx) / (x2 - x) - (f1 - fx) / (x1 - x)) / (x2 - x1)
    if not math.isfinite(hess):
        raise FloatingPointError('nonfinite curvature estimate')
    return (float(hess), (x1, x2))

def _base_local_model_solve(ev, x: float, kind: str, cfg: _base_PolishConfig, trace: list) -> dict:
    if kind not in _base_POLISHERS[1:]:
        raise ValueError('unknown custom polisher')
    ev.phase = 'polish'
    x = float(x)
    fx = ev(x)
    a, b = ev.bounds
    delta = (b - a) * cfg.radius_fraction
    accepted = 0

    def finish(success, message):
        ev.current_x, ev.current_f = (x, fx)
        return dict(native_success=success, nit=accepted, message=message)
    for it in range(cfg.max_iter):
        g = float(ev.gradient(x)[0])
        pg = abs(x - _base_clip(x - g, a, b))
        row = dict(iteration=it, x=x, fx=fx, g=g, projected_gradient=pg, hessian=None, metric=1.0, trials=[], accepted=False)
        trace.append(row)
        if pg <= cfg.gtol:
            return finish(True, 'projected_gradient_tolerance')
        metric = 1.0
        if kind == 'absolute_curvature':
            hess, points = _base_estimate_curvature(ev, x, fx, cfg)
            metric = max(abs(hess), cfg.curvature_floor)
            row.update(hessian=hess, curvature_points=list(points), metric=metric, floor_active=abs(hess) < cfg.curvature_floor)
        d = _base_quadratic_step(x, g, metric, (a, b), delta)
        row.update(direction=d, model_value=g * d + 0.5 * metric * d * d)
        if d == 0:
            return finish(False, 'zero_representable_step')
        old = fx
        alpha = 1.0
        accepted_step = False
        for j in range(cfg.max_backtracks):
            candidate = _base_clip(x + alpha * d, a, b)
            if candidate == x:
                return finish(False, 'line_search_precision_limit')
            rhs = fx + cfg.armijo * g * (candidate - x)
            ev.phase = 'polish/line_search'
            try:
                fc = ev(candidate)
            finally:
                ev.phase = 'polish'
            good = fc <= rhs
            row['trials'].append(dict(x=candidate, fx=fc, alpha=alpha, armijo_rhs=rhs, accepted=good, nfev=ev.nfev))
            if good:
                x, fx = (candidate, fc)
                accepted += 1
                accepted_step = True
                row['accepted'] = True
                break
            alpha *= cfg.shrink
        if not accepted_step:
            return finish(False, 'line_search_failed')
        if (old - fx) / max(1.0, abs(old), abs(fx)) <= cfg.ftol:
            return finish(True, 'relative_function_tolerance')
    return finish(False, 'max_iterations')

def _base_polish_dispatch(state, reason: str, kind: str, cfg: _base_PolishConfig=_base_DEFAULT):
    """Identical ticket accounting, incumbent reset, refund and archive semantics."""
    if kind not in _base_POLISHERS:
        raise ValueError('unknown polisher')
    if kind == 'lbfgsb':
        _state_polish(state, reason)
        return
    if state.remaining <= 0:
        raise ValueError('no polishing ticket')
    ev = state.ev
    n0, f0, x0 = (ev.nfev, ev.best_f, ev.best_x)
    prefix = ev.query_hash.hexdigest()
    ev.begin_slice(n0 + state.ticket)
    trace = []
    info = dict(native_success=False, message='slice_exhausted')
    try:
        info = _base_local_model_solve(ev, x0, kind, cfg, trace)
    except _sched_SliceExhausted:
        pass
    calls = ev.nfev - n0
    state.last_gain = (f0 - ev.best_f) / max(1.0, abs(f0))
    state.last_used_cap = calls == state.ticket
    state.last_polish_n, state.last_polish_best = (ev.nfev, ev.best_f)
    state.x = ev.best_x
    state.sessions.append(dict(n_start=n0, n_end=ev.nfev, cap=state.ticket, calls=calls, before_f=f0, after_f=ev.best_f, start_x=x0, end_best_x=state.x, reason=reason, relative_gain=state.last_gain, query_prefix_start=prefix, query_prefix_end=ev.query_hash.hexdigest(), local_trace=trace, **info))
    state.remaining -= 1
    ev.begin_slice(ev.budget)


# ========================================================================
# 1D: warm
# ========================================================================

def _warm_local_model_solve(ev, x: float, kind: str, cfg: _base_PolishConfig, trace: list) -> dict:
    if kind not in _base_POLISHERS[1:]:
        raise ValueError('unknown custom polisher')
    ev.phase = 'polish'
    x = float(x)
    fx = ev(x)
    a, b = ev.bounds
    delta = (b - a) * cfg.radius_fraction
    accepted = 0
    alpha = 1.0

    def finish(success, message):
        ev.current_x, ev.current_f = (x, fx)
        return dict(native_success=success, nit=accepted, message=message)
    for it in range(cfg.max_iter):
        g = float(ev.gradient(x)[0])
        pg = abs(x - _base_clip(x - g, a, b))
        row = dict(iteration=it, x=x, fx=fx, g=g, projected_gradient=pg, hessian=None, metric=1.0, trials=[], accepted=False)
        trace.append(row)
        if pg <= cfg.gtol:
            return finish(True, 'projected_gradient_tolerance')
        metric = 1.0
        if kind == 'absolute_curvature':
            hess, points = _base_estimate_curvature(ev, x, fx, cfg)
            metric = max(abs(hess), cfg.curvature_floor)
            row.update(hessian=hess, curvature_points=list(points), metric=metric, floor_active=abs(hess) < cfg.curvature_floor)
        d = _base_quadratic_step(x, g, metric, (a, b), delta)
        row.update(direction=d, model_value=g * d + 0.5 * metric * d * d)
        if d == 0:
            return finish(False, 'zero_representable_step')
        old = fx
        accepted_step = False
        for j in range(cfg.max_backtracks):
            candidate = _base_clip(x + alpha * d, a, b)
            if candidate == x:
                return finish(False, 'line_search_precision_limit')
            rhs = fx + cfg.armijo * g * (candidate - x)
            ev.phase = 'polish/line_search'
            try:
                fc = ev(candidate)
            finally:
                ev.phase = 'polish'
            good = fc <= rhs
            row['trials'].append(dict(x=candidate, fx=fc, alpha=alpha, armijo_rhs=rhs, accepted=good, nfev=ev.nfev))
            if good:
                x, fx = (candidate, fc)
                accepted += 1
                accepted_step = True
                row['accepted'] = True
                break
            alpha *= cfg.shrink
        if not accepted_step:
            return finish(False, 'line_search_failed')
        if (old - fx) / max(1.0, abs(old), abs(fx)) <= cfg.ftol:
            return finish(True, 'relative_function_tolerance')
    return finish(False, 'max_iterations')


# ========================================================================
# 1D: reuse
# ========================================================================

_reuse_POLISHERS = ('lbfgsb', 'absolute_curvature', 'initial_fixed', 'secant_reuse', 'pg_warm')

_reuse_CUSTOM = ('absolute_curvature', 'initial_fixed', 'secant_reuse')

@dataclass(frozen=True)
class _reuse_ReuseConfig(_base_PolishConfig):
    secant_min_relative_step: float = float(np.sqrt(np.finfo(float).eps))

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.secant_min_relative_step) or self.secant_min_relative_step <= 0:
            raise ValueError('secant_min_relative_step must be positive and finite')

_reuse_DEFAULT = _reuse_ReuseConfig()

def _reuse_secant_metric(x: float, g: float, prev_x: float, prev_g: float, metric: float, cfg=_reuse_DEFAULT):
    """No new f calls. Invalid/tiny displacement retains the previous metric.

    The guard only addresses representability/amplification, NOT a bound on FD
    truncation error. |y/s| averages curvature along the previous accepted move.
    """
    s = x - prev_x
    y = g - prev_g
    guard = cfg.secant_min_relative_step * max(1.0, abs(x), abs(prev_x))
    info = dict(secant_s=s, secant_y=y, secant_guard=guard, secant_raw=None, metric_source='retained_small_step')
    if abs(s) <= guard:
        return (metric, info)
    h = y / s
    if not math.isfinite(h):
        info['metric_source'] = 'retained_nonfinite'
        return (metric, info)
    out = max(abs(h), cfg.curvature_floor)
    info.update(secant_raw=h, metric_source='secant', floor_active=abs(h) < cfg.curvature_floor)
    return (out, info)

def _reuse_reuse_solve(ev, x: float, kind: str, cfg=_reuse_DEFAULT, trace=None) -> dict:
    if kind not in ('initial_fixed', 'secant_reuse'):
        raise ValueError('unknown reuse mode')
    if trace is None:
        trace = []
    ev.phase = 'polish'
    x = float(x)
    fx = ev(x)
    a, b = ev.bounds
    delta = (b - a) * cfg.radius_fraction
    accepted = 0
    metric = None
    prev_x = prev_g = None

    def finish(success, message):
        ev.current_x, ev.current_f = (x, fx)
        return dict(native_success=success, nit=accepted, message=message)
    for it in range(cfg.max_iter):
        g = float(ev.gradient(x)[0])
        pg = abs(x - _base_clip(x - g, a, b))
        row = dict(iteration=it, x=x, fx=fx, g=g, projected_gradient=pg, hessian=None, metric=1.0, trials=[], accepted=False)
        trace.append(row)
        if pg <= cfg.gtol:
            return finish(True, 'projected_gradient_tolerance')
        if metric is None:
            hess, points = _base_estimate_curvature(ev, x, fx, cfg)
            metric = max(abs(hess), cfg.curvature_floor)
            row.update(hessian=hess, curvature_points=list(points), metric_source='initial_measurement', floor_active=abs(hess) < cfg.curvature_floor)
        elif kind == 'secant_reuse':
            metric, details = _reuse_secant_metric(x, g, prev_x, prev_g, metric, cfg)
            row.update(details)
        else:
            row['metric_source'] = 'initial_held'
        row['metric'] = metric
        d = _base_quadratic_step(x, g, metric, (a, b), delta)
        row.update(direction=d, model_value=g * d + 0.5 * metric * d * d)
        if d == 0:
            return finish(False, 'zero_representable_step')
        old = fx
        old_x = x
        old_g = g
        alpha = 1.0
        accepted_step = False
        for _ in range(cfg.max_backtracks):
            candidate = _base_clip(x + alpha * d, a, b)
            if candidate == x:
                return finish(False, 'line_search_precision_limit')
            rhs = fx + cfg.armijo * g * (candidate - x)
            ev.phase = 'polish/line_search'
            try:
                fc = ev(candidate)
            finally:
                ev.phase = 'polish'
            good = fc <= rhs
            row['trials'].append(dict(x=candidate, fx=fc, alpha=alpha, armijo_rhs=rhs, accepted=good, nfev=ev.nfev))
            if good:
                prev_x, prev_g = (old_x, old_g)
                x, fx = (candidate, fc)
                accepted += 1
                accepted_step = True
                row['accepted'] = True
                break
            alpha *= cfg.shrink
        if not accepted_step:
            return finish(False, 'line_search_failed')
        if (old - fx) / max(1.0, abs(old), abs(fx)) <= cfg.ftol:
            return finish(True, 'relative_function_tolerance')
    return finish(False, 'max_iterations')

def _reuse_local_solve(ev, x, kind, cfg=_reuse_DEFAULT, trace=None):
    if trace is None:
        trace = []
    if kind == 'lbfgsb':
        return _sched_full_local(ev, x, 'polish')
    if kind == 'absolute_curvature':
        return _base_local_model_solve(ev, x, 'absolute_curvature', cfg, trace)
    if kind == 'pg_warm':
        return _warm_local_model_solve(ev, x, 'projected_gradient', cfg, trace)
    return _reuse_reuse_solve(ev, x, kind, cfg, trace)

def _reuse_polish_dispatch(state, reason, kind, cfg=_reuse_DEFAULT):
    if kind not in _reuse_POLISHERS:
        raise ValueError('unknown polisher')
    if kind in ('lbfgsb', 'absolute_curvature'):
        return _base_polish_dispatch(state, reason, kind, cfg)
    if state.remaining <= 0:
        raise ValueError('no polishing ticket')
    ev = state.ev
    n0, f0, x0 = (ev.nfev, ev.best_f, ev.best_x)
    prefix = ev.query_hash.hexdigest()
    ev.begin_slice(n0 + state.ticket)
    trace = []
    info = dict(native_success=False, message='slice_exhausted')
    try:
        info = _reuse_local_solve(ev, x0, kind, cfg, trace)
    except _sched_SliceExhausted:
        pass
    calls = ev.nfev - n0
    state.last_gain = (f0 - ev.best_f) / max(1.0, abs(f0))
    state.last_used_cap = calls == state.ticket
    state.last_polish_n, state.last_polish_best = (ev.nfev, ev.best_f)
    state.x = ev.best_x
    state.sessions.append(dict(n_start=n0, n_end=ev.nfev, cap=state.ticket, calls=calls, before_f=f0, after_f=ev.best_f, start_x=x0, end_best_x=state.x, reason=reason, relative_gain=state.last_gain, query_prefix_start=prefix, query_prefix_end=ev.query_hash.hexdigest(), local_trace=trace, **info))
    state.remaining -= 1
    ev.begin_slice(ev.budget)

def _reuse_isolated_polish(fun, x, fx, kind, cap=32, bounds=(-16.0, 16.0), cfg=_reuse_DEFAULT):
    """Fresh local session at a paid carrier candidate; count ALL new calls.

    No global exploration continues here. Native convergence may leave unused
    budget; later readouts keep the best previously evaluated candidate.
    """
    if kind not in _reuse_POLISHERS:
        raise ValueError('unknown polisher')
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
        raise ValueError('invalid cap')
    if not math.isfinite(x) or not math.isfinite(fx) or (not bounds[0] <= x <= bounds[1]):
        raise ValueError('invalid paid starting candidate')
    e = _state_Ledger(fun, cap, bounds)
    e.best_x = float(x)
    e.best_f = float(fx)
    e.current_x = float(x)
    e.current_f = float(fx)
    trace = []
    info = dict(native_success=False, message='slice_exhausted')
    try:
        info = _reuse_local_solve(e, x, kind, cfg, trace)
    except _sched_SliceExhausted:
        pass
    return dict(polisher=kind, cap=cap, nfev=e.nfev, best_x=e.best_x, best_f=e.best_f, query_sha256=e.query_hash.hexdigest(), queries=e.queries, phase_counts=dict(e.counts), fd_collapses=e.fd_collapses, outside_requests=e.outside_requests, local_trace=trace, **info)


# ========================================================================
# 1D: runner
# ========================================================================

def _runner_run(fun: Callable[[float], float], seed: int, method: str, budget: int=1024, *, bounds=_proposal_BOX, x0=0.0, include_queries: bool=True, polisher: str='lbfgsb', polish_config=_reuse_DEFAULT) -> dict:
    """Budget-aware independent run. Shorter-budget runs are NOT prefixes.

    Four equal capped polishing tickets: first at the first cycle boundary
    after B/8; remaining three at the reserve boundary. Early convergence
    refunds credit to exploration, including exploration after the late block.
    """
    if method not in _proposal_METHODS:
        raise ValueError('unknown method')
    if polisher not in _reuse_POLISHERS:
        raise ValueError('unknown polisher')
    s = _proposal_create(fun, seed, budget, bounds, x0)
    e = s.ev
    logs = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', OptimizeWarning)
        warnings.simplefilter('ignore', RuntimeWarning)
        while e.nfev < e.budget:
            before = e.nfev
            reserve = s.remaining * s.ticket
            forced = s.remaining > 0 and (s.finalizing or e.budget - e.nfev <= reserve)
            if forced:
                s.finalizing = True
                _reuse_polish_dispatch(s, 'reserve_fallback', polisher, polish_config)
            elif s.remaining == 4 and e.nfev >= int(e.budget * s.cfg.event_warmup_fraction):
                _reuse_polish_dispatch(s, 'early_clock', polisher, polish_config)
            else:
                e.begin_slice(e.budget - reserve)
                try:
                    s.x = _sched_short_local(e, s.x)
                    s.x = _proposal_propose(s, method, seed % 3, logs)
                    s.cycles += 1
                except _sched_SliceExhausted:
                    if e.slice_best_x is not None:
                        s.x = e.slice_best_x
            if e.nfev == before:
                raise RuntimeError('no progress in budgeted loop')
    out = _state_result(s, include_queries=include_queries)
    out.update(polisher=polisher, method=method, seed=seed, budget=budget, bounds=list(e.bounds), proposal_log=logs, status='budget_exhausted', polish_cap_each=s.ticket)
    return out


# Public 1D compatibility facade.
PROPOSALS_1D = _proposal_METHODS
POLISHERS_1D = _reuse_POLISHERS


def minimize_1d(fun: Callable[[float], float], *, x0: float = 0.0,
                bounds: tuple[float, float] = (-16.0, 16.0), seed: int = 0,
                max_evals: int = 1024, proposal: str = "no_small33",
                polisher: str = "lbfgsb", trace: bool = False) -> dict:
    """Run the existing budget-aware 1D policy without changing its trajectory.

    Four polishing tickets share a cap of floor(max_evals/8). Native early
    termination returns unused credit to exploration. Every actual call, including
    finite differences and repeated points, is charged. Smaller-budget full runs
    are not prefixes of longer full runs because the schedule knows its budget.
    'best_x'/'best_f' include paid finite-difference probes. A returned incumbent
    is not a global-optimality certificate. trace=True adds every query.
    """
    out = _runner_run(fun, seed, proposal, max_evals, bounds=bounds, x0=x0,
                      include_queries=trace, polisher=polisher)
    out.update(x=out["best_x"], fun=out["best_f"], global_certified=False,
               version=__version__, algorithm="spiral_1d_v011_compatible")
    return out


# ============================================================================
# Experimental 2D local layer. No global search and no reference information.
# This is deliberately distinct from the standard 1D policy above.
# ============================================================================
METHODS_2D = ('lbfgsb', 'full', 'rank1', 'rank1_random', 'rank1_complement')


class _Limit2D(Exception):
    """Stop before the next paid call, including inside a SciPy callback."""


class _Ledger2D:
    def __init__(self, fun, bounds, max_evals):
        if not callable(fun):
            raise TypeError('objective must be callable')
        self.fun = fun
        self.bounds = np.asarray(bounds, dtype=float)
        if self.bounds.shape != (2, 2):
            raise ValueError('bounds must have shape (2, 2)')
        if not np.all(np.isfinite(self.bounds)):
            raise ValueError('bounds must be finite')
        width = self.bounds[:, 1] - self.bounds[:, 0]
        if np.any(width <= 0) or not np.all(np.isfinite(width)):
            raise ValueError('bounds must have positive finite widths')
        if isinstance(max_evals, bool) or not isinstance(max_evals, int) or max_evals < 1:
            raise ValueError('max_evals must be a positive integer')
        self.limit = max_evals
        self.nfev = 0
        self.njev = 0
        self.nhev = 0
        self.counts = Counter()
        self.best_x = None
        self.best_f = math.inf
        self.history = []
        self.queries = []
        self.query_hash = hashlib.sha256()

    @property
    def lower(self):
        return self.bounds[:, 0]

    @property
    def upper(self):
        return self.bounds[:, 1]

    def evaluate(self, x, phase):
        x = np.asarray(x, dtype=float)
        if x.shape != (2,) or not np.all(np.isfinite(x)):
            raise ValueError('evaluation point must be a finite 2-vector')
        if np.any(x < self.lower) or np.any(x > self.upper):
            raise ValueError('evaluation point is outside the box')
        if self.nfev >= self.limit:
            raise _Limit2D
        self.nfev += 1
        self.counts[phase] += 1
        value = float(self.fun(x.copy()))
        if not math.isfinite(value):
            raise FloatingPointError('objective returned a nonfinite value')
        self.queries.append([x.tolist(), value, phase])
        self.query_hash.update(np.asarray([*x, value], dtype='<f8').tobytes())
        if value < self.best_f:
            self.best_x, self.best_f = x.copy(), value
            self.history.append([self.nfev, x.tolist(), value, phase])
        return value

    def gradient(self, x):
        self.njev += 1
        x = np.asarray(x, dtype=float)
        g = np.empty(2)
        for i in range(2):
            h = 1e-5 * max(1.0, abs(float(x[i])))
            left, right = x.copy(), x.copy()
            left[i] = max(self.lower[i], x[i] - h)
            right[i] = min(self.upper[i], x[i] + h)
            if not right[i] > left[i]:
                raise FloatingPointError('collapsed gradient stencil')
            fp = self.evaluate(right, 'gradient')
            fm = self.evaluate(left, 'gradient')
            g[i] = (fp - fm) / (right[i] - left[i])
        if not np.all(np.isfinite(g)):
            raise FloatingPointError('nonfinite gradient estimate')
        return g


def _axis_stencil2d(x, lower, upper):
    """Offsets for a second derivative using an already-paid center value."""
    h = min(np.finfo(float).eps ** 0.25 * max(1.0, abs(float(x))),
            (upper - lower) / 4.0)
    if x - h >= lower and x + h <= upper:
        points = (x - h, x + h)
    elif upper - x >= x - lower:
        points = (x + h, x + 2.0 * h)
    else:
        points = (x - h, x - 2.0 * h)
    if (points[0] == x or points[1] == x or points[0] == points[1]
            or not all(lower <= p <= upper for p in points)):
        raise FloatingPointError('invalid curvature stencil')
    return np.array(points) - x


def _hessian2d(ev, x, fx):
    """Eight NEW calls in 2D, plus the already-known center; no analytic oracle.

    At boundaries stencils can be one-sided, so their accuracy is not the same
    as an interior central stencil. This numerical estimate is not a certificate.
    """
    offsets = [_axis_stencil2d(x[i], ev.lower[i], ev.upper[i]) for i in range(2)]
    H = np.zeros((2, 2))
    for i in range(2):
        d1, d2 = offsets[i]
        z1, z2 = x.copy(), x.copy()
        z1[i] += d1
        z2[i] += d2
        f1, f2 = ev.evaluate(z1, 'hessian'), ev.evaluate(z2, 'hessian')
        H[i, i] = 2.0 * ((f2 - fx) / d2 - (f1 - fx) / d1) / (d2 - d1)
    mixed = np.empty((2, 2))
    for i, j in product(range(2), repeat=2):
        z = x + np.array([offsets[0][i], offsets[1][j]])
        mixed[i, j] = ev.evaluate(z, 'hessian')
    H[0, 1] = H[1, 0] = (
        mixed[1, 1] - mixed[1, 0] - mixed[0, 1] + mixed[0, 0]
    ) / ((offsets[0][1] - offsets[0][0]) * (offsets[1][1] - offsets[1][0]))
    if not np.all(np.isfinite(H)):
        raise FloatingPointError('nonfinite Hessian estimate')
    ev.nhev += 1
    return H


def _box_qp2d(g, B, lower, upper):
    """Positive-definite 2D quadratic minimization by 9 active-face cases.

    Unlike clipping an unconstrained vector, this respects off-diagonal metric
    coupling. Arithmetic remains binary64, not interval-validated QP solving.
    """
    g, B = np.asarray(g, float), np.asarray(B, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if (g.shape != (2,) or B.shape != (2, 2) or lower.shape != (2,)
            or upper.shape != (2,) or not np.all(lower <= 0)
            or not np.all(upper >= 0) or not np.all(lower <= upper)):
        raise ValueError('invalid 2D subproblem shapes or infeasible zero step')
    if not all(np.all(np.isfinite(z)) for z in (g, B, lower, upper)):
        raise ValueError('subproblem must be finite')
    if not np.allclose(B, B.T, rtol=1e-12, atol=1e-14):
        raise ValueError('metric must be symmetric')
    if np.min(np.linalg.eigvalsh(B)) <= 0:
        raise ValueError('metric must be positive definite')
    best_d, best_value = np.zeros(2), 0.0
    for state in product((-1, 0, 1), repeat=2):
        free = np.array([i for i, s in enumerate(state) if s == 0], dtype=int)
        fixed = np.array([i for i, s in enumerate(state) if s != 0], dtype=int)
        d = np.zeros(2)
        for i in fixed:
            d[i] = lower[i] if state[i] == -1 else upper[i]
        if free.size:
            rhs = -g[free]
            if fixed.size:
                rhs -= B[np.ix_(free, fixed)] @ d[fixed]
            d[free] = np.linalg.solve(B[np.ix_(free, free)], rhs)
        if np.any(d < lower - 1e-12) or np.any(d > upper + 1e-12):
            continue
        d = np.clip(d, lower, upper)
        value = float(g @ d + 0.5 * d @ B @ d)
        if value < best_value:
            best_d, best_value = d.copy(), value
    return best_d


def _line_interval2d(direction, lower, upper):
    left, right = -math.inf, math.inf
    for q, lo, hi in zip(direction, lower, upper):
        if q == 0.0:
            continue
        a, b = lo / q, hi / q
        left, right = max(left, min(a, b)), min(right, max(a, b))
    if left > right:
        raise ValueError('empty feasible line interval')
    return left, right


def polish_2d(fun: Callable[[np.ndarray], float], x0, *,
              bounds=((-4.0, 4.0), (-4.0, 4.0)), method='lbfgsb',
              max_evals: int = 128, seed: int = 0, trace: bool = False) -> dict:
    """EXPERIMENTAL local 2D comparison, not a 2D global optimizer.

    full: both absolute-curvature directions in a convex box-constrained QP.
    rank1: only the eigenvector with the largest absolute eigenvalue.
    rank1_random/complement: rank1 step plus six candidates around the current
    point on three fixed radii, in random/omitted directions respectively.
    All custom arms form the full Hessian: rank reduction is NOT acquisition
    cost reduction. Fixed probe radii can prevent fine convergence.

    Every actual function/FD/Hessian/rejected call counts. Budget stopping is
    enforced at the objective entry, independent of SciPy's internal maxfun.
    The archive includes every paid probe; a stop flag is NOT a global proof.
    """
    if method not in METHODS_2D:
        raise ValueError(f'method must be one of {METHODS_2D}')
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    ev = _Ledger2D(fun, bounds, max_evals)
    x = np.asarray(x0, dtype=float).copy()
    if x.shape != (2,) or not np.all(np.isfinite(x)):
        raise ValueError('x0 must be a finite 2-vector')
    if np.any(x < ev.lower) or np.any(x > ev.upper):
        raise ValueError('x0 must lie inside the box')
    rng = np.random.default_rng(seed)
    delta = float(np.min(ev.upper - ev.lower) / 8.0)
    records = []
    reason, native_success = 'iteration_limit', False
    try:
        if method == 'lbfgsb':
            native = minimize(lambda z: ev.evaluate(z, 'objective'), x,
                              method='L-BFGS-B', jac=ev.gradient, bounds=ev.bounds,
                              options={'gtol': 1e-6, 'ftol': 1e-12, 'maxiter': 100})
            reason, native_success = str(native.message), bool(native.success)
        else:
            fx = ev.evaluate(x, 'objective')
            for iteration in range(100):
                g, H = ev.gradient(x), _hessian2d(ev, x, fx)
                eigenvalues, Q = np.linalg.eigh(H)
                order = np.argsort(-np.abs(eigenvalues), kind='stable')
                eigenvalues, Q = eigenvalues[order], Q[:, order]
                metric = np.maximum(np.abs(eigenvalues), 1e-3)
                lower, upper = np.maximum(ev.lower-x, -delta), np.minimum(ev.upper-x, delta)
                if method == 'full':
                    B = (Q * metric) @ Q.T
                    d = _box_qp2d(g, B, lower, upper)
                else:
                    q = Q[:, 0]
                    left, right = _line_interval2d(q, lower, upper)
                    alpha = np.clip(-float(q @ g) / metric[0], left, right)
                    d = alpha * q
                record = dict(iteration=iteration, nfev=ev.nfev, x=x.tolist(), fx=fx,
                              gradient=g.tolist(), hessian=H.tolist(),
                              eigenvalues=eigenvalues.tolist(), eigenvectors=Q.tolist(),
                              direction=d.tolist(), retained_rank=2 if method=='full' else 1,
                              line_search=[], auxiliary=[])
                records.append(record)
                next_x, next_f = x.copy(), fx
                if np.any(d != 0.0):
                    for j in range(20):
                        candidate = np.clip(x + (0.5**j)*d, ev.lower, ev.upper)
                        if np.array_equal(candidate, x):
                            break
                        fc = ev.evaluate(candidate, 'line_search')
                        rhs = fx + 1e-4 * float(g @ (candidate-x))
                        accepted = fc <= rhs
                        record['line_search'].append(dict(nfev=ev.nfev, x=candidate.tolist(), fx=fc,
                                                           rhs=rhs, accepted=bool(accepted)))
                        if accepted:
                            next_x, next_f = candidate, fc
                            break
                if method in ('rank1_random', 'rank1_complement'):
                    for radius in (delta, delta/4.0, delta/16.0):
                        if method == 'rank1_complement':
                            direction = Q[:, 1]
                        else:
                            direction = rng.normal(size=2)
                            norm = np.linalg.norm(direction)
                            direction = np.array([1.0, 0.0]) if norm == 0 else direction/norm
                        left, right = _line_interval2d(direction, ev.lower-x, ev.upper-x)
                        for sign in (-1.0, 1.0):
                            step = np.clip(sign*radius, left, right)
                            candidate = np.clip(x + step*direction, ev.lower, ev.upper)
                            fc = ev.evaluate(candidate, 'auxiliary_probe')
                            record['auxiliary'].append(dict(nfev=ev.nfev, x=candidate.tolist(), fx=fc,
                                                             direction=direction.tolist(), radius=radius))
                            if fc < next_f:
                                next_x, next_f = candidate, fc
                record.update(n_end=ev.nfev, next_x=next_x.tolist(), next_f=next_f)
                gain = fx-next_f
                if gain <= 0.0:
                    reason = 'no_accepted_improvement'
                    break
                old_f = fx
                x, fx = next_x, next_f
                if gain <= 1e-12*max(1.0, abs(old_f), abs(fx)):
                    reason = 'small_accepted_improvement'
                    break
    except _Limit2D:
        reason = 'evaluation_budget'
    return dict(method=method, x=None if ev.best_x is None else ev.best_x.tolist(),
                fun=None if ev.best_x is None else ev.best_f, nfev=ev.nfev, njev=ev.njev,
                nhev=ev.nhev, phase_counts=dict(ev.counts), stop_reason=reason,
                native_success=native_success, history=ev.history,
                query_sha256=ev.query_hash.hexdigest(), local_records=records,
                global_certified=False, version=__version__,
                **({'queries': ev.queries} if trace else {}))


# ============================================================================
# v0.13: explicit units, unchanged legacy path, and separate local evidence.
# No runtime import of the benchmark/referee/baseline directory.
# ============================================================================
_v012_minimize_1d = minimize_1d
NORMALIZATIONS = ('legacy', 'raw', 'x', 'f', 'xf')
_PILOT_Z = (-14., -10., -6., -2., 2., 6., 10., 14.)


@dataclass(frozen=True)
class UnitMap1D:
    """x = center + rho*z; F=(f-offset)/value_scale. No error certificate."""
    bounds: tuple[float, float]
    coordinate_normalization: bool = False
    value_scale: float = 1.0
    offset: float = 0.0

    def __post_init__(self):
        a, b = map(float, self.bounds)
        if not (math.isfinite(a) and math.isfinite(b) and a < b
                and math.isfinite(b-a)):
            raise ValueError('finite ordered representable bounds required')
        if not (math.isfinite(self.value_scale) and self.value_scale > 0
                and math.isfinite(self.offset)):
            raise ValueError('positive finite scale and finite offset required')
        if self.coordinate_normalization and not (b/32-a/32 > 0):
            raise ValueError('unrepresentable coordinate scale')
        object.__setattr__(self, 'bounds', (a, b))

    @property
    def center(self):
        return self.bounds[0]/2 + self.bounds[1]/2 if self.coordinate_normalization else 0.

    @property
    def rho(self):
        return self.bounds[1]/32 - self.bounds[0]/32 if self.coordinate_normalization else 1.

    @property
    def internal_bounds(self):
        return (-16., 16.) if self.coordinate_normalization else self.bounds

    def to_internal(self, x):
        if not self.bounds[0] <= x <= self.bounds[1]:
            raise ValueError('point outside physical bounds')
        if not self.coordinate_normalization:
            return float(x)
        return float(np.clip((x-self.center)/self.rho, -16., 16.))

    def to_physical(self, z):
        lo, hi = self.internal_bounds
        if not math.isfinite(z) or not lo <= z <= hi:
            raise ValueError('point outside internal bounds')
        if not self.coordinate_normalization:
            return float(z)
        if z == -16.:
            return self.bounds[0]
        if z == 16.:
            return self.bounds[1]
        return float(np.clip(self.center+self.rho*z, *self.bounds))

    def value(self, f):
        v = (float(f)-self.offset)/self.value_scale
        if not math.isfinite(v):
            raise FloatingPointError('normalization overflow')
        return v

    def gradient_to_internal(self, g):
        return self.rho*float(g)/self.value_scale

    def metric_to_internal(self, b):
        return self.rho*self.rho*float(b)/self.value_scale

    def gradient_to_physical(self, g):
        return self.value_scale*float(g)/self.rho

    def metric_to_physical(self, b):
        return self.value_scale*float(b)/(self.rho*self.rho)


def minimize_1d(fun: Callable[[float], float], *, x0: float=0.,
                bounds=(-16.,16.), seed: int=0, max_evals: int=1024,
                proposal: str='no_small33', polisher: str='lbfgsb',
                trace: bool=False, normalization: str='legacy',
                requested_gap: float | None=None) -> dict:
    """Legacy default is query-for-query unchanged.

    raw/x/f/xf pay the SAME nine pilot calls. The core receives B-9 calls;
    its ticket schedule therefore uses B-9. Pilot points enter the raw output
    archive but not the core's search state. Only x/f/xf transform the objective.
    requested_gap is in PHYSICAL f units and is metadata, NOT a stopping rule.
    No reference, derivative oracle, or optimum enters this black-box path.
    """
    if normalization not in NORMALIZATIONS:
        raise ValueError('unknown normalization')
    if requested_gap is not None and (not math.isfinite(requested_gap) or requested_gap <= 0):
        raise ValueError('requested_gap must be finite and positive')
    if normalization == 'legacy':
        out = _v012_minimize_1d(fun, x0=x0, bounds=bounds, seed=seed,
            max_evals=max_evals, proposal=proposal, polisher=polisher, trace=trace)
        if requested_gap is not None:
            out['quality'] = dict(requested_gap=requested_gap, status='unverified',
                                  gap_upper=None, evidence_source=None)
        return out
    if not callable(fun):
        raise TypeError('fun must be callable')
    if isinstance(max_evals,bool) or not isinstance(max_evals,int) or max_evals < 128:
        raise ValueError('normalized experimental runs need max_evals>=128')
    if isinstance(seed,bool) or not isinstance(seed,int) or seed < 0:
        raise ValueError('nonnegative integer seed required')
    canonical = UnitMap1D(tuple(bounds), True)
    x0 = float(x0)
    canonical.to_internal(x0)
    physical_queries = []
    improvements = []
    best_x = None
    best_f = math.inf
    n = 0

    def evaluate(x, phase):
        nonlocal n, best_x, best_f
        if n >= max_evals:
            raise RuntimeError('wrapper budget would be exceeded')
        if not math.isfinite(x) or not canonical.bounds[0] <= x <= canonical.bounds[1]:
            raise ValueError('physical query outside bounds')
        n += 1
        v = float(fun(float(x)))
        if not math.isfinite(v):
            raise FloatingPointError('nonfinite raw objective')
        physical_queries.append([float(x),v,phase])
        if v < best_f:
            best_x,best_f = float(x),v
            improvements.append([n,best_x,best_f])
        return v

    pilot_points = [x0]+[canonical.to_physical(z) for z in _PILOT_Z]
    values = [evaluate(x,'calibration') for x in pilot_points]
    span = max(values)-min(values)
    if not math.isfinite(span):
        raise FloatingPointError('calibration span overflow')
    identified = span>0
    normalize_f = normalization in ('f','xf')
    units = UnitMap1D(canonical.bounds, normalization in ('x','xf'),
                     (span if identified else 1.) if normalize_f else 1.,
                     values[0] if normalize_f else 0.)

    def objective(z):
        return units.value(evaluate(units.to_physical(float(z)),'core'))

    inner = _v012_minimize_1d(objective,x0=units.to_internal(x0),
        bounds=units.internal_bounds,seed=seed,max_evals=max_evals-9,
        proposal=proposal,polisher=polisher,trace=True)
    if inner['nfev'] != n-9:
        raise RuntimeError('core/wrapper call-count mismatch')
    for raw_row, internal in zip(physical_queries[9:],inner['queries']):
        raw_row[2] = 'core/'+internal[2]
    raw_digest = hashlib.sha256()
    for xx,v,_ in physical_queries:
        raw_digest.update(np.asarray([xx,v],dtype='<f8').tobytes())
    sessions = []
    for session in inner['polish_sessions']:
        ss = {k: session.get(k) for k in ('calls','cap','reason','native_success','nit','message')}
        ss.update(n_start_physical=9+session['n_start'],n_end_physical=9+session['n_end'],
            start_x_physical=units.to_physical(session['start_x']),
            end_best_x_physical=units.to_physical(session['end_best_x']),
            before_f_internal=session['before_f'],after_f_internal=session['after_f'])
        sessions.append(ss)
    return dict(x=best_x,fun=best_f,best_x=best_x,best_f=best_f,nfev=n,
        calibration_calls=9,core_calls=inner['nfev'],core_budget=max_evals-9,
        polish_calls=inner['polish_calls'],polish_sessions=sessions,
        status=inner['status'],normalization=normalization,version='0.13.0',
        query_sha256=raw_digest.hexdigest(),improvements=improvements,
        phase_counts=dict(Counter(q[2] for q in physical_queries)),
        units=dict(rho=units.rho,center=units.center,value_scale=units.value_scale,
                   offset=units.offset,internal_bounds=units.internal_bounds),
        calibration=dict(points=pilot_points,values=values,observed_span=span,
            scale_identified=identified,distinct_values=len(set(values)),
            max_ulp_over_span=max(math.ulp(v) for v in values)/span if identified else None),
        quality=dict(requested_gap=requested_gap,status='unverified',gap_upper=None,
                     evidence_source=None),global_certified=False,
        **({'queries':physical_queries,'internal_queries':inner['queries']} if trace else {}))


@dataclass(frozen=True)
class LocalContract1D:
    """Physical-unit parameters, separate from any requested objective gap."""
    gradient_tolerance: float=1e-6
    absolute_decrease_tolerance: float=1e-12
    curvature_floor: float=1e-3
    step_radius: float=4.
    gradient_step_relative: float=1e-5
    curvature_step_relative: float=float(np.finfo(float).eps**0.25)
    max_iterations: int=100

    def __post_init__(self):
        for name in ('gradient_tolerance','absolute_decrease_tolerance','curvature_floor',
                     'step_radius','gradient_step_relative','curvature_step_relative'):
            value=getattr(self,name)
            if not math.isfinite(value) or value<=0:
                raise ValueError(f'{name} must be positive and finite')
        if isinstance(self.max_iterations,bool) or not isinstance(self.max_iterations,int) or self.max_iterations<1:
            raise ValueError('positive integer iteration limit required')


class _ContractBudget(Exception):
    pass


def polish_contract_1d(fun, x0, *, bounds=(-16.,16.), max_evals=128,
        units: UnitMap1D | None=None, contract: LocalContract1D=LocalContract1D(),
        transport_stop=True, transport_metric=True,
        requested_gap: float | None=None, evidence=None, trace=False, phase_callback=None,
        curvature_mode: str="remeasure"):
    """Controlled local experiment, not the legacy default.

    Common physical FD stencil; candidate generated in internal coordinates.
    curvature_mode=remeasure preserves v0.14 query-for-query. fixed holds the first
    paid metric; secant updates it using already-paid accepted-iterate gradients.
    Secants use INTERNAL coordinate displacement and a PHYSICAL small-step guard.
    No memory survives this call; no hidden refresh or function query is added.
    The two transport flags are experimental ablations. No curvature projection
    or gap claim is made from the model decrement. A supplied evidence(x) callback
    is an EXTRA-information trusted interface. It must return validated, gap_upper,
    source, and assumptions. Calls to that checker are logged separately, not
    disguised as free black-box function evaluations. With evidence=None quality
    always remains unverified. There is no automatic/global certificate.
    """
    if curvature_mode not in ('remeasure', 'fixed', 'secant'):
        raise ValueError('curvature_mode must be remeasure, fixed, or secant')
    if isinstance(max_evals,bool) or not isinstance(max_evals,int) or max_evals<1:
        raise ValueError('positive integer evaluation budget required')
    units=UnitMap1D(tuple(bounds)) if units is None else units
    if units.bounds != tuple(map(float,bounds)):
        raise ValueError('unit map and solver bounds differ')
    if requested_gap is not None and (not math.isfinite(requested_gap) or requested_gap<=0):
        raise ValueError('requested_gap must be positive and finite')
    if evidence is not None and requested_gap is None:
        raise ValueError('evidence-based stopping requires an explicit requested_gap')
    a,b=units.bounds
    x=float(x0); units.to_internal(x)
    queries=[];records=[];checks=[];count=0;best_x=None;best_f=math.inf
    reason='iteration_limit';native=False;iterations=0
    cached_metric=None;prev_x=None;prev_g=None
    quality=dict(requested_gap=requested_gap,status='unverified',gap_upper=None,
                 evidence_source=None,assumptions=[])

    def call(xx,phase):
        nonlocal count,best_x,best_f
        if count>=max_evals:
            raise _ContractBudget
        if not math.isfinite(xx) or not a<=xx<=b:
            raise ValueError('invalid physical query')
        count+=1
        if phase_callback is not None:
            phase_callback(phase)
        v=float(fun(float(xx)))
        if not math.isfinite(v):
            raise FloatingPointError('nonfinite function value')
        queries.append([float(xx),v,phase])
        if v<best_f:
            best_x,best_f=float(xx),v
        return v,units.value(v)

    def check_target(xx):
        nonlocal quality
        if evidence is None:
            return False
        item=dict(evidence(float(xx)))
        upper=float(item.get('gap_upper',math.inf))
        valid=item.get('validated') is True
        if math.isnan(upper) or upper<0 or (valid and (not math.isfinite(upper)
                or not item.get('source') or not item.get('assumptions'))):
            raise ValueError('evidence must provide a nonnegative bound, source and assumptions')
        item.update(x=float(xx),at_objective_calls=count)
        checks.append(item)
        quality=dict(requested_gap=requested_gap,status='unverified',gap_upper=None,
                     evidence_source=item.get('source'),assumptions=item.get('assumptions',[]))
        if valid:
            quality['gap_upper']=upper
            quality['status']='target_met' if upper<=requested_gap else 'bound_above_target'
        return quality['status']=='target_met'

    def grad(xx):
        h=contract.gradient_step_relative*max(1.,abs(xx))
        xm=max(a,xx-h);xp=min(b,xx+h)
        if not xp>xm:
            raise FloatingPointError('collapsed gradient stencil')
        _,fp=call(xp,'gradient');_,fm=call(xm,'gradient')
        return (fp-fm)/((xp-xm)/units.rho)

    gt=units.gradient_to_internal(contract.gradient_tolerance) if transport_stop else 1e-6
    ft=contract.absolute_decrease_tolerance/units.value_scale if transport_stop else 1e-12
    floor=units.metric_to_internal(contract.curvature_floor) if transport_metric else 1e-3
    if not all(math.isfinite(v) and v>0 for v in (gt,ft,floor)):
        raise FloatingPointError('transported local parameter not representable')
    try:
        raw,fx=call(x,'initial')
        if check_target(x):
            reason='verified_target'
        else:
            for it in range(contract.max_iterations):
                z=units.to_internal(x)
                g=grad(x)
                # Box KKT residual in gradient units, not a model-gap estimate.
                residual=0. if ((x==a and g>=0) or (x==b and g<=0)) else abs(g)
                row=dict(iteration=it,x=x,z=z,raw_f=raw,internal_f=fx,
                    g_internal=g,g_physical=units.gradient_to_physical(g),
                    gradient_threshold_internal=gt,metric_floor_internal=floor,
                    kkt_residual_internal=residual,h_internal=None,metric_internal=None,
                    predicted_decrease_physical=None,trials=[])
                records.append(row)
                if residual<=gt:
                    reason='gradient_tolerance';native=True;break
                if curvature_mode == 'remeasure' or cached_metric is None:
                    x1,x2=_base_curvature_stencil(x,(a,b),contract.curvature_step_relative)
                    _,f1=call(x1,'curvature');_,f2=call(x2,'curvature')
                    h1=(x1-x)/units.rho;h2=(x2-x)/units.rho
                    H=2*((f2-fx)/h2-(f1-fx)/h1)/(h2-h1)
                    metric=max(abs(H),floor)
                    if curvature_mode != 'remeasure':
                        row['metric_source']='initial_measurement'
                elif curvature_mode == 'fixed':
                    H=None;metric=cached_metric
                    row['metric_source']='initial_held'
                else:
                    # Only gradients at accepted iterates from THIS session.
                    # Guard is stated in physical-coordinate units. No refresh.
                    dx=x-prev_x;dy=g-prev_g
                    guard=math.sqrt(np.finfo(float).eps)*max(1.,abs(x),abs(prev_x))
                    H=None;metric=cached_metric
                    row.update(secant_from_x=prev_x,secant_from_g_internal=prev_g,
                        secant_dx_physical=dx,secant_dg_internal=dy,
                        secant_guard_physical=guard,metric_source='retained_small_step')
                    if abs(dx)>guard:
                        trial=dy/(dx/units.rho)
                        if math.isfinite(trial):
                            H=trial;metric=max(abs(H),floor)
                            row['metric_source']='secant'
                        else:
                            row['metric_source']='retained_nonfinite'
                if not math.isfinite(metric):
                    raise FloatingPointError('invalid local metric')
                if curvature_mode != 'remeasure':
                    cached_metric=metric
                step_lo=max((a-x)/units.rho,-contract.step_radius/units.rho)
                step_hi=min((b-x)/units.rho,contract.step_radius/units.rho)
                dz=float(np.clip(-g/metric,step_lo,step_hi))
                predicted=-(g*dz+.5*metric*dz*dz)*units.value_scale
                row.update(h_internal=H,h_physical=units.metric_to_physical(H) if H is not None else None,
                    metric_internal=metric,metric_physical=units.metric_to_physical(metric),
                    floor_active=abs(H)<floor if H is not None else metric==floor,direction_physical=units.rho*dz,
                    predicted_decrease_physical=predicted)
                if dz==0:
                    reason='zero_step';break
                accepted=False
                old_fx=fx
                old_x,old_g=x,g
                for j in range(20):
                    alpha=0.5**j
                    xn=float(np.clip(x+units.rho*alpha*dz,a,b))
                    if xn==x:
                        reason='step_resolution';break
                    rn,fn=call(xn,'line_search')
                    rhs=fx+1e-4*g*((xn-x)/units.rho)
                    good=fn<=rhs
                    row['trials'].append(dict(x=xn,raw_f=rn,internal_f=fn,
                        armijo_rhs=rhs,accepted=good,alpha=alpha))
                    if good:
                        if curvature_mode != 'remeasure':
                            prev_x,prev_g=old_x,old_g
                        x,raw,fx=xn,rn,fn;accepted=True;iterations+=1;break
                if not accepted:
                    if reason!='step_resolution':reason='line_search_failed'
                    break
                if check_target(x):
                    reason='verified_target';break
                if old_fx-fx<=ft:
                    reason='absolute_decrease_tolerance';native=True;break
    except _ContractBudget:
        reason='evaluation_budget'
    # Evidence is explicitly tied to its evaluated coordinate, not to an FD probe
    # chosen later by the best-query archive. If better archive exists, its bound
    # can safely use the same upper gap because f(best)<=f(checked) in exact math,
    # but no such float-based transfer is made here: expose both coordinates.
    if reason=='verified_target':
        returned_x,returned_f=x,raw
    else:
        returned_x,returned_f=best_x,best_f
    if checks and returned_x != checks[-1]['x']:
        quality=dict(requested_gap=requested_gap,status='unverified',gap_upper=None,
                     evidence_source=None,assumptions=[])
    return dict(x=returned_x,fun=returned_f,best_x=best_x,best_f=best_f,nfev=count,
        phase_counts=dict(Counter(q[2] for q in queries)),stop_reason=reason,
        local_stop_satisfied=native,quality=quality,global_certified=False,
        verification_calls=len(checks),verification_evidence=checks,
        local_iterations=iterations,local_trace=records,
        query_sha256=hashlib.sha256(np.asarray([[q[0],q[1]] for q in queries],dtype='<f8').tobytes()).hexdigest(),
        **({'queries':queries} if trace else {}))


# ============================================================================
# v0.14: replace ONLY the scheduled polish, not the global exploration policy.
# ============================================================================
CONTRACT_GLOBAL_POLISHERS = (
    'lbfgsb', 'contract_raw', 'contract_naive', 'contract_stop',
    'contract_metric', 'contract_both', 'contract_fixed', 'contract_secant',
)


def _integrated_polish(state, reason, kind, units, contract, requested_gap):
    """All local calls cross the SAME global ledger; unused cap is refunded.

    The local model's stop is not a global quality certificate. In particular,
    no strong-convexity checker is accepted on this nonconvex black-box path.
    """
    if kind == 'lbfgsb':
        _state_polish(state, reason)
        return
    e = state.ev
    n0, f0, x0 = e.nfev, e.best_f, e.best_x
    prefix = e.query_hash.hexdigest()
    e.begin_slice(n0 + state.ticket)
    stop = kind in ('contract_raw', 'contract_stop', 'contract_both', 'contract_fixed', 'contract_secant')
    metric = kind in ('contract_raw', 'contract_metric', 'contract_both', 'contract_fixed', 'contract_secant')
    mapping = UnitMap1D(e.bounds) if kind == 'contract_raw' else units

    def phase(phase_name):
        e.phase = 'polish/contract/' + phase_name
        if phase_name == 'gradient':
            # njev remains a diagnostic. Exact objective accounting is in queries.
            pass

    local = polish_contract_1d(
        e, x0, bounds=e.bounds, max_evals=state.ticket,
        units=mapping, contract=contract, transport_stop=stop,
        transport_metric=metric, requested_gap=requested_gap,
        evidence=None, trace=True, phase_callback=phase,
        curvature_mode={'contract_fixed':'fixed', 'contract_secant':'secant'}.get(kind,'remeasure'),
    )
    calls = e.nfev - n0
    if calls != local['nfev'] or calls > state.ticket:
        raise RuntimeError('local/global objective ledgers disagree')
    # Each completed local row used one (possibly interrupted) gradient request.
    # nfev/phase_counts, not this count, are the cost source of truth.
    e.njev += len(local['local_trace'])
    state.last_gain = (f0-e.best_f)/max(1., abs(f0))
    state.last_used_cap = calls == state.ticket
    state.last_polish_n, state.last_polish_best = e.nfev, e.best_f
    state.x = e.best_x
    e.current_x, e.current_f = local['x'], local['fun']
    state.sessions.append(dict(
        n_start=n0, n_end=e.nfev, cap=state.ticket, calls=calls,
        before_f=f0, after_f=e.best_f, start_x=x0, end_best_x=state.x,
        reason=reason, relative_gain=state.last_gain,
        query_prefix_start=prefix, query_prefix_end=e.query_hash.hexdigest(),
        native_success=local['local_stop_satisfied'],
        message=local['stop_reason'], nit=local['local_iterations'],
        local_stop_satisfied=local['local_stop_satisfied'],
        quality=local['quality'], verification_calls=local['verification_calls'],
        units=dict(value_scale=mapping.value_scale,offset=mapping.offset,rho=mapping.rho),
        local_phase_counts=local['phase_counts'],local_trace=local['local_trace'],
    ))
    state.remaining -= 1
    e.begin_slice(e.budget)


def minimize_contract_1d(fun: Callable[[float], float], *, x0: float=0.,
        bounds=(-16.,16.), seed: int=0, max_evals: int=1024,
        proposal: str='no_small33', polisher: str='contract_both',
        contract: LocalContract1D | None=None,
        requested_gap: float | None=None, trace: bool=False,
        polish_scale_multiplier: float=1.) -> dict:
    """Experimental full policy with an explicit physical-unit local contract.

    Explorer stays in PHYSICAL coordinates and sees RAW objective values. Only
    scheduled polishing may normalize values. At the first scheduled polish,
    freeze scale=max(f)-min(f) from ALREADY PAID queries, and offset=f(x0).
    No pilots, reference solution, analytic derivative, or oracle are introduced.
    All four tickets and their native unused-credit refunds are inherited.

    contract_fixed and contract_secant retain physical-unit stopping and floors,
    while reusing curvature within one session. A positive internal model is NOT
    an optimality certificate. The historical modes remain unchanged.
    Other polisher modes form a 2x2 transport ablation plus raw and L-BFGS-B controls.
    'contract_raw' uses the SAME new local solver without value normalization.
    'contract_both' transports gradient/absolute-decrease thresholds and metric
    floor. All contract fields are physical-unit parameters supplied by caller.
    The default step radius, when contract=None, is box width/8.

    requested_gap is metadata ONLY. quality stays unverified even if local stop
    criteria are satisfied. Search budget exhaustion is NOT global convergence.
    polish_scale_multiplier changes only LOCAL representation and is a diagnostic
    knob; it does not multiply actual objective values or erase evaluation costs.
    This function does not replace the unchanged minimize_1d legacy default.
    """
    if polisher not in CONTRACT_GLOBAL_POLISHERS:
        raise ValueError('unknown integrated polisher')
    if proposal not in PROPOSALS_1D:
        raise ValueError('unknown proposal')
    if not math.isfinite(polish_scale_multiplier) or polish_scale_multiplier <= 0:
        raise ValueError('polish_scale_multiplier must be positive and finite')
    if requested_gap is not None and (not math.isfinite(requested_gap) or requested_gap<=0):
        raise ValueError('requested_gap must be positive and finite')
    if contract is not None and not isinstance(contract,LocalContract1D):
        raise TypeError('contract must be a LocalContract1D')
    # create validates inputs and charges the shared f(x0).
    state = _proposal_create(fun, seed, max_evals, bounds, x0)
    e = state.ev
    if contract is None:
        contract = LocalContract1D(step_radius=(e.bounds[1]-e.bounds[0])/8.)
    units = None
    calibration = None
    logs = []

    def polish(reason):
        nonlocal units, calibration
        if units is None:
            vals = [q[1] for q in e.queries]
            spread = max(vals)-min(vals)
            if not math.isfinite(spread):
                raise FloatingPointError('paid-history scale overflows')
            identified = spread>0
            scale = (spread if identified else 1.)*polish_scale_multiplier
            units = UnitMap1D(e.bounds,False,scale,vals[0])
            calibration = dict(
                source='paid_prefix_before_first_polish', extra_calls=0,
                n_prefix=e.nfev, query_prefix_sha256=e.query_hash.hexdigest(),
                value_min=min(vals),value_max=max(vals),observed_span=spread,
                scale_identified=identified,value_scale=scale,offset=vals[0],
                coordinate_normalization=False,scale_multiplier=polish_scale_multiplier,
            )
        _integrated_polish(state,reason,polisher,units,contract,requested_gap)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        warnings.simplefilter('ignore',RuntimeWarning)
        while e.nfev < e.budget:
            before = e.nfev
            reserve = state.remaining*state.ticket
            forced = state.remaining>0 and (state.finalizing or e.budget-e.nfev<=reserve)
            if forced:
                state.finalizing=True
                polish('reserve_fallback')
            elif state.remaining==4 and e.nfev>=int(e.budget*state.cfg.event_warmup_fraction):
                polish('early_clock')
            else:
                e.begin_slice(e.budget-reserve)
                try:
                    state.x=_sched_short_local(e,state.x)
                    state.x=_proposal_propose(state,proposal,seed%3,logs)
                    state.cycles+=1
                except _sched_SliceExhausted:
                    if e.slice_best_x is not None:
                        state.x=e.slice_best_x
            if e.nfev==before:
                raise RuntimeError('no progress in integrated budget loop')
    result=_state_result(state,include_queries=trace)
    result.update(
        x=e.best_x,fun=e.best_f,polisher=polisher,method=proposal,seed=seed,
        budget=max_evals,bounds=list(e.bounds),status='budget_exhausted',
        polish_cap_each=state.ticket,proposal_log=logs,
        calibration=calibration,version=__version__,
        algorithm='spiral_local_contract_v014',
        quality=dict(requested_gap=requested_gap,status='unverified',gap_upper=None,
                     evidence_source=None,assumptions=[]),
        verification_calls=0,global_certified=False,
    )
    return result


# ============================================================================
# v0.16 OPT-IN: exact raw-value reuse ONLY inside the final polishing block.
# Existing entry points above remain unchanged. No memoized stopping decisions,
# Hessian memory across sessions, quality evidence, or saved-budget reinvestment.
# ============================================================================
import struct as _tail_struct

TAIL_REUSE_VERSION = '0.16.0'
TAIL_REUSE_MODES = ('off', 'session', 'tail')


class OracleBudgetReached(RuntimeError):
    """Independent backend safety cap; raised before starting excess work."""


class ExactTailOracle:
    """Run-local, serial raw-value oracle, requiring an immutable pure objective.

    ``off`` never caches; ``session`` clears at each tail ticket; ``tail`` shares
    one empty-at-entry cache across the final consecutive tickets. Earlier and
    post-tail queries ALWAYS call the backend, including previously seen points.
    Only raw float64 values are cached, indexed by exact float64 input bytes.
    No method can infer determinism or revision validity from these samples.

    Both requests and actual calls have explicit caps. A failed/nonfinite backend
    call counts as work but is never cached. Concurrency is not supported.
    """
    def __init__(self, fun: Callable[[float], float], *, mode: str='off',
                 deterministic: bool=False, objective_revision: str | None=None,
                 max_requests: int=1024, max_evaluations: int | None=None,
                 record_trace: bool=False):
        if not callable(fun):
            raise TypeError('objective must be callable')
        if mode not in TAIL_REUSE_MODES:
            raise ValueError('unknown reuse mode')
        if mode != 'off' and deterministic is not True:
            raise ValueError('exact reuse requires deterministic=True')
        if mode != 'off' and (not isinstance(objective_revision,str) or not objective_revision):
            raise ValueError('reuse requires a nonempty immutable objective_revision')
        if objective_revision is not None and not isinstance(objective_revision,str):
            raise TypeError('objective_revision must be a string or None')
        if max_evaluations is None:
            max_evaluations=max_requests
        for name,v in (('max_requests',max_requests),('max_evaluations',max_evaluations)):
            if isinstance(v,bool) or not isinstance(v,int) or v<1:
                raise ValueError(name+' must be a positive integer')
        self._fun=fun
        self._revision=objective_revision
        self.mode=mode
        self.max_requests=max_requests
        self.max_evaluations=max_evaluations
        self.n_requests=0
        self.n_evaluations=0
        self.n_hits=0
        self.n_errors=0
        self._cache={}
        self.peak_cache_entries=0
        self._session=0
        self._last_session=0
        self._phase_provider=lambda:'initial'
        self.request_phase_counts=Counter()
        self.evaluation_phase_counts=Counter()
        self.hit_phase_counts=Counter()
        self.same_session_hits=0
        self.cross_session_hits=0
        self.request_hash=hashlib.sha256()
        self.evaluation_hash=hashlib.sha256()
        self.record_trace=bool(record_trace)
        self.records=[]

    @property
    def objective_revision(self):
        return self._revision

    def bind_phase(self, provider):
        if not callable(provider):
            raise TypeError('phase provider must be callable')
        self._phase_provider=provider

    def begin_tail_session(self, number: int):
        if isinstance(number,bool) or not isinstance(number,int) or number<1:
            raise ValueError('tail session number must be a positive integer')
        if self._session or number != self._last_session+1:
            raise RuntimeError('sessions must be serial and consecutive')
        if number==1 or self.mode=='session':
            self._cache.clear()
        self._session=number
        self._last_session=number

    def end_tail_session(self):
        if not self._session:
            raise RuntimeError('no active tail session')
        self._session=0
        if self.mode=='session':
            self._cache.clear()

    def clear(self):
        """Clear values, never reset counters or authorize a changed objective."""
        self._cache.clear()

    def __call__(self, x):
        x=float(x)
        if not math.isfinite(x):
            raise ValueError('oracle input must be finite')
        if self.n_requests>=self.max_requests:
            raise OracleBudgetReached('request limit reached')
        key=_tail_struct.pack('!d',x)
        entry=self._cache.get(key) if self._session and self.mode!='off' else None
        if entry is None and self.n_evaluations>=self.max_evaluations:
            raise OracleBudgetReached('actual objective-call limit reached')
        phase=str(self._phase_provider())
        self.n_requests+=1
        self.request_phase_counts[phase]+=1
        hit=entry is not None
        if hit:
            value,source_eval,source_request,source_session=entry
            self.n_hits+=1
            self.hit_phase_counts[phase]+=1
            if source_session==self._session:
                self.same_session_hits+=1
            else:
                self.cross_session_hits+=1
        else:
            self.n_evaluations+=1
            self.evaluation_phase_counts[phase]+=1
            source_eval=self.n_evaluations
            source_request=self.n_requests
            source_session=self._session
            try:
                value=float(self._fun(x))
                if not math.isfinite(value):
                    raise FloatingPointError('nonfinite objective output')
            except Exception as exc:
                self.n_errors+=1
                if self.record_trace:
                    self.records.append(dict(request=self.n_requests,evaluation=source_eval,
                        x=x,phase=phase,session=self._session,cache_hit=False,
                        error=f'{type(exc).__name__}: {exc}'))
                raise
            self.evaluation_hash.update(np.asarray([x,value],dtype='<f8').tobytes())
            if self._session and self.mode!='off':
                self._cache[key]=(value,source_eval,source_request,source_session)
                self.peak_cache_entries=max(self.peak_cache_entries,len(self._cache))
        self.request_hash.update(np.asarray([x,value],dtype='<f8').tobytes())
        if self.record_trace:
            self.records.append(dict(request=self.n_requests,evaluation=source_eval,
                x=x,value=value,phase=phase,session=self._session,cache_hit=hit,
                source_request=source_request,source_session=source_session))
        return value

    def accounting(self):
        return dict(n_requests=self.n_requests,n_evaluations=self.n_evaluations,
            n_cache_hits=self.n_hits,n_errors=self.n_errors,
            same_session_hits=self.same_session_hits,cross_session_hits=self.cross_session_hits,
            request_phase_counts=dict(self.request_phase_counts),
            evaluation_phase_counts=dict(self.evaluation_phase_counts),
            hit_phase_counts=dict(self.hit_phase_counts),peak_cache_entries=self.peak_cache_entries,
            request_sha256=self.request_hash.hexdigest(),evaluation_sha256=self.evaluation_hash.hexdigest())


def minimize_tail_reuse_1d(fun: Callable[[float], float], *, x0: float=0.,
        bounds=(-16.,16.), seed: int=0, max_requests: int=1024,
        proposal: str='no_small33', polisher: str='lbfgsb',
        contract: LocalContract1D | None=None, requested_gap: float | None=None,
        polish_scale_multiplier: float=1., reuse: str='off',
        deterministic: bool=False, objective_revision: str | None=None,
        trace: bool=False) -> dict:
    """Run the preserved policy with opt-in final-ticket raw-value memoization.

    The policy clock, tickets and stopping caps count REQUESTS. Backend evaluations
    can be fewer, but saved calls are NOT reinvested. ``nfev`` is actual evaluations;
    ``n_requests`` is logical cost. The nested ``logical_result`` is the original
    result schema and its old nfev/phase/session indices ALL count requests.
    Local solvers restart and recompute stopping decisions even on cache hits.
    No evidence is supplied and global quality remains unverified.

    This API is serial; the cache is bounded by the final three ticket request
    allowances, starts empty at the final block, and is discarded on return.
    """
    if polisher not in CONTRACT_GLOBAL_POLISHERS:
        raise ValueError('unknown integrated polisher')
    if proposal not in PROPOSALS_1D:
        raise ValueError('unknown proposal')
    if not math.isfinite(polish_scale_multiplier) or polish_scale_multiplier<=0:
        raise ValueError('invalid polish scale multiplier')
    if requested_gap is not None and (not math.isfinite(requested_gap) or requested_gap<=0):
        raise ValueError('requested_gap must be positive and finite')
    if contract is not None and not isinstance(contract,LocalContract1D):
        raise TypeError('contract must be a LocalContract1D')
    oracle=ExactTailOracle(fun,mode=reuse,deterministic=deterministic,
        objective_revision=objective_revision,max_requests=max_requests,
        max_evaluations=max_requests,record_trace=trace)
    state=_proposal_create(oracle,seed,max_requests,bounds,x0)
    e=state.ev
    oracle.bind_phase(lambda:e.phase)
    if contract is None:
        contract=LocalContract1D(step_radius=(e.bounds[1]-e.bounds[0])/8.)
    units=None
    calibration=None
    logs=[]
    tail=[]

    def polish(reason):
        nonlocal units,calibration
        if units is None:
            vals=[q[1] for q in e.queries]
            spread=max(vals)-min(vals)
            if not math.isfinite(spread):
                raise FloatingPointError('paid-history scale overflows')
            identified=spread>0
            scale=(spread if identified else 1.)*polish_scale_multiplier
            units=UnitMap1D(e.bounds,False,scale,vals[0])
            calibration=dict(source='paid_prefix_before_first_polish',extra_calls=0,
                n_prefix=e.nfev,query_prefix_sha256=e.query_hash.hexdigest(),
                value_min=min(vals),value_max=max(vals),observed_span=spread,
                scale_identified=identified,value_scale=scale,offset=vals[0],
                coordinate_normalization=False,scale_multiplier=polish_scale_multiplier)
        late=reason=='reserve_fallback'
        before=oracle.accounting()
        if late:
            oracle.begin_tail_session(len(tail)+1)
        try:
            _integrated_polish(state,reason,polisher,units,contract,requested_gap)
        finally:
            if late:
                oracle.end_tail_session()
        if late:
            after=oracle.accounting()
            s=state.sessions[-1]
            tail.append(dict(session=len(tail)+1,request_start=s['n_start'],request_end=s['n_end'],
                n_requests=after['n_requests']-before['n_requests'],
                n_evaluations=after['n_evaluations']-before['n_evaluations'],
                n_cache_hits=after['n_cache_hits']-before['n_cache_hits'],
                same_session_hits=after['same_session_hits']-before['same_session_hits'],
                cross_session_hits=after['cross_session_hits']-before['cross_session_hits'],
                start_x=s['start_x'],end_best_x=s['end_best_x'],before_f=s['before_f'],after_f=s['after_f'],
                cap=s['cap'],native_success=s['native_success'],message=s['message'],
                exhausted=s['calls']==s['cap']))

    # Unchanged policy loop: nfev and all slice boundaries are REQUEST indices.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        warnings.simplefilter('ignore',RuntimeWarning)
        while e.nfev<e.budget:
            before=e.nfev
            reserve=state.remaining*state.ticket
            forced=state.remaining>0 and (state.finalizing or e.budget-e.nfev<=reserve)
            if forced:
                state.finalizing=True
                polish('reserve_fallback')
            elif state.remaining==4 and e.nfev>=int(e.budget*state.cfg.event_warmup_fraction):
                polish('early_clock')
            else:
                e.begin_slice(e.budget-reserve)
                try:
                    state.x=_sched_short_local(e,state.x)
                    state.x=_proposal_propose(state,proposal,seed%3,logs)
                    state.cycles+=1
                except _sched_SliceExhausted:
                    if e.slice_best_x is not None:
                        state.x=e.slice_best_x
            if e.nfev==before:
                raise RuntimeError('no progress in integrated budget loop')
    logical=_state_result(state,include_queries=trace)
    logical.update(x=e.best_x,fun=e.best_f,polisher=polisher,method=proposal,seed=seed,
        budget=max_requests,bounds=list(e.bounds),status='budget_exhausted',
        polish_cap_each=state.ticket,proposal_log=logs,calibration=calibration,version=__version__,
        algorithm='spiral_local_contract_v014',
        quality=dict(requested_gap=requested_gap,status='unverified',gap_upper=None,evidence_source=None,assumptions=[]),
        verification_calls=0,global_certified=False)
    account=oracle.accounting()
    if e.nfev!=account['n_requests'] or e.query_hash.hexdigest()!=account['request_sha256']:
        raise RuntimeError('oracle / request ledger mismatch')
    if account['n_requests']!=account['n_evaluations']+account['n_cache_hits']:
        raise RuntimeError('oracle accounting mismatch')
    if any(v>state.ticket for v in (t['n_requests'] for t in tail)):
        raise RuntimeError('tail request allowance exceeded')
    out=dict(x=e.best_x,fun=e.best_f,nfev=account['n_evaluations'],
        n_requests=e.nfev,n_cache_hits=account['n_cache_hits'],max_requests=max_requests,
        budget_basis='requests_no_reinvestment',reuse_mode=reuse,objective_revision=objective_revision,
        status='request_budget_exhausted',quality=copy.deepcopy(logical['quality']),
        global_certified=False,verification_calls=0,version=TAIL_REUSE_VERSION,
        accounting=account,tail_sessions=tail,logical_result=logical)
    if trace:
        out['oracle_trace']=oracle.records
    return out


# ============================================================================
# v0.17: replay a completed, exactly unchanged terminal local computation.
# The solver is not called on a hit; the paid transcript still advances the
# original REQUEST ledger. Saved evaluations are never reinvested here.
# ============================================================================
SESSION_REPLAY_VERSION = '0.17.0'


def _terminal_exact(value):
    """Hashable identity without rounding; signed zero remains distinct."""
    from dataclasses import fields, is_dataclass
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        return ('binary64', _tail_struct.pack('!d', float(value)))
    if is_dataclass(value):
        return (type(value).__qualname__, tuple(
            (f.name, _terminal_exact(getattr(value, f.name))) for f in fields(value)))
    if isinstance(value, (tuple, list)):
        return tuple(_terminal_exact(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _terminal_exact(v)) for k, v in value.items()))
    raise TypeError('unsupported terminal-key value: '+type(value).__name__)


class _TerminalSessionReuse:
    """Private, run-local cache. No objective revision can authorize cross-run reuse.

    A key covers all numerical inputs to the supported local solver. Absolute
    query counters, RNG streams and archive history are not local-solver inputs;
    their effects are replayed through the unchanged request ledger instead.
    Cached records must have native local success, fewer calls than the cap,
    zero verification calls, and EXACTLY unchanged archive x/f. Budget-limited,
    failed and improving sessions cannot authorize a whole-session replay.
    """
    _COUNTERS = ('njev', 'fd_collapses', 'fd_representability_fixes', 'fd_nonfinite')

    def __init__(self, *, enabled, oracle):
        if not isinstance(enabled, bool):
            raise TypeError('session_reuse must be bool')
        if enabled and oracle.mode != 'tail':
            raise ValueError('session replay requires reuse="tail"')
        self.enabled = enabled
        self.oracle = oracle
        self.entries = {}
        self.logs = []
        self.solver_calls = 0
        self.replays = 0
        self.replayed_requests = 0
        self.replayed_njev = 0

    def key(self, state, kind, units, contract, requested_gap):
        e = state.ev
        return _terminal_exact(dict(
            implementation=SESSION_REPLAY_VERSION,
            objective_revision=self.oracle.objective_revision,
            kind=kind, bounds=e.bounds, start_x=e.best_x, start_f=e.best_f,
            cap=state.ticket, units=units, contract=contract,
            requested_gap=requested_gap,
            relative_fd=e.relative, fd_relative=e.fd_relative,
            # The inherited native options are fixed in this implementation.
            native_options=dict(maxiter=100, gtol=1e-6, ftol=1e-12),
            cfg=state.cfg,
        ))

    @staticmethod
    def eligibility(session, queries):
        if not session.get('native_success', False):
            return False, 'not_native_success'
        if not 0 < session['calls'] < session['cap']:
            return False, 'cap_reached_or_empty'
        if session.get('verification_calls', 0) != 0:
            return False, 'external_evidence'
        if _terminal_exact(session['start_x']) != _terminal_exact(session['end_best_x']):
            return False, 'archive_position_changed'
        if _terminal_exact(session['before_f']) != _terminal_exact(session['after_f']):
            return False, 'archive_value_changed'
        if len(queries) != session['calls']:
            return False, 'transcript_length'
        # Defensive: all values and coordinates must be finite; no hidden success.
        if any(not math.isfinite(v) for q in queries for v in q[:2]):
            return False, 'nonfinite_transcript'
        return True, 'completed_exact_noop'

    def _preflight(self, state, entry):
        """No mutation on a cache miss, settings change or missing raw value."""
        e = state.ev
        count = len(entry['queries'])
        if count >= state.ticket or e.nfev + count > e.budget:
            return False
        for x, value, phase in entry['queries']:
            raw = self.oracle._cache.get(_tail_struct.pack('!d', x))
            if raw is None or _terminal_exact(raw[0]) != _terminal_exact(value):
                return False
        return True

    def _replay(self, state, reason, entry):
        e = state.ev
        n0, f0, x0 = e.nfev, e.best_f, e.best_x
        prefix = e.query_hash.hexdigest()
        physical_before = self.oracle.n_evaluations
        e.begin_slice(n0 + state.ticket)
        for x, expected, phase in entry['queries']:
            e.phase = phase
            value = e(x)  # raw-cache lookup; NOT a local-solver invocation
            if _terminal_exact(value) != _terminal_exact(expected):
                raise RuntimeError('terminal replay value changed')
            if self.oracle.record_trace:
                self.oracle.records[-1]['session_replayed'] = True
                self.oracle.records[-1]['source_terminal_session'] = entry['source_session']
        if self.oracle.n_evaluations != physical_before:
            raise RuntimeError('terminal replay unexpectedly called the objective')
        for field, delta in entry['counter_deltas'].items():
            setattr(e, field, getattr(e, field) + delta)
        e.phase = entry['end_phase']
        e.current_x, e.current_f = entry['end_current']
        state.last_gain = (f0 - e.best_f) / max(1., abs(f0))
        state.last_used_cap = (e.nfev - n0) == state.ticket
        state.last_polish_n, state.last_polish_best = e.nfev, e.best_f
        state.x = e.best_x
        session = copy.deepcopy(entry['session'])
        session.update(n_start=n0, n_end=e.nfev, before_f=f0, after_f=e.best_f,
            start_x=x0, end_best_x=state.x, reason=reason,
            relative_gain=state.last_gain,
            query_prefix_start=prefix, query_prefix_end=e.query_hash.hexdigest())
        state.sessions.append(session)
        state.remaining -= 1
        e.begin_slice(e.budget)
        self.replays += 1
        self.replayed_requests += len(entry['queries'])
        self.replayed_njev += entry['counter_deltas']['njev']

    def execute(self, state, reason, kind, units, contract, requested_gap, *, tail_number):
        e = state.ev
        n0 = e.nfev
        key = self.key(state, kind, units, contract, requested_gap)
        entry = self.entries.get(key) if self.enabled else None
        if entry is not None and self._preflight(state, entry):
            self._replay(state, reason, entry)
            self.logs.append(dict(tail_session=tail_number, mode='replayed',
                source_session=entry['source_session'], request_start=n0,
                request_end=e.nfev, requests=e.nfev-n0,
                saved_solver_invocations=1, eligibility='completed_exact_noop',
                terminal_key_sha256=hashlib.sha256(repr(key).encode()).hexdigest()))
            return
        counters = {f: getattr(e, f) for f in self._COUNTERS}
        self.solver_calls += 1
        _integrated_polish(state, reason, kind, units, contract, requested_gap)
        s = state.sessions[-1]
        queries = copy.deepcopy(e.queries[n0:e.nfev])
        eligible, why = self.eligibility(s, queries)
        if self.enabled and eligible:
            self.entries[key] = dict(session=copy.deepcopy(s), queries=queries,
                source_session=tail_number, end_phase=e.phase,
                end_current=(e.current_x, e.current_f),
                counter_deltas={f: getattr(e, f)-counters[f] for f in self._COUNTERS})
        self.logs.append(dict(tail_session=tail_number, mode='computed', source_session=None,
            request_start=n0, request_end=e.nfev, requests=e.nfev-n0,
            saved_solver_invocations=0, eligibility=why,
            terminal_key_sha256=hashlib.sha256(repr(key).encode()).hexdigest()))


def minimize_terminal_reuse_1d(fun: Callable[[float], float], *, x0: float=0.,
        bounds=(-16.,16.), seed: int=0, max_requests: int=1024,
        proposal: str='no_small33', polisher: str='lbfgsb',
        contract: LocalContract1D | None=None, requested_gap: float | None=None,
        polish_scale_multiplier: float=1., reuse: str='off', session_reuse: bool=False,
        deterministic: bool=False, objective_revision: str | None=None,
        trace: bool=False) -> dict:
    """Opt-in exact reuse of completed no-op tail sessions; prior APIs unchanged.

    session_reuse=True requires reuse='tail' and an immutable pure objective.
    Native local work is skipped ONLY for an exact terminal-key hit. Its transcript
    is still replayed through request accounting: same clocks, caps and archive.
    No saved work is reinvested. Logical derivative counts are retained for parity;
    session_accounting separately exposes actually executed local-solver calls.
    Global quality remains unverified. Serial use only, memory is run-local.
    """
    if polisher not in CONTRACT_GLOBAL_POLISHERS:
        raise ValueError('unknown integrated polisher')
    if proposal not in PROPOSALS_1D:
        raise ValueError('unknown proposal')
    if not math.isfinite(polish_scale_multiplier) or polish_scale_multiplier<=0:
        raise ValueError('invalid polish scale multiplier')
    if requested_gap is not None and (not math.isfinite(requested_gap) or requested_gap<=0):
        raise ValueError('requested_gap must be positive and finite')
    if contract is not None and not isinstance(contract,LocalContract1D):
        raise TypeError('contract must be a LocalContract1D')
    oracle=ExactTailOracle(fun,mode=reuse,deterministic=deterministic,
        objective_revision=objective_revision,max_requests=max_requests,
        max_evaluations=max_requests,record_trace=trace)
    manager=_TerminalSessionReuse(enabled=session_reuse,oracle=oracle)
    state=_proposal_create(oracle,seed,max_requests,bounds,x0)
    e=state.ev
    oracle.bind_phase(lambda:e.phase)
    if contract is None:
        contract=LocalContract1D(step_radius=(e.bounds[1]-e.bounds[0])/8.)
    units=None
    calibration=None
    logs=[]
    tail=[]

    def polish(reason):
        nonlocal units,calibration
        if units is None:
            vals=[q[1] for q in e.queries]
            spread=max(vals)-min(vals)
            if not math.isfinite(spread):
                raise FloatingPointError('paid-history scale overflows')
            identified=spread>0
            scale=(spread if identified else 1.)*polish_scale_multiplier
            units=UnitMap1D(e.bounds,False,scale,vals[0])
            calibration=dict(source='paid_prefix_before_first_polish',extra_calls=0,
                n_prefix=e.nfev,query_prefix_sha256=e.query_hash.hexdigest(),
                value_min=min(vals),value_max=max(vals),observed_span=spread,
                scale_identified=identified,value_scale=scale,offset=vals[0],
                coordinate_normalization=False,scale_multiplier=polish_scale_multiplier)
        late=reason=='reserve_fallback'
        before=oracle.accounting()
        if late:
            oracle.begin_tail_session(len(tail)+1)
        try:
            if late:
                manager.execute(state,reason,polisher,units,contract,requested_gap,
                    tail_number=len(tail)+1)
            else:
                manager.solver_calls += 1
                _integrated_polish(state,reason,polisher,units,contract,requested_gap)
        finally:
            if late:
                oracle.end_tail_session()
        if late:
            after=oracle.accounting()
            s=state.sessions[-1]
            tail.append(dict(session=len(tail)+1,request_start=s['n_start'],request_end=s['n_end'],
                n_requests=after['n_requests']-before['n_requests'],
                n_evaluations=after['n_evaluations']-before['n_evaluations'],
                n_cache_hits=after['n_cache_hits']-before['n_cache_hits'],
                same_session_hits=after['same_session_hits']-before['same_session_hits'],
                cross_session_hits=after['cross_session_hits']-before['cross_session_hits'],
                start_x=s['start_x'],end_best_x=s['end_best_x'],before_f=s['before_f'],after_f=s['after_f'],
                cap=s['cap'],native_success=s['native_success'],message=s['message'],
                exhausted=s['calls']==s['cap']))

    # Unchanged policy loop: nfev and all slice boundaries are REQUEST indices.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        warnings.simplefilter('ignore',RuntimeWarning)
        while e.nfev<e.budget:
            before=e.nfev
            reserve=state.remaining*state.ticket
            forced=state.remaining>0 and (state.finalizing or e.budget-e.nfev<=reserve)
            if forced:
                state.finalizing=True
                polish('reserve_fallback')
            elif state.remaining==4 and e.nfev>=int(e.budget*state.cfg.event_warmup_fraction):
                polish('early_clock')
            else:
                e.begin_slice(e.budget-reserve)
                try:
                    state.x=_sched_short_local(e,state.x)
                    state.x=_proposal_propose(state,proposal,seed%3,logs)
                    state.cycles+=1
                except _sched_SliceExhausted:
                    if e.slice_best_x is not None:
                        state.x=e.slice_best_x
            if e.nfev==before:
                raise RuntimeError('no progress in integrated budget loop')
    logical=_state_result(state,include_queries=trace)
    logical.update(x=e.best_x,fun=e.best_f,polisher=polisher,method=proposal,seed=seed,
        budget=max_requests,bounds=list(e.bounds),status='budget_exhausted',
        polish_cap_each=state.ticket,proposal_log=logs,calibration=calibration,version=__version__,
        algorithm='spiral_local_contract_v014',
        quality=dict(requested_gap=requested_gap,status='unverified',gap_upper=None,evidence_source=None,assumptions=[]),
        verification_calls=0,global_certified=False)
    account=oracle.accounting()
    if e.nfev!=account['n_requests'] or e.query_hash.hexdigest()!=account['request_sha256']:
        raise RuntimeError('oracle / request ledger mismatch')
    if account['n_requests']!=account['n_evaluations']+account['n_cache_hits']:
        raise RuntimeError('oracle accounting mismatch')
    if any(v>state.ticket for v in (t['n_requests'] for t in tail)):
        raise RuntimeError('tail request allowance exceeded')
    out=dict(x=e.best_x,fun=e.best_f,nfev=account['n_evaluations'],
        n_requests=e.nfev,n_cache_hits=account['n_cache_hits'],max_requests=max_requests,
        budget_basis='requests_no_reinvestment',reuse_mode=reuse,objective_revision=objective_revision,
        status='request_budget_exhausted',quality=copy.deepcopy(logical['quality']),
        global_certified=False,verification_calls=0,version=SESSION_REPLAY_VERSION,
        accounting=account,tail_sessions=tail,logical_result=logical)
    out['session_reuse_enabled']=session_reuse
    out['session_accounting']=dict(
        logical_polish_sessions=len(state.sessions),
        executed_solver_calls=manager.solver_calls,
        replayed_sessions=manager.replays,
        replayed_requests=manager.replayed_requests,
        logical_njev=e.njev,
        executed_njev=e.njev-manager.replayed_njev,
        reused_njev=manager.replayed_njev,
        cached_terminal_entries=len(manager.entries),
        session_records=manager.logs,
    )
    if manager.solver_calls+manager.replays != len(state.sessions):
        raise RuntimeError('session work accounting mismatch')
    if trace:
        out['oracle_trace']=oracle.records
    return out

# ============================================================================
# v0.18: fixed-scope compact replay. Earlier APIs remain byte-preserved.
# No objective-call savings beyond raw-value sharing, no reinvestment.
# ============================================================================
COMPACT_REPLAY_VERSION = '0.18.0'


@dataclass(frozen=True, slots=True)
class _CompactScope:
    """Owned scalar/frozen settings for one serial tail block, never updated."""
    kind: str
    units: UnitMap1D
    contract: LocalContract1D
    requested_gap: float | None
    bounds: tuple
    objective_revision: str
    fd_relative: float
    relative_fd: bool
    cfg: _sched_Config
    digest: str


@dataclass(frozen=True, slots=True)
class _CompactCapsule:
    key: tuple
    source_session: int
    rows: tuple
    raw_checks: tuple
    query_bytes: bytes
    phase_counts: tuple
    counter_deltas: tuple
    end_phase: str
    end_current: tuple
    # Privately owned report, read-only after capture. Nested data is shared only
    # inside this call and detached before returning a public mutable result.
    report: dict


def _compact_report_copy(value):
    """Copy a known plain-data result tree, not arbitrary Python objects."""
    if isinstance(value, dict):
        return {k: _compact_report_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_compact_report_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_compact_report_copy(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return value
    raise TypeError('non-plain diagnostic payload in compact replay')


class _CompactTerminalSessionReuse:
    """One owned fixed scope and at most one eligible terminal capsule.

    Only used by the synchronous public runner below. No callbacks expose state
    or a configuration mutation API. Construct a NEW manager to change numerical
    settings or the objective revision. Private-state mutation is unsupported.
    Cached raw data is still preflighted on every replay before changing counters.
    """
    _COUNTERS = _TerminalSessionReuse._COUNTERS

    def __init__(self, *, enabled, oracle):
        if not isinstance(enabled, bool):
            raise TypeError('session_reuse must be bool')
        if enabled and oracle.mode != 'tail':
            raise ValueError('session replay requires reuse="tail"')
        self.enabled = enabled
        self.oracle = oracle
        self.scope = None
        self.entry = None
        self.logs = []
        self.solver_calls = self.replays = self.replayed_requests = self.replayed_njev = 0
        self.scope_builds = 0
        self._report_indices = []

    def bind(self, state, kind, units, contract, requested_gap):
        if self.scope is not None:
            raise RuntimeError('compact scope is already bound; create a new context')
        # Construct privately owned frozen copies. Do not retain caller-owned
        # dataclass subclasses or nested configuration containers.
        from dataclasses import fields
        owned_units = UnitMap1D(tuple(units.bounds), units.coordinate_normalization,
                                units.value_scale, units.offset)
        owned_contract = LocalContract1D(**{
            f.name: getattr(contract, f.name) for f in fields(LocalContract1D)})
        owned_cfg = _sched_Config(**{
            f.name: getattr(state.cfg, f.name) for f in fields(_sched_Config)})
        e = state.ev
        spec = _terminal_exact(dict(
            implementation=COMPACT_REPLAY_VERSION,
            objective_revision=self.oracle.objective_revision,
            kind=kind, bounds=tuple(e.bounds), units=owned_units,
            contract=owned_contract, requested_gap=requested_gap,
            relative_fd=e.relative, fd_relative=e.fd_relative, cfg=owned_cfg,
            native_options=dict(maxiter=100, gtol=1e-6, ftol=1e-12)))
        digest = hashlib.sha256(repr(spec).encode()).hexdigest()
        self.scope = _CompactScope(kind, owned_units, owned_contract, requested_gap,
            tuple(e.bounds), self.oracle.objective_revision, e.fd_relative,
            e.relative, owned_cfg, digest)
        self.scope_builds += 1

    @staticmethod
    def key(state):
        return (_tail_struct.pack('!dd', state.ev.best_x, state.ev.best_f), state.ticket)

    def _preflight(self, state, cap):
        e, o = state.ev, self.oracle
        n = len(cap.rows)
        if not o._session or o.mode != 'tail' or state.remaining <= 0:
            return False
        if n >= state.ticket or e.nfev+n > e.budget or o.n_requests+n > o.max_requests:
            return False
        # Source values must remain in the exact raw cache. A missing cache is a
        # miss, not permission to evaluate an objective while claiming replay.
        for raw_key, value_bytes in cap.raw_checks:
            raw = o._cache.get(raw_key)
            if raw is None:
                return False
            if _tail_struct.pack('!d', raw[0]) != value_bytes:
                raise RuntimeError('raw-cache value corrupted before compact replay')
            if raw[3] >= o._session:
                return False
        return True

    def _replay(self, state, reason, cap):
        e, o = state.ev, self.oracle
        n0, f0, x0 = e.nfev, e.best_f, e.best_x
        prefix = e.query_hash.hexdigest()
        count = len(cap.rows)
        request0 = o.n_requests

        # All these points were already observed in this same run, and the
        # eligibility condition proves no query can improve the unchanged archive.
        # points/max_abs_x/improvements therefore need no change.
        e.query_hash.update(cap.query_bytes)
        o.request_hash.update(cap.query_bytes)
        e.queries.extend([list(row) for row in cap.rows])
        e.nfev += count
        o.n_requests += count
        o.n_hits += count
        o.cross_session_hits += count
        for phase, delta in cap.phase_counts:
            e.counts[phase] += delta
            o.request_phase_counts[phase] += delta
            o.hit_phase_counts[phase] += delta
        for name, delta in zip(self._COUNTERS, cap.counter_deltas):
            setattr(e, name, getattr(e, name)+delta)
        e.phase = cap.end_phase
        e.current_x, e.current_f = cap.end_current

        if o.record_trace:
            for i, ((x, value, phase), (raw_key, _)) in enumerate(zip(cap.rows, cap.raw_checks)):
                _, source_eval, source_request, source_session = o._cache[raw_key]
                o.records.append(dict(request=request0+i+1, evaluation=source_eval,
                    x=x, value=value, phase=phase, session=o._session, cache_hit=True,
                    source_request=source_request, source_session=source_session,
                    session_replayed=True, source_terminal_session=cap.source_session))

        state.last_gain = (f0-e.best_f)/max(1., abs(f0))
        state.last_used_cap = count == state.ticket
        state.last_polish_n, state.last_polish_best = e.nfev, e.best_f
        state.x = e.best_x
        # Copy-on-write top level. The private nested source report stays read-only
        # through the numerical loop; public copies are detached in finish_reports.
        session = dict(cap.report)
        session.update(n_start=n0, n_end=e.nfev, before_f=f0, after_f=e.best_f,
            start_x=x0, end_best_x=state.x, reason=reason,
            relative_gain=state.last_gain, query_prefix_start=prefix,
            query_prefix_end=e.query_hash.hexdigest())
        self._report_indices.append(len(state.sessions))
        state.sessions.append(session)
        state.remaining -= 1
        e.begin_slice(e.budget)
        self.replays += 1
        self.replayed_requests += count
        self.replayed_njev += cap.counter_deltas[0]

    def execute(self, state, reason, *, tail_number):
        if self.scope is None:
            raise RuntimeError('bind a compact scope before use')
        e, scope = state.ev, self.scope
        n0 = e.nfev
        key = self.key(state)
        entry = self.entry if self.enabled else None
        if entry is not None and entry.key == key and self._preflight(state, entry):
            self._replay(state, reason, entry)
            self.logs.append(dict(tail_session=tail_number, mode='replayed',
                source_session=entry.source_session, request_start=n0,
                request_end=e.nfev, requests=e.nfev-n0,
                saved_solver_invocations=1, eligibility='completed_exact_noop',
                dynamic_key_hex=key[0].hex(), allowance=key[1]))
            return
        counters = tuple(getattr(e, f) for f in self._COUNTERS)
        self.solver_calls += 1
        _integrated_polish(state, reason, scope.kind, scope.units,
                           scope.contract, scope.requested_gap)
        session = state.sessions[-1]
        queries = e.queries[n0:e.nfev]  # new outer slice, no deep copy
        eligible, why = _TerminalSessionReuse.eligibility(session, queries)
        # Preserve the last eligible entry on an ineligible miss. Because the
        # archive improves monotonically, a different incumbent cannot revert.
        if self.enabled and eligible:
            rows = tuple(tuple(row) for row in queries)
            raw_checks = tuple((_tail_struct.pack('!d', x), _tail_struct.pack('!d', v))
                               for x, v, _ in rows)
            query_bytes = b''.join(_tail_struct.pack('<dd', x, v) for x, v, _ in rows)
            phases = tuple(Counter(row[2] for row in rows).items())
            self.entry = _CompactCapsule(key, tail_number, rows, raw_checks,
                query_bytes, phases,
                tuple(getattr(e, f)-v for f, v in zip(self._COUNTERS, counters)),
                e.phase, (e.current_x, e.current_f), session)
        self.logs.append(dict(tail_session=tail_number, mode='computed', source_session=None,
            request_start=n0, request_end=e.nfev, requests=e.nfev-n0,
            saved_solver_invocations=0, eligibility=why,
            dynamic_key_hex=key[0].hex(), allowance=key[1]))

    def finish_reports(self, state):
        # Included in the public function and in end-to-end timing. Callers receive
        # independent mutable result trees, not aliases of another session's report.
        for index in self._report_indices:
            report = state.sessions[index]
            for key, value in tuple(report.items()):
                if isinstance(value, (dict, list, tuple)):
                    report[key] = _compact_report_copy(value)
        self._report_indices.clear()


def minimize_compact_terminal_1d(fun: Callable[[float], float], *, x0: float=0.,
        bounds=(-16.,16.), seed: int=0, max_requests: int=1024,
        proposal: str='no_small33', polisher: str='lbfgsb',
        contract: LocalContract1D | None=None, requested_gap: float | None=None,
        polish_scale_multiplier: float=1., reuse: str='off', session_reuse: bool=False,
        deterministic: bool=False, objective_revision: str | None=None,
        trace: bool=False) -> dict:
    """Compact fixed-scope version of exact completed-noop reuse; older APIs unchanged.

    session_reuse=True requires reuse='tail' and an immutable pure objective.
    Native local work is skipped ONLY for an exact terminal-key hit. Its transcript
    is still replayed through request accounting: same clocks, caps and archive.
    One owned numerical scope is fixed at tail entry. Query hashes and counters
    are updated from verified cached transcripts. Report detachment is paid before
    this API returns. No saved work is reinvested. Logical counts are retained;
    session_accounting separately exposes actually executed local-solver calls.
    Global quality remains unverified. Serial use only, memory is run-local.
    """
    if polisher not in CONTRACT_GLOBAL_POLISHERS:
        raise ValueError('unknown integrated polisher')
    if proposal not in PROPOSALS_1D:
        raise ValueError('unknown proposal')
    if not math.isfinite(polish_scale_multiplier) or polish_scale_multiplier<=0:
        raise ValueError('invalid polish scale multiplier')
    if requested_gap is not None and (not math.isfinite(requested_gap) or requested_gap<=0):
        raise ValueError('requested_gap must be positive and finite')
    if contract is not None and not isinstance(contract,LocalContract1D):
        raise TypeError('contract must be a LocalContract1D')
    oracle=ExactTailOracle(fun,mode=reuse,deterministic=deterministic,
        objective_revision=objective_revision,max_requests=max_requests,
        max_evaluations=max_requests,record_trace=trace)
    manager=_CompactTerminalSessionReuse(enabled=session_reuse,oracle=oracle)
    state=_proposal_create(oracle,seed,max_requests,bounds,x0)
    e=state.ev
    oracle.bind_phase(lambda:e.phase)
    if contract is None:
        contract=LocalContract1D(step_radius=(e.bounds[1]-e.bounds[0])/8.)
    units=None
    calibration=None
    logs=[]
    tail=[]

    def polish(reason):
        nonlocal units,calibration
        if units is None:
            vals=[q[1] for q in e.queries]
            spread=max(vals)-min(vals)
            if not math.isfinite(spread):
                raise FloatingPointError('paid-history scale overflows')
            identified=spread>0
            scale=(spread if identified else 1.)*polish_scale_multiplier
            units=UnitMap1D(e.bounds,False,scale,vals[0])
            calibration=dict(source='paid_prefix_before_first_polish',extra_calls=0,
                n_prefix=e.nfev,query_prefix_sha256=e.query_hash.hexdigest(),
                value_min=min(vals),value_max=max(vals),observed_span=spread,
                scale_identified=identified,value_scale=scale,offset=vals[0],
                coordinate_normalization=False,scale_multiplier=polish_scale_multiplier)
        late=reason=='reserve_fallback'
        before=oracle.accounting()
        if late:
            oracle.begin_tail_session(len(tail)+1)
        try:
            if late:
                if manager.scope is None:
                    manager.bind(state,polisher,units,contract,requested_gap)
                manager.execute(state,reason,tail_number=len(tail)+1)
            else:
                manager.solver_calls += 1
                _integrated_polish(state,reason,polisher,units,contract,requested_gap)
        finally:
            if late:
                oracle.end_tail_session()
        if late:
            after=oracle.accounting()
            s=state.sessions[-1]
            tail.append(dict(session=len(tail)+1,request_start=s['n_start'],request_end=s['n_end'],
                n_requests=after['n_requests']-before['n_requests'],
                n_evaluations=after['n_evaluations']-before['n_evaluations'],
                n_cache_hits=after['n_cache_hits']-before['n_cache_hits'],
                same_session_hits=after['same_session_hits']-before['same_session_hits'],
                cross_session_hits=after['cross_session_hits']-before['cross_session_hits'],
                start_x=s['start_x'],end_best_x=s['end_best_x'],before_f=s['before_f'],after_f=s['after_f'],
                cap=s['cap'],native_success=s['native_success'],message=s['message'],
                exhausted=s['calls']==s['cap']))

    # Unchanged policy loop: nfev and all slice boundaries are REQUEST indices.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        warnings.simplefilter('ignore',RuntimeWarning)
        while e.nfev<e.budget:
            before=e.nfev
            reserve=state.remaining*state.ticket
            forced=state.remaining>0 and (state.finalizing or e.budget-e.nfev<=reserve)
            if forced:
                state.finalizing=True
                polish('reserve_fallback')
            elif state.remaining==4 and e.nfev>=int(e.budget*state.cfg.event_warmup_fraction):
                polish('early_clock')
            else:
                e.begin_slice(e.budget-reserve)
                try:
                    state.x=_sched_short_local(e,state.x)
                    state.x=_proposal_propose(state,proposal,seed%3,logs)
                    state.cycles+=1
                except _sched_SliceExhausted:
                    if e.slice_best_x is not None:
                        state.x=e.slice_best_x
            if e.nfev==before:
                raise RuntimeError('no progress in integrated budget loop')
    manager.finish_reports(state)
    logical=_state_result(state,include_queries=trace)
    logical.update(x=e.best_x,fun=e.best_f,polisher=polisher,method=proposal,seed=seed,
        budget=max_requests,bounds=list(e.bounds),status='budget_exhausted',
        polish_cap_each=state.ticket,proposal_log=logs,calibration=calibration,version=__version__,
        algorithm='spiral_local_contract_v014',
        quality=dict(requested_gap=requested_gap,status='unverified',gap_upper=None,evidence_source=None,assumptions=[]),
        verification_calls=0,global_certified=False)
    account=oracle.accounting()
    if e.nfev!=account['n_requests'] or e.query_hash.hexdigest()!=account['request_sha256']:
        raise RuntimeError('oracle / request ledger mismatch')
    if account['n_requests']!=account['n_evaluations']+account['n_cache_hits']:
        raise RuntimeError('oracle accounting mismatch')
    if any(v>state.ticket for v in (t['n_requests'] for t in tail)):
        raise RuntimeError('tail request allowance exceeded')
    out=dict(x=e.best_x,fun=e.best_f,nfev=account['n_evaluations'],
        n_requests=e.nfev,n_cache_hits=account['n_cache_hits'],max_requests=max_requests,
        budget_basis='requests_no_reinvestment',reuse_mode=reuse,objective_revision=objective_revision,
        status='request_budget_exhausted',quality=copy.deepcopy(logical['quality']),
        global_certified=False,verification_calls=0,version=COMPACT_REPLAY_VERSION,
        accounting=account,tail_sessions=tail,logical_result=logical)
    out['session_reuse_enabled']=session_reuse
    out['session_accounting']=dict(
        logical_polish_sessions=len(state.sessions),
        executed_solver_calls=manager.solver_calls,
        replayed_sessions=manager.replays,
        replayed_requests=manager.replayed_requests,
        logical_njev=e.njev,
        executed_njev=e.njev-manager.replayed_njev,
        reused_njev=manager.replayed_njev,
        cached_terminal_entries=int(manager.entry is not None),
        fixed_scope_builds=manager.scope_builds,
        fixed_scope_sha256=manager.scope.digest if manager.scope else None,
        session_records=manager.logs,
    )
    if manager.solver_calls+manager.replays != len(state.sessions):
        raise RuntimeError('session work accounting mismatch')
    if trace:
        out['oracle_trace']=oracle.records
    return out

def _cli():
    import argparse
    parser = argparse.ArgumentParser(description='Spiral Opt: standard 1D core and experimental 2D polishing')
    parser.add_argument('--demo', choices=('1d', '2d'), default='1d')
    parser.add_argument('--budget', type=int, default=1024)
    args = parser.parse_args()
    if args.demo == '1d':
        f = lambda x: math.sin(2*x) + 0.5*math.cos(5*x) + 0.05*(x-2)**2
        out = minimize_1d(f, max_evals=args.budget)
        print(json.dumps({k:out[k] for k in ('x','fun','nfev','polish_calls','status','global_certified')}, indent=2))
    else:
        f = lambda x: 50*x[0]**2 + 0.5*(x[1]-0.7)**2
        for method in METHODS_2D:
            out = polish_2d(f, [0.,0.], method=method, max_evals=args.budget)
            print(json.dumps({k:out[k] for k in ('method','x','fun','nfev','stop_reason')}, indent=2))


if __name__ == '__main__':
    _cli()
