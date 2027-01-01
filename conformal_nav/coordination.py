"""Timing of several robots on fixed paths: who goes first, and how fast.

A path is cut into cells of equal arc length. Two paths are in conflict where
cells of one come within D_check of cells of the other; every connected region
of such cell pairs is passed by one robot first. The order is a constraint
between node times, T_second[m] >= T_first[n + 1], so it is linear in the start
delays and in the slowness u = dt/ds of the cells.

Nothing here knows about the flow field: paths come in as complex polylines.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .speed import Limits, curvature, profile_from


# ------------------------------------------------------------------ one robot
@dataclass
class Trajectory:
    path: np.ndarray            # complex nodes
    t: np.ndarray               # node times; t[0] is the start delay
    v_limit: np.ndarray         # speed limit per cell
    cell: np.ndarray = None     # arc length per cell (default: chord lengths)

    def at(self, t):
        """Position at time t (waits at the first node, parks at the last)."""
        p = np.interp(t, self.t, self.path.real) + 1j * np.interp(t, self.t, self.path.imag)
        return complex(p) if np.ndim(t) == 0 else p


@dataclass
class Track:
    """A path in cells of equal arc length with its speed limits."""
    points: np.ndarray          # M + 1 complex nodes
    ds: float                   # cell length (m), <= the requested one
    u_min: np.ndarray           # M, smallest slowness (s/m); ends: start / stop from rest
    u_solo: np.ndarray          # M, fastest slowness under the acceleration limits

    @property
    def times(self):
        """Node times of the fastest profile, starting at 0."""
        return self.node_times(self.u_solo)

    def node_times(self, u, delay=0.0):
        return delay + np.concatenate([[0.0], np.cumsum(np.asarray(u) * self.ds)])

    def trajectory(self, times=None):
        M = len(self.u_min)
        with np.errstate(divide="ignore"):
            v = 1 / self.u_min
        return Trajectory(self.points, self.times if times is None else np.asarray(times, float),
                          v, np.full(M, self.ds))


def _fastest_next(u, c):
    """Smallest x with u - x <= c x^3: the slowness after one cell of full
    acceleration (or, backwards, before one cell of full braking)."""
    lo, hi = 0.0, u
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if u - m > c * m ** 3:
            lo = m
        else:
            hi = m
    return hi


def _end_slowness(M, ds, lim):
    """Slowness of the first and last cell: start from rest, stop at the end."""
    if M == 1:                          # accelerate and brake within one cell
        u = np.sqrt(2 * (1 / lim.a_acc + 1 / lim.a_brake) / ds)
        return u, u
    return np.sqrt(2 / (lim.a_acc * ds)), np.sqrt(2 / (lim.a_brake * ds))


def make_track(path, clearance, lim: Limits = None, ds=0.1):
    """clearance: callable (complex points -> metres)."""
    lim = lim or Limits()
    p = np.asarray(path, complex)
    s = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(p)))])
    L = float(s[-1])
    if L < 1e-9:                        # a robot that stays where it is
        return Track(np.array([p[0], p[0]]), 0.0, np.zeros(1), np.zeros(1))
    M = max(1, int(np.ceil(L / ds - 1e-9)))
    si = np.linspace(0, L, M + 1)
    q = np.interp(si, s, p.real) + 1j * np.interp(si, s, p.imag)
    h = L / M
    _, _, v_clear, v_curv = profile_from(si, np.asarray(clearance(q), float), curvature(q, si), lim)
    v = np.minimum(v_clear, v_curv)
    u_min = 1 / np.minimum(v[1:], v[:-1])
    first, last = _end_slowness(M, h, lim)
    u_min[0] = max(u_min[0], first)
    u_min[-1] = max(u_min[-1], last)
    u = u_min.copy()
    for k in range(1, M):
        u[k] = max(u[k], _fastest_next(u[k - 1], h * lim.a_acc))
    for k in range(M - 2, -1, -1):
        u[k] = max(u[k], _fastest_next(u[k + 1], h * lim.a_brake))
    return Track(q, h, u_min, u)


# ------------------------------------------------------- conflicts and orders
@dataclass(frozen=True)
class Precedence:
    """T[second][cell_second] >= T[first][cell_first + 1]: `second` enters its
    cell only after `first` has left its own."""
    first: int
    cell_first: int
    second: int
    cell_second: int


@dataclass
class Conflict:
    """One connected region of cell pairs of robots i and j that are too close.
    i_first / j_first: constraints of each passing order, None if impossible."""
    i: int
    j: int
    i_first: tuple
    j_first: tuple
    cells: np.ndarray           # (n, 2) cell pairs


def _order(first, second, cf, cs, M_first):
    """Constraints for `first` passing a region before `second`; cf, cs: the
    region's cells of either robot. For each cell m of `second`, `first` must
    have left the last cell that conflicts with m; following is allowed."""
    if cf.max() == M_first - 1 or cs.min() == 0:
        return None             # `first` parks inside / `second` starts inside
    out, far = [], -1
    for m in np.unique(cs):
        n = int(cf[cs == m].max())
        if n > far:             # otherwise implied by an earlier cell
            out.append(Precedence(first, n, second, int(m)))
            far = n
    return tuple(out)


def find_conflicts(ti: Track, tj: Track, D_check, i=0, j=1):
    """Conflicts of two tracks. D_check must exceed the distance to keep by one
    cell length: then cell pairs outside all regions are safe everywhere."""
    ci = 0.5 * (ti.points[1:] + ti.points[:-1])
    cj = 0.5 * (tj.points[1:] + tj.points[:-1])
    lab, n = ndimage.label(np.abs(ci[:, None] - cj[None, :]) < D_check, structure=np.ones((3, 3)))
    out = []
    for k in range(1, n + 1):
        a, b = np.nonzero(lab == k)
        out.append(Conflict(i, j, _order(i, j, a, b, len(ci)), _order(j, i, b, a, len(cj)),
                            np.c_[a, b]))
    return out


def start_delays(times, precs):
    """Earliest start delays that satisfy precs with the node times fixed
    (longest paths), or None if the orders contradict each other."""
    d = np.zeros(len(times))
    edges = {}
    for p in precs:
        w = float(times[p.first][p.cell_first + 1] - times[p.second][p.cell_second])
        e = (p.first, p.second)
        edges[e] = max(edges.get(e, -np.inf), w)
    for _ in range(len(times) + 1):
        moved = False
        for (a, b), w in edges.items():
            if d[a] + w > d[b] + 1e-9:
                d[b] = d[a] + w
                moved = True
        if not moved:
            return d
    return None


def holds(precs, T, tol=1e-9):
    """Do the node times T satisfy all constraints?"""
    return all(T[p.second][p.cell_second] >= T[p.first][p.cell_first + 1] - tol for p in precs)


# ----------------------------------------------------------- speed optimisation
@dataclass
class Schedule:
    times: list                 # node times per robot, start delay included
    objective: float


def schedule_objective(tracks, times, w_smooth=0.05):
    """Sum of arrival times + w_smooth * total change of the slowness gradient."""
    out = 0.0
    for tr, t in zip(tracks, times):
        out += float(t[-1])
        if len(t) > 3:
            out += w_smooth * float(np.sum(np.abs(np.diff(t, 3)))) / tr.ds
    return out


def groups(n, precs):
    """Robots connected by constraints: [[robot, ...], ...] covering 0 .. n-1."""
    root = list(range(n))

    def find(a):
        while root[a] != a:
            a = root[a]
        return a
    for p in precs:
        root[find(p.first)] = find(p.second)
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


SAFETY = 1e-5                   # relative tightening of all limits (LP tolerance)
SLACK_COST = 1e3                # per second of violated passing order


class _Rows:
    """Sparse inequality rows A x <= b, added in blocks."""

    def __init__(self):
        self.r, self.c, self.v, self.b, self.n = [], [], [], [], 0

    def add(self, cols, vals, b):
        """cols, vals: (rows, entries) arrays (vals broadcast)."""
        cols = np.asarray(cols)
        m, k = cols.shape
        self.r.append(np.repeat(np.arange(self.n, self.n + m), k))
        self.c.append(cols.ravel())
        self.v.append(np.broadcast_to(vals, (m, k)).ravel())
        self.b.append(np.broadcast_to(b, m))
        self.n += m

    def matrix(self, n_var):
        return coo_matrix((np.concatenate(self.v), (np.concatenate(self.r), np.concatenate(self.c))),
                          shape=(self.n, n_var)).tocsr(), np.concatenate(self.b)


def _speed_lp(tracks, U, precs, lim, w_smooth):
    """One linear program around the slowness U: variables are the node times,
    bounds on |second difference of u|, and a slack per constraint. u^3 in the
    acceleration limits is replaced by its tangent at U, which lies below it, so
    every solution respects the true limits. Returns (times, total slack)."""
    size = [len(tr.points) for tr in tracks]
    off = np.concatenate([[0], np.cumsum(size)])
    n_t = int(off[-1])
    n_s = sum(max(m - 3, 0) for m in size)
    n_var = n_t + n_s + len(precs)
    cost = np.zeros(n_var)
    cost[off[1:] - 1] = 1.0
    cost[n_t:n_t + n_s] = w_smooth
    cost[n_t + n_s:] = SLACK_COST
    rows, s0 = _Rows(), n_t
    for tr, u, o, m in zip(tracks, U, off, size):
        k = o + np.arange(m - 1)
        rows.add(np.c_[k, k + 1], [1.0, -1.0], -tr.u_min * tr.ds * (1 + SAFETY))
        longest = np.maximum(1 / lim.v_min, 2 * tr.u_solo) * tr.ds
        rows.add(np.c_[k, k + 1], [-1.0, 1.0], longest)
        if m < 3:
            continue
        h, k = tr.ds, k[:-1]
        trip = np.c_[k, k + 1, k + 2]                   # u_k = (t_k+1 - t_k) / h
        for a, w, first in ((lim.a_acc, u[1:], True), (lim.a_brake, u[:-1], False)):
            c = h * a * (1 - SAFETY)
            g = 1 + 3 * c * w ** 2
            one = np.ones_like(g)
            # accelerate: u_k - g u_k+1 <= -2 c w^3;  brake: u_k+1 - g u_k <= -2 c w^3
            vals = np.c_[-one, one + g, -g] if first else np.c_[g, -one - g, one]
            rows.add(trip, vals / h, -2 * c * w ** 3)
        q = np.arange(m - 3)
        quad = np.c_[o + q, o + q + 1, o + q + 2, o + q + 3, s0 + q]
        for sign in (1.0, -1.0):
            rows.add(quad, np.r_[sign * np.array([-1.0, 3.0, -3.0, 1.0]) / h, -1.0], 0.0)
        s0 += m - 3
    if precs:
        p = np.array([(off[c.first] + c.cell_first + 1, off[c.second] + c.cell_second) for c in precs])
        rows.add(np.c_[p, n_t + n_s + np.arange(len(precs))], [1.0, -1.0, -1.0], 0.0)
    A, b = rows.matrix(n_var)
    r = linprog(cost, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
    if r.status != 0:
        return None
    return [r.x[o:o + m] for o, m in zip(off, size)], float(r.x[n_t + n_s:].sum())


def _optimise_group(tracks, precs, lim, w_smooth, iters):
    U = [tr.u_solo for tr in tracks]
    best = None
    d = start_delays([tr.times for tr in tracks], precs)
    if d is not None:
        T = [tr.times + x for tr, x in zip(tracks, d)]
        best = Schedule(T, schedule_objective(tracks, T, w_smooth))
    last = np.inf
    for _ in range(iters):
        r = _speed_lp(tracks, U, precs, lim, w_smooth)
        if r is None:
            break
        T, slack = r
        U = [np.diff(t) / tr.ds if tr.ds > 0 else tr.u_solo for tr, t in zip(tracks, T)]
        obj = schedule_objective(tracks, T, w_smooth)
        if slack <= 1e-6 and (best is None or obj < best.objective):
            best = Schedule(T, obj)
        merit = obj + SLACK_COST * slack
        if merit > last - 1e-3 * abs(last):
            break
        last = merit
    return best


def optimise_speed(tracks, precs, lim: Limits, w_smooth=0.05, iters=10):
    """Start delays and speeds of all robots for given passing orders, or None
    if none were found. Never worse than start delays alone when those exist.
    Sequential linear programs, one per group of robots that share constraints."""
    times, total = [None] * len(tracks), 0.0
    for g in groups(len(tracks), precs):
        pos = {r: n for n, r in enumerate(g)}
        sub = [Precedence(pos[p.first], p.cell_first, pos[p.second], p.cell_second)
               for p in precs if p.first in pos]
        s = _optimise_group([tracks[r] for r in g], sub, lim, w_smooth, iters)
        if s is None:
            return None
        total += s.objective
        for r, t in zip(g, s.times):
            times[r] = t
    return Schedule(times, total)


# ---------------------------------------------------------------- verification
@dataclass
class Violation:
    kind: str                   # "distance" | "map" | "speed" | "acceleration"
    robots: tuple
    time: float
    value: float


def closest_approach(a: Trajectory, b: Trajectory):
    """(distance, time) of the closest approach over all t >= 0, exactly: both
    robots move linearly between the merged node times, so does the offset."""
    t = np.unique(np.concatenate([[0.0], a.t, b.t]))
    r = a.at(t) - b.at(t)
    if len(t) == 1:
        return float(abs(r[0])), float(t[0])
    d = np.diff(r)
    n2 = np.abs(d) ** 2
    w = np.clip(-(r[:-1] * np.conj(d)).real / np.where(n2 > 0, n2, 1.0), 0, 1)
    dist = np.abs(r[:-1] + w * d)
    k = int(np.argmin(dist))
    return float(dist[k]), float(t[k] + w[k] * (t[k + 1] - t[k]))


def _map_violation(tr, gmap):
    for k, (p, q) in enumerate(zip(tr.path[:-1], tr.path[1:])):
        n = max(1, int(np.ceil(abs(q - p) / (0.25 * gmap.res))))
        w = np.arange(n + 1) / n
        c = (p + w * (q - p) - gmap.origin) / gmap.res
        i, j = np.floor(c.imag).astype(int), np.floor(c.real).astype(int)
        out = (i < 0) | (j < 0) | (i >= gmap.H) | (j >= gmap.W)
        bad = out | gmap.occ[np.clip(i, 0, gmap.H - 1), np.clip(j, 0, gmap.W - 1)]
        if bad.any():
            m = int(np.argmax(bad))
            return float(tr.t[k] + w[m] * (tr.t[k + 1] - tr.t[k]))
    return None


def verify(trajs, D, lim: Limits, gmap=None, tol=1e-6):
    """Independent check of a finished plan; [] when it is safe. Reports the
    worst violation of each kind per robot (distance: per pair)."""
    out = []
    for i in range(len(trajs)):
        for j in range(i + 1, len(trajs)):
            d, t = closest_approach(trajs[i], trajs[j])
            if not d >= D - tol:            # also catches nan
                out.append(Violation("distance", (i, j), t, d))
    for i, tr in enumerate(trajs):
        if gmap is not None:
            t = _map_violation(tr, gmap)
            if t is not None:
                out.append(Violation("map", (i,), t, 0.0))
        chord = np.abs(np.diff(tr.path))
        L = chord if tr.cell is None else np.maximum(tr.cell, chord)
        dt = np.diff(tr.t)
        if L.sum() < 1e-9:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(L > 0, L / dt, 0.0)
        over = v - tr.v_limit
        k = int(np.argmax(over))
        if over[k] > tol or dt.min() < 0:
            out.append(Violation("speed", (i,), float(tr.t[k]), float(v[k])))
        M = len(L)
        first, last = _end_slowness(M, L[0], lim)[0], _end_slowness(M, L[-1], lim)[1]
        if dt[0] < first * L[0] - tol:
            out.append(Violation("acceleration", (i,), float(tr.t[0]), float(v[0] / dt[0])))
        if dt[-1] < last * L[-1] - tol:
            out.append(Violation("acceleration", (i,), float(tr.t[-1]), float(-v[-1] / dt[-1])))
        if M > 1:
            a = np.diff(v) / (0.5 * (dt[1:] + dt[:-1]))
            over = np.maximum(a - lim.a_acc, -a - lim.a_brake)
            k = int(np.argmax(over))
            if over[k] > tol:
                out.append(Violation("acceleration", (i,), float(tr.t[k + 1]), float(a[k])))
    return out
