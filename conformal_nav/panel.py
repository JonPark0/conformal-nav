"""Line-frame panel planner: 1-D arrays only, no domain grid.

Frames (see frames.py):  Global z  >  Complex zeta = (z - A)/(B - A)  >  Local t
  - Complex frame: the A-B line is the real segment [0, 1].
  - Local frame of each boundary panel: the panel is the real segment [-1, 1].

Field (stream function Psi, w = Phi + i Psi):
  Psi = Psi_ss(zeta) + sum_j gamma_j * psi_j(zeta)
  - Psi_ss = arg(zeta / (1 - zeta)) : source at A, sink at B (flux 2 pi).
    It is 0 on the A-B segment; its branch cut lies on the real axis outside [0, 1].
  - psi_j: constant-strength vortex panel j, closed form in its local frame t:
        psi_j = -|h|/(2 pi) [2 ln|h| + Re((t+1)Log(t+1) - (t-1)Log(t-1)) - 2]
    single valued (no branch cut).
  Unknowns: gamma (one per panel) + one constant Psi value per body.
  Equations: Psi(midpoint_j) = c_body(j)          (body boundary is a streamline)
             sum_{j in body k} gamma_j L_j = Gamma_k  (circulation of body k)
  -> one dense (P + N) system, factorised once per query; the solution is
     linear in Gamma, so every homotopy candidate is a linear combination.

Path: the level set Psi = Psi(A+) through A in direction of B, i.e. the
pre-image of the straight line in the w-plane. Traced by predictor-corrector
continuation (Newton correction onto the exact level set), batched over all
candidates. Everything the tracer touches is a 1-D array: panel midpoints,
half-vectors, strengths, and the path itself.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.linalg import lu_factor, lu_solve

from .frames import Frame

TWO_PI = 2 * np.pi


# ------------------------------------------------------------------ geometry
def _dp(pts, tol):
    """Douglas-Peucker simplification of an open polyline."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    if abs(ab) < 1e-12:
        d = np.abs(pts - a)
    else:
        d = np.abs(((pts - a) * np.conj(ab)).imag) / abs(ab)
    k = int(np.argmax(d))
    if d[k] <= tol:
        return np.array([a, b])
    return np.concatenate([_dp(pts[:k + 1], tol)[:-1], _dp(pts[k:], tol)])


def simplify_loop(loop, tol, max_len):
    """Closed loop (no repeated end point) -> simplified + subdivided loop."""
    loop = np.asarray(loop, complex)
    k = int(np.argmax(np.abs(loop - loop[0])))         # split at farthest point
    a = _dp(np.concatenate([loop[:k + 1]]), tol)
    b = _dp(np.concatenate([loop[k:], loop[:1]]), tol)
    simp = np.concatenate([a[:-1], b[:-1]])
    out = []
    for p, q in zip(simp, np.roll(simp, -1)):
        n = max(1, int(np.ceil(abs(q - p) / max_len)))
        out.extend(p + (q - p) * np.arange(n) / n)
    return np.array(out)


def polygon_area(loop):
    x, y = loop.real, loop.imag
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


@dataclass
class Body:
    vertices: np.ndarray        # closed loop, global coordinates (no repeat)
    outer: bool = False         # room boundary enclosing the free space


def bodies_from_grid(gmap, seed, max_len=0.25, tol=None):
    """Extract boundary loops of the free-space component containing `seed`.
    Returns [outer, hole, hole, ...] (outer may be absent for open maps)."""
    import contourpy
    free = ~gmap.occ
    lab, _ = ndimage.label(free)
    i, j = gmap.to_cell(seed)
    comp = np.pad(lab == lab[i, j], 1).astype(float)
    lines = contourpy.contour_generator(z=comp).lines(0.5)
    tol = 0.5 * gmap.res if tol is None else tol
    loops = []
    for ln in lines:
        z = gmap.origin + gmap.res * ((ln[:, 0] - 1 + 0.5) + 1j * (ln[:, 1] - 1 + 0.5))
        if abs(z[0] - z[-1]) < 1e-9:
            z = z[:-1]
        if len(z) >= 3:
            loops.append(simplify_loop(z, tol, max_len))
    areas = [abs(polygon_area(l)) for l in loops]
    k = int(np.argmax(areas))
    bodies = [Body(loops[k], outer=True)]
    bodies += [Body(l) for n, l in enumerate(loops) if n != k]
    return bodies


def circle_body(c, r, n=48):
    return Body(c + r * np.exp(1j * np.linspace(0, TWO_PI, n, endpoint=False)))


def rect_body(x0, y0, x1, y1, max_len=0.2):
    loop = np.array([x0 + 1j * y0, x1 + 1j * y0, x1 + 1j * y1, x0 + 1j * y1])
    return Body(simplify_loop(loop, 1e-9, max_len))


# ------------------------------------------------------------------ the field
def _I(t):
    """Re((t+1)Log(t+1) - (t-1)Log(t-1)) - 2 = int_{-1}^{1} ln|t-u| du."""
    tp, tm = t + 1, t - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (tp * np.log(tp) - tm * np.log(tm)).real - 2
    return np.nan_to_num(r, nan=-2.0)


def _dlog(t):
    """Log(t+1) - Log(t-1)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(t + 1) - np.log(t - 1)


class LineFrameField:
    """Panel field of one query, expressed in the complex (line) frame."""

    def __init__(self, bodies, A, B):
        self.A, self.B = complex(A), complex(B)
        self.frame = Frame.line(A, B)                       # Global > Complex
        self.bodies = bodies
        mids, hs, owner, outer = [], [], [], []
        for k, b in enumerate(bodies):
            v = self.frame.to_local(b.vertices)
            p, q = v, np.roll(v, -1)
            mids.append((p + q) / 2)
            hs.append((q - p) / 2)                          # Complex > Local
            owner.append(np.full(len(v), k))
        self.mid = np.concatenate(mids)
        self.h = np.concatenate(hs)
        self.ah = np.abs(self.h)
        self.L = 2 * self.ah
        self.owner = np.concatenate(owner)
        self.P, self.N = len(self.mid), len(bodies)
        self.hole_idx = [k for k, b in enumerate(bodies) if not b.outer]
        self._solve()

    # -- elementary influences (1-D arrays over panels, broadcast over points)
    # Near panels (|t| <= NEAR) use the exact closed form; far panels use the
    # multipole series (no logarithm of complex numbers):
    #   Log(t+1) - Log(t-1) = 2 (1/t + 1/(3t^3) + 1/(5t^5) + ...)
    #   I(t) = 2 ln|t| - Re(1/(3t^2) + 1/(10t^4)) + ...
    NEAR2 = 9.0

    def _influence(self, zeta, want_psi=True, want_dw=True):
        """(n_pts, P) unit-strength stream function and/or dw/dzeta."""
        t = (np.asarray(zeta)[..., None] - self.mid) / self.h
        a2 = t.real ** 2 + t.imag ** 2
        near = a2 <= self.NEAR2
        with np.errstate(divide="ignore", invalid="ignore"):
            u = 1 / t
            u2 = u * u
            la2 = np.log(a2)
        psi = dw = None
        if want_psi:
            I = la2 - (u2 / 3 + u2 * u2 / 10).real
            if near.any():
                I[near] = _I(t[near])
            psi = -self.ah / TWO_PI * (2 * np.log(self.ah) + I)
        if want_dw:
            D = 2 * u * (1 + u2 / 3 + u2 * u2 / 5)
            if near.any():
                D[near] = _dlog(t[near])
            dw = -1j * self.ah / (TWO_PI * self.h) * D
        return psi, dw

    def _psi_unit(self, zeta):
        return self._influence(zeta, want_dw=False)[0]

    def _dw_unit(self, zeta):
        return self._influence(zeta, want_psi=False)[1]

    @staticmethod
    def psi_ss(zeta):
        return np.angle(zeta / (1 - zeta))

    @staticmethod
    def dw_ss(zeta):
        return 1 / zeta + 1 / (1 - zeta)

    # -- boundary system
    def _solve(self):
        P, N = self.P, self.N
        K = np.zeros((P + N, P + N))
        K[:P, :P] = self._psi_unit(self.mid)
        K[np.arange(P), P + self.owner] = -1.0
        for k in range(N):
            K[P + k, :P] = np.where(self.owner == k, self.L, 0.0)
        # Psi_ss at midpoints, unwrapped along each loop (branch cut of the pair)
        ss = self.psi_ss(self.mid)
        for k in range(N):
            m = self.owner == k
            ss[m] = np.unwrap(ss[m])
        rhs = np.zeros((P + N, 1 + len(self.hole_idx)))
        rhs[:P, 0] = -ss
        for n, k in enumerate(self.hole_idx):
            rhs[P + k, 1 + n] = 1.0                         # unit circulation
        X = lu_solve(lu_factor(K), rhs)
        self.g0 = X[:P, 0]                                  # Gamma = 0 strengths
        self.gk = X[:P, 1:].T                               # (n_holes, P)
        # circulation scale per hole: 4 pi r_eff U (gamma=1 ~ stagnation pts meet)
        self.scale = np.zeros(len(self.hole_idx))
        for n, k in enumerate(self.hole_idx):
            v = self.frame.to_local(self.bodies[k].vertices)
            r_eff = np.sqrt(abs(polygon_area(v)) / np.pi)
            U = abs(self.dw_ss(np.mean(v)))
            self.scale[n] = 4 * np.pi * r_eff * U

    def strengths(self, gammas):
        """(C, P) panel strengths for (C, n_holes) normalised circulations."""
        G = np.atleast_2d(gammas) * self.scale
        return self.g0 + G @ self.gk

    # -- field evaluation (points: (C,), strengths: (C, P))
    def psi(self, zeta, S):
        return self.psi_ss(zeta) + np.sum(self._psi_unit(zeta) * S, axis=-1)

    def dw(self, zeta, S):
        return self.dw_ss(zeta) + np.sum(self._dw_unit(zeta) * S, axis=-1)

    def psi_dw(self, zeta, S):
        ps, dw = self._influence(zeta)
        return (self.psi_ss(zeta) + np.sum(ps * S, axis=-1),
                self.dw_ss(zeta) + np.sum(dw * S, axis=-1))

    # -- batched predictor-corrector continuation of Psi = Psi0
    def trace(self, gammas, thetas=None, h_max=0.03, h_min=0.002, max_len=8.0, eps=1e-3):
        """thetas: exit angle at A relative to the A-B line (rad). Each exit angle
        is one horizontal line Psi = Psi(A) + theta of the w-plane."""
        S = self.strengths(gammas)
        C = S.shape[0]
        th = np.zeros(C) if thetas is None else np.broadcast_to(np.asarray(thetas, float), (C,))
        z = eps * np.exp(1j * th)
        psi0 = self.psi(z, S)
        paths = [np.zeros(C, complex), z.copy()]
        active = np.ones(C, bool)
        done = np.zeros(C, bool)
        length = np.full(C, eps)
        hmin_panel = 0.5 * self.ah.min()
        dprev = self.dw(z, S)
        for _ in range(int(max_len / h_min)):
            if not active.any():
                break
            a = np.nonzero(active)[0]
            za, Sa = z[a], S[a]
            # adaptive step: fraction of the distance to the nearest panel / to B
            dpan = np.min(np.abs(za[:, None] - self.mid), axis=1)
            h = np.clip(0.7 * np.minimum(dpan, np.abs(za - 1)), max(h_min, hmin_panel), h_max)
            v = np.conj(dprev[a])
            sp = np.abs(v)
            stalled = sp < 1e-9
            zp = za + h * v / np.where(stalled, 1, sp)
            for _ in range(2):                              # Newton onto the level set
                ps, d = self.psi_dw(zp, Sa)
                r = np.angle(np.exp(1j * (ps - psi0[a])))  # wrap 2 pi
                g = d.imag + 1j * d.real                    # grad Psi as complex
                zp = zp - r * g / np.maximum(np.abs(g) ** 2, 1e-18)
            dprev[a] = d
            length[a] += np.abs(zp - za)
            z[a] = zp
            arrived = np.abs(zp - 1) < np.maximum(h, 1e-3) * 1.01
            fail = stalled | (length[a] > max_len)
            done[a[arrived]] = True
            z[a[arrived]] = 1.0
            active[a[arrived | fail]] = False
            paths.append(z.copy())
        P = np.array(paths).T                               # (C, steps)
        out = []
        for c in range(C):
            p = P[c]
            # trim repeated tail after the candidate stopped
            last = len(p) - 1
            while last > 1 and p[last] == p[last - 1]:
                last -= 1
            out.append(self.frame.to_global(p[:last + 1]))
        return out, done

    def w_plane(self, path_global, gammas):
        S = self.strengths(gammas)
        z = self.frame.to_local(path_global)
        psi = self.psi(z, np.broadcast_to(S, (len(z), self.P)))
        psi = np.unwrap(psi)
        dz = np.diff(z)
        mid = (z[1:] + z[:-1]) / 2
        dphi = (self.dw(mid, np.broadcast_to(S, (len(mid), self.P))) * dz).real
        return np.concatenate([[0], np.cumsum(dphi)]), psi - psi[1]

    def to_offset(self, path_global):
        """1-D Frenet view along the A-B line: s (along), d (lateral), in metres."""
        z = self.frame.to_local(path_global) * abs(self.B - self.A)
        return z.real, z.imag


# ------------------------------------------------------------------ planner
def densify(p, ds):
    """Arclength cubic-spline resampling of a continuation path (points lie on
    the exact streamline, so the spline only fills in between them)."""
    from scipy.interpolate import CubicSpline
    seg = np.abs(np.diff(p))
    keep = np.concatenate([[True], seg > 1e-12])
    p = p[keep]
    if len(p) < 4:
        return p
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(p)))])
    cs = CubicSpline(s, np.c_[p.real, p.imag], bc_type="natural")
    t = np.linspace(0, s[-1], max(int(s[-1] / ds), 2) + 1)
    q = cs(t)
    return q[:, 0] + 1j * q[:, 1]


def _seg_dist(pts, a, b):
    """(n,) min distance from points to segments a->b (1-D arrays)."""
    ab = b - a
    t = np.clip(((pts[:, None] - a) * np.conj(ab)).real / np.maximum(np.abs(ab) ** 2, 1e-18), 0, 1)
    return np.min(np.abs(pts[:, None] - (a + t * ab)), axis=1)


@dataclass
class Candidate:
    gammas: np.ndarray
    path: np.ndarray
    ok: bool
    length: float
    clearance: float
    cost: float
    raw: np.ndarray = None      # continuation points (exactly on the level set)
    theta: float = 0.0          # exit angle at A (selects the w-plane line)
    stream: np.ndarray = None   # streamline before shortening (when shortened)

    @property
    def signs(self):
        return tuple(int(np.sign(g)) for g in self.gammas)


class PanelPlanner:
    """Planner on polygons (from a grid map, or given directly)."""

    def __init__(self, bodies=None, gmap=None, max_len=0.25, w_curv=0.2, min_clear=None,
                 corridor=None, tune_exit=True, shorten=None):
        """shorten: clearance (m) for tightening the best streamline in its
        homotopy class (conformal_nav.shorten); None keeps the streamline."""
        self.tune_exit = tune_exit
        self.shorten = shorten
        self._sdf = None
        self.gmap = gmap
        self.bodies = bodies
        self.max_len = max_len
        self.w_curv = w_curv
        self.min_clear = min_clear
        self.corridor = corridor

    def _bodies_for(self, A):
        if self.bodies is None or (self.gmap is not None and getattr(self, "_seed_lab", None)
                                   != self._label(A)):
            self.bodies = bodies_from_grid(self.gmap, A, self.max_len)
            self._seed_lab = self._label(A)
        return self.bodies

    def _label(self, A):
        if self.gmap is None:
            return None
        if not hasattr(self, "_lab"):
            self._lab, _ = ndimage.label(~self.gmap.occ)
        return self._lab[self.gmap.to_cell(A)]

    def _relevant(self, fld, A, B):
        cor = self.corridor if self.corridor is not None else 0.25
        out = []
        for n, k in enumerate(fld.hole_idx):
            v = fld.frame.to_local(fld.bodies[k].vertices)    # line frame: AB = [0,1]
            d = np.min(np.abs(v - np.clip(v.real, 0, 1)))
            if d < cor:
                out.append(n)
        return out

    def _touched(self, fld, paths, skip, tol=None):
        """Hole indices (into fld.hole_idx) whose boundary a path comes within tol of."""
        tol = self.max_len if tol is None else tol
        out = set()
        for n, k in enumerate(fld.hole_idx):
            if n in skip:
                continue
            v = fld.bodies[k].vertices
            for p in paths:
                if p is not None and _seg_dist(p, v, np.roll(v, -1)).min() < tol:
                    out.add(n)
                    break
        return out

    def _check(self, fld, path):
        """Clearance (metres) to all panels and inside-free-space test."""
        pts = path
        a = np.concatenate([b.vertices for b in fld.bodies])
        b = np.concatenate([np.roll(bd.vertices, -1) for bd in fld.bodies])
        # resample so that straight chords between continuation points are checked
        seg = np.abs(np.diff(pts))
        n = np.maximum(1, np.ceil(seg / (0.5 * self.max_len)).astype(int))
        fine = np.concatenate([p + (q - p) * np.arange(k) / k
                               for p, q, k in zip(pts[:-1], pts[1:], n)] + [pts[-1:]])
        clr = float(_seg_dist(fine, a, b).min())
        from matplotlib.path import Path
        inside_free = True
        xy = np.c_[fine.real, fine.imag]
        for bd in fld.bodies:
            poly = Path(np.c_[bd.vertices.real, bd.vertices.imag])
            ins = poly.contains_points(xy)
            if bd.outer and not ins.all():
                inside_free = False
            if not bd.outer and ins.any():
                inside_free = False
        if self.gmap is not None:
            q = (fine - self.gmap.origin) / self.gmap.res
            i = np.clip(np.floor(q.imag).astype(int), 0, self.gmap.H - 1)
            j = np.clip(np.floor(q.real).astype(int), 0, self.gmap.W - 1)
            if self.gmap.occ[i, j].any():
                inside_free = False
        return clr, inside_free

    def _evaluate(self, fld, G, T=None):
        T = np.zeros(len(G)) if T is None else np.asarray(T, float)
        paths, done = fld.trace(G, T)
        min_clear = self.min_clear if self.min_clear is not None else 0.0
        out = []
        ds = 0.25 * self.max_len
        for g, th, raw, ok in zip(G, T, paths, done):
            p = densify(raw, ds) if ok else raw
            clr, free = self._check(fld, p) if ok else (0.0, False)
            ok = bool(ok and free and clr >= min_clear)
            L = float(np.sum(np.abs(np.diff(p))))
            d = np.diff(p)
            d = d[np.abs(d) > 1e-12]
            curv = float(np.sum(np.angle(d[1:] / d[:-1]) ** 2)) if len(d) > 2 else 0.0
            cost = L + self.w_curv * curv if ok else np.inf
            out.append(Candidate(np.array(g), p, ok, L, clr, cost, raw, float(th)))
        return out

    def plan(self, A, B, refine=True, top=2, rng=0):
        A, B = complex(A), complex(B)
        bodies = self._bodies_for(A) if self.gmap is not None else self.bodies
        fld = LineFrameField(bodies, A, B)
        rel = self._relevant(fld, A, B)
        nh = len(fld.hole_idx)
        cands = []
        for _ in range(3):
            G = []
            for signs in itertools.product((1.0, -1.0), repeat=len(rel)):
                g = np.zeros(nh)
                g[rel] = signs
                G.append(g)
            G = np.array(G) if G else np.zeros((1, nh))
            cands = sorted(cands + self._evaluate(fld, G), key=lambda c: c.cost)
            if cands[0].ok:
                break
            # adaptive relevance: holes the failed paths actually ran into
            more = self._touched(fld, [c.raw for c in cands[:4]], set(rel))
            if not more:
                break
            rel = sorted(set(rel) | more)
        if refine:
            r = np.random.default_rng(rng)
            seeds = [c for c in cands[:top] if c.ok] or cands[:1]
            for it in range(2):
                batch, ths = [], []
                for c in seeds:
                    s = np.sign(c.gammas[rel])
                    base = np.abs(c.gammas[rel])
                    for f in (0.3, 0.6, 1.6) if (it == 0 and rel) else ():
                        g = c.gammas.copy(); g[rel] = s * base * f
                        batch.append(g); ths.append(c.theta)
                    if self.tune_exit:
                        for dt in ((-0.4, -0.2, 0.2, 0.4) if it == 0 else (-0.1, 0.1)):
                            batch.append(c.gammas.copy()); ths.append(c.theta + dt)
                    for _ in range((5 if it == 0 else 4) if rel else 0):
                        g = c.gammas.copy()
                        g[rel] = s * base * np.exp(r.normal(0, 0.6 / (it + 1), len(rel)))
                        batch.append(g)
                        ths.append(c.theta + (r.normal(0, 0.15) if self.tune_exit else 0.0))
                if not batch:
                    break
                new = self._evaluate(fld, np.array(batch), ths)
                cands = sorted(cands + new, key=lambda c: c.cost)
                seeds = [c for c in cands[:top] if c.ok] or cands[:1]
        if self.shorten is not None and cands and cands[0].ok:
            self._tighten(cands[0], bodies)
        return cands, fld, rel

    def _tighten(self, c, bodies):
        from .shorten import SDF, path_length, shorten
        if self.gmap is None:                       # polygons: raster around bodies + path
            sdf = SDF.from_bodies(bodies, points=c.path)
        else:                                       # grid: one SDF per map
            if self._sdf is None:
                self._sdf = SDF.from_gmap(self.gmap)
            sdf = self._sdf
        p = shorten(c.path, sdf, self.shorten)
        if p is not c.path:
            c.stream, c.path = c.path, p
            c.length = path_length(p)
