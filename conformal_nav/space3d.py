"""3D: streamlines of a source-sink potential flow around obstacles.

There is no complex potential in 3D, but the construction carries over:

    Phi = Phi_AB + sum_j sigma_j phi_j        (harmonic, no local minima)
    Phi_AB: unit source at A, unit sink at B
    phi_j : constant-strength source triangle j on an obstacle surface
    Neumann condition n . grad Phi = 0 at every triangle centroid (one dense solve)

Every streamline that leaves A ends at B (or at a stagnation point, a set of
measure zero). What changes against 2D:

- One stream function is not enough: a streamline is the intersection of two
  stream surfaces, so the straight A-B line of the "w-space" is a 1-parameter
  pick out of a 2-parameter family, labelled by the exit direction at A.
- Around ball-like obstacles 3D free space is simply connected: there is no
  circulation and only one homotopy class. The role of the complex warp kappa
  (arg = direction, |kappa| = strength) is taken by the exit direction in the
  A-B line frame: azimuth phi around the A-B axis (which way to bend) and polar
  angle theta from the axis (how much).

Frames: Global x  >  line frame (A = 0, B = e_z, |AB| = 1)  >  panel.
Path choice: sample exit directions on the cap theta < theta_max, trace all of
them at once (RK4 on the unit velocity field), keep those with clearance, pick
the cheapest (length + curvature), refine (theta, phi) locally.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import lu_factor, lu_solve

FOUR_PI = 4 * np.pi


# ------------------------------------------------------------------ obstacles
@dataclass
class Sphere:
    c: np.ndarray
    r: float

    def sdf(self, x):
        return np.linalg.norm(x - self.c, axis=-1) - self.r

    def mesh(self, subdiv=2):
        V, F = icosphere(subdiv)
        return self.c + self.r * V, F


@dataclass
class Box:
    lo: np.ndarray
    hi: np.ndarray
    room: bool = False          # True: the free space is INSIDE (walls of a room)

    def sdf(self, x):
        c, h = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2
        q = np.abs(x - c) - h
        out = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0)
        return -out if self.room else out

    def mesh(self, size=0.5):
        V, F = box_mesh(self.lo, self.hi, size)
        return (V, F[:, ::-1]) if self.room else (V, F)       # room: normals inward


def icosphere(subdiv=2):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9],
                  [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2],
                  [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
                  [8, 6, 7], [9, 8, 1]])
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(subdiv):
        cache, Vl, Fn = {}, list(V), []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = (Vl[a] + Vl[b]) / 2
                Vl.append(m / np.linalg.norm(m))
                cache[k] = len(Vl) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            Fn += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        V, F = np.array(Vl), np.array(Fn)
    return V, F


def box_mesh(lo, hi, size=0.5):
    """Triangulated box surface, outward normals, cells of about `size`."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    V, F = [], []
    for ax in range(3):
        for side in (0, 1):
            u, v = [a for a in range(3) if a != ax]
            nu = max(1, int(np.ceil((hi[u] - lo[u]) / size)))
            nv = max(1, int(np.ceil((hi[v] - lo[v]) / size)))
            su, sv = np.linspace(lo[u], hi[u], nu + 1), np.linspace(lo[v], hi[v], nv + 1)
            base = len(V)
            for a in su:
                for b in sv:
                    p = np.empty(3)
                    p[ax], p[u], p[v] = (hi if side else lo)[ax], a, b
                    V.append(p)
            for i in range(nu):
                for j in range(nv):
                    p00 = base + i * (nv + 1) + j
                    p10, p01, p11 = p00 + nv + 1, p00 + 1, p00 + nv + 2
                    # orientation: outward normal = +e_ax for side 1, -e_ax for side 0
                    flip = (side == 1) != ((u, v) in ((1, 2), (2, 0), (0, 1)))
                    t1, t2 = [p00, p10, p11], [p00, p11, p01]
                    F += [t1[::-1], t2[::-1]] if flip else [t1, t2]
    return np.array(V), np.array(F)


@dataclass
class Scene:
    obstacles: list
    room: Box = None

    def sdf(self, x):
        x = np.asarray(x, float)
        d = np.full(x.shape[:-1], np.inf)
        for o in self.obstacles + ([self.room] if self.room is not None else []):
            d = np.minimum(d, o.sdf(x))
        return d

    def sdf_grad(self, x, h=1e-4):
        g = np.stack([(self.sdf(x + h * e) - self.sdf(x - h * e)) / (2 * h) for e in np.eye(3)], -1)
        return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12)


# ------------------------------------------------------------------ the field
# 3-point interior quadrature on triangles (exact for quadratics)
_QB = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])


@dataclass
class Field3D:
    scene: Scene
    A: np.ndarray
    B: np.ndarray
    panel_size: float = 0.5
    sphere_subdiv: int = 2
    walls: bool = False         # room walls as flow boundaries (else: open space,
                                # the room only limits the clearance check)
    c: np.ndarray = field(init=False)

    def __post_init__(self):
        self.A, self.B = np.asarray(self.A, float), np.asarray(self.B, float)
        Vs, Fs = [], []
        room = [self.scene.room] if (self.walls and self.scene.room is not None) else []
        for o in self.scene.obstacles + room:
            V, F = o.mesh(self.sphere_subdiv) if isinstance(o, Sphere) else o.mesh(self.panel_size)
            Fs.append(F + sum(len(v) for v in Vs))
            Vs.append(V)
        V, F = np.concatenate(Vs), np.concatenate(Fs)
        T = V[F]                                              # (P, 3, 3)
        cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        self.area = 0.5 * np.linalg.norm(cr, axis=1)
        self.n = cr / (2 * self.area[:, None])                # outward (into the fluid)
        self.c = T.mean(axis=1)
        self.q = np.einsum("kj,pjd->pkd", _QB, T)             # (P, 3, 3) quadrature points
        self.tri = T
        self.P = len(F)
        self._solve()

    # -- elementary velocities
    def _panel_vel(self, x, idx=None):
        """(N, P, 3) velocity of unit source density on each panel (3-point rule)."""
        q = self.q if idx is None else self.q[idx]
        a = self.area if idx is None else self.area[idx]
        d = x[:, None, None, :] - q[None]                    # (N, P, 3, 3)
        r3 = np.maximum(np.linalg.norm(d, axis=-1), 1e-9) ** 3
        return (d / r3[..., None]).sum(axis=2) * (a / 3 / FOUR_PI)[None, :, None]

    def base_vel(self, x):
        dA, dB = x - self.A, x - self.B
        return (dA / np.linalg.norm(dA, axis=-1, keepdims=True) ** 3
                - dB / np.linalg.norm(dB, axis=-1, keepdims=True) ** 3) / FOUR_PI

    def _solve(self):
        # K_ij = n_i . v_j(c_i), summed over the 3 quadrature points of panel j;
        # n_i . (c_i - q) / r^3 = ((n.c)_i - (n q^T)_ij) * r^-3  -> BLAS
        pts = self.q.reshape(-1, 3)
        wq = np.repeat(self.area / 3 / FOUR_PI, 3)
        p2, c2 = (pts ** 2).sum(1), (self.c ** 2).sum(1)
        nc = (self.n * self.c).sum(1)
        K = np.empty((self.P, self.P))
        for s in range(0, self.P, 256):                       # rows in chunks (memory)
            cs, ns = self.c[s:s + 256], self.n[s:s + 256]
            r2 = np.maximum(c2[s:s + 256, None] + p2[None] - 2 * cs @ pts.T, 1e-18)
            G = (nc[s:s + 256, None] - ns @ pts.T) * r2 ** -1.5 * wq[None]
            K[s:s + 256] = G.reshape(len(cs), self.P, 3).sum(2)
        K[np.arange(self.P), np.arange(self.P)] = 0.5         # jump of a source sheet
        rhs = -np.einsum("pd,pd->p", self.base_vel(self.c), self.n)
        self.sigma = lu_solve(lu_factor(K), rhs)
        # after the solve the panels are just 3P weighted point sources
        self._pts = self.q.reshape(-1, 3)
        self._w = np.repeat(self.sigma * self.area / 3 / FOUR_PI, 3)
        self._wq = self._w[:, None] * self._pts
        self._p2 = (self._pts ** 2).sum(1)

    def velocity(self, x):
        """v(x) = base + sum_j w_j (x - q_j) / |x - q_j|^3, as two BLAS products:
        sum_j W_ij w_j (x_i - q_j) = x_i (W w)_i - (W (w q))_i with W = r^-3."""
        x = np.atleast_2d(x)
        v = self.base_vel(x)
        x2 = (x ** 2).sum(1)
        for s in range(0, len(x), 256):                      # chunk points (memory)
            xs = x[s:s + 256]
            r2 = np.maximum(x2[s:s + 256, None] + self._p2[None] - 2 * xs @ self._pts.T, 1e-18)
            W = r2 ** -1.5
            v[s:s + 256] += xs * (W @ self._w)[:, None] - W @ self._wq
        return v

    # -- line frame: A = 0, B = e_z
    def frame(self):
        ez = (self.B - self.A) / np.linalg.norm(self.B - self.A)
        a = np.array([1.0, 0, 0]) if abs(ez[0]) < 0.9 else np.array([0, 1.0, 0])
        ex = np.cross(a, ez)
        ex /= np.linalg.norm(ex)
        return ex, np.cross(ez, ex), ez

    def direction(self, theta, phi):
        """Exit direction for polar angle theta from A->B and azimuth phi."""
        ex, ey, ez = self.frame()
        th, ph = np.asarray(theta)[..., None], np.asarray(phi)[..., None]
        return np.sin(th) * (np.cos(ph) * ex + np.sin(ph) * ey) + np.cos(th) * ez

    # -- streamlines (batched RK4 on the unit velocity field, step ~ clearance)
    def trace(self, dirs, h_max=0.15, h_min=0.02, max_len=None, eps=0.05):
        dirs = np.atleast_2d(dirs)
        L_ab = np.linalg.norm(self.B - self.A)
        max_len = 4 * L_ab if max_len is None else max_len
        C = len(dirs)
        x = self.A + eps * dirs
        paths = [np.repeat(self.A[None], C, 0), x.copy()]
        active, done = np.ones(C, bool), np.zeros(C, bool)
        length = np.full(C, eps)

        def unit(p):
            v = self.velocity(p)
            return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        for _ in range(int(max_len / h_min)):
            if not active.any():
                break
            a = np.nonzero(active)[0]
            xa = x[a]
            dB = np.linalg.norm(xa - self.B, axis=-1)
            h = np.clip(0.5 * np.minimum(self.scene.sdf(xa), dB), h_min, h_max)[:, None]
            k1 = unit(xa)
            k2 = unit(xa + 0.5 * h * k1)
            k3 = unit(xa + 0.5 * h * k2)
            k4 = unit(xa + h * k3)
            xn = xa + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            length[a] += h[:, 0]
            arrived = np.linalg.norm(xn - self.B, axis=-1) < np.maximum(h[:, 0], 0.03) * 1.01
            xn[arrived] = self.B
            x[a] = xn
            hit = self.scene.sdf(xn) < 0
            fail = hit | (length[a] > max_len)
            done[a[arrived]] = True
            active[a[arrived | fail]] = False
            paths.append(x.copy())
        P = np.stack(paths, 1)
        out = []
        for c in range(C):
            p = P[c]
            last = len(p) - 1
            while last > 1 and np.allclose(p[last], p[last - 1]):
                last -= 1
            out.append(p[:last + 1])
        return out, done


# ------------------------------------------------------------------ planner
def path_length(p):
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def resample(p, ds):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    n = max(int(np.ceil(s[-1] / ds)), 2)
    t = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


def turning(p):
    d = np.diff(p, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 1e-9]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.arccos(np.clip(np.sum(d[1:] * d[:-1], axis=1), -1, 1))


@dataclass
class Candidate3D:
    theta: float
    phi: float
    path: np.ndarray
    ok: bool
    length: float
    clearance: float
    cost: float
    stream: np.ndarray = None


class Planner3D:
    def __init__(self, scene: Scene, clearance=0.1, w_curv=0.2, n_dirs=96, theta_max=1.75,
                 shorten=None, **field_kw):
        self.scene, self.clearance, self.w_curv = scene, clearance, w_curv
        self.n_dirs, self.theta_max, self.shorten = n_dirs, theta_max, shorten
        self.field_kw = field_kw

    def _evaluate(self, fld, th, ph):
        paths, done = fld.trace(fld.direction(th, ph))
        out = []
        for t, f, p, ok in zip(th, ph, paths, done):
            clr = float(self.scene.sdf(resample(p, 0.02)).min()) if ok else 0.0
            ok = bool(ok and clr >= self.clearance)
            L = path_length(p)
            cost = L + self.w_curv * float(np.sum(turning(resample(p, 0.05)) ** 2)) if ok else np.inf
            out.append(Candidate3D(float(t), float(f), p, ok, L, clr, cost))
        return out

    def plan(self, A, B, rng=0):
        fld = Field3D(self.scene, A, B, **self.field_kw)
        # Fibonacci points on the cap theta < theta_max (+ the straight exit)
        k = np.arange(self.n_dirs) + 0.5
        cos_t = 1 - (1 - np.cos(self.theta_max)) * k / self.n_dirs
        th = np.concatenate([[0.0], np.arccos(cos_t)])
        ph = np.concatenate([[0.0], (np.pi * (1 + 5 ** 0.5) * k) % (2 * np.pi)])
        cands = sorted(self._evaluate(fld, th, ph), key=lambda c: c.cost)
        r = np.random.default_rng(rng)
        step = np.sqrt(4 * np.pi * (1 - np.cos(self.theta_max)) / 2 / np.pi / self.n_dirs)
        for it in range(2):                                   # local refinement of the exit direction
            seeds = [c for c in cands[:3] if c.ok]
            if not seeds:
                break
            t2, p2 = [], []
            for c in seeds:
                for _ in range(6):
                    t2.append(abs(c.theta + r.normal(0, step / (it + 1))))
                    p2.append(c.phi + r.normal(0, step / (it + 1)) / max(np.sin(c.theta), 0.2))
            cands = sorted(cands + self._evaluate(fld, np.array(t2), np.array(p2)), key=lambda c: c.cost)
        if self.shorten is not None and cands[0].ok:
            best = cands[0]
            p = shorten3d(best.path, self.scene, self.shorten)
            if p is not best.path:
                best.stream, best.path, best.length = best.path, p, path_length(p)
        return cands, fld


def shorten3d(path, scene: Scene, clearance, levels=(0.2, 0.1, 0.05), iters=600, alpha=0.9, tol=1e-4):
    """String pulling with clearance (3D version of conformal_nav.shorten): the
    path stays in its homotopy class because every level is checked for chords
    that enter an obstacle."""
    path = np.asarray(path, float)
    A, B = path[0], path[-1]
    sA, sB = max(scene.sdf(A), 0), max(scene.sdf(B), 0)
    best, p = path, path
    for lev, ds in enumerate(levels):
        p = resample(p, ds)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        tgt = np.minimum(clearance, np.minimum(sA + 0.5 * s, sB + 0.5 * (s[-1] - s)))
        L0 = path_length(p)
        def project(n_pass):
            for _ in range(n_pass):
                v = scene.sdf(p[1:-1])
                bad = v < tgt[1:-1]
                if not bad.any():
                    return
                g = scene.sdf_grad(p[1:-1][bad])
                p[1:-1][bad] += np.minimum(tgt[1:-1][bad] - v[bad], ds)[:, None] * g

        for it in range(iters):
            p[1:-1] += alpha * (0.5 * (p[:-2] + p[2:]) - p[1:-1])
            project(3)
            if it % 20 == 19:
                L = path_length(p)
                if L0 - L < tol * L:
                    break
                L0 = L
        project(20)          # end on the constraint, not on the tension step
        fine = resample(p, 0.01)
        v = scene.sdf(fine)
        final = lev == len(levels) - 1
        if final:
            sf = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
            tf = np.minimum(clearance, np.minimum(sA + 0.5 * sf, sB + 0.5 * (sf[-1] - sf)))
            if np.any(v < tf - 0.25 * clearance):
                break
        elif np.any(v < -0.25 * ds):            # a chord entered an obstacle
            break
        if final and path_length(p) < path_length(path):
            best = p.copy()
    return best


# ------------------------------------------------------------------ baseline
def voxel_astar(scene: Scene, A, B, res=0.1, clearance=0.1, lo=None, hi=None):
    """26-connected A* on a voxel grid (free = sdf >= clearance), then
    line-of-sight shortcutting (any-angle, Theta*-like)."""
    import heapq
    lo = scene.room.lo if lo is None else np.asarray(lo, float)
    hi = scene.room.hi if hi is None else np.asarray(hi, float)
    shape = np.ceil((hi - lo) / res).astype(int)
    g = np.stack(np.meshgrid(*[lo[k] + (np.arange(shape[k]) + 0.5) * res for k in range(3)],
                             indexing="ij"), -1)
    free = scene.sdf(g) >= clearance
    s = tuple(np.clip(((A - lo) / res).astype(int), 0, shape - 1))
    t = tuple(np.clip(((B - lo) / res).astype(int), 0, shape - 1))
    free[s] = free[t] = True
    nb = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    cost = {d: res * np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) for d in nb}
    gs = {s: 0.0}
    parent = {s: None}
    tw = np.array(t)
    pq = [(0.0, s)]
    closed = set()
    while pq:
        _, u = heapq.heappop(pq)
        if u in closed:
            continue
        if u == t:
            break
        closed.add(u)
        for d in nb:
            v = (u[0] + d[0], u[1] + d[1], u[2] + d[2])
            if not (0 <= v[0] < shape[0] and 0 <= v[1] < shape[1] and 0 <= v[2] < shape[2]):
                continue
            if not free[v] or v in closed:
                continue
            ng = gs[u] + cost[d]
            if ng < gs.get(v, np.inf):
                gs[v] = ng
                parent[v] = u
                heapq.heappush(pq, (ng + res * np.linalg.norm(np.array(v) - tw), v))
    if t not in parent:
        return None
    cells = []
    u = t
    while u is not None:
        cells.append(u)
        u = parent[u]
    pts = lo + (np.array(cells[::-1]) + 0.5) * res
    pts[0], pts[-1] = A, B

    def los(a, b):
        n = int(np.ceil(np.linalg.norm(b - a) / (0.25 * res))) + 1
        q = a + (b - a) * np.linspace(0, 1, n)[:, None]
        return scene.sdf(q).min() >= clearance - 1e-9

    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not los(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return np.array(out)
