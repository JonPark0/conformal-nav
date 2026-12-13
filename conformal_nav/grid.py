"""Grid (costmap) based complex-potential planner for arbitrary obstacle shapes.

Velocity field on the free space of an occupancy grid:

    V = grad(Phi_AB) + sum_k Gamma_k * grad(theta_k)

- Phi_AB  : harmonic, Phi=0 on a small disk at A, Phi=1 on a small disk at B,
            no-flux (Neumann) on obstacles and map border.
- theta_k : harmonic "angle" function of hole k (multi-valued: jumps by 1 across
            a cut from the obstacle to the border), Neumann on all boundaries.
            Its gradient is a pure circulation around obstacle k with no flux
            through any obstacle. It depends only on the map, not on A/B.

Every term is harmonic with zero normal flux on obstacles, so streamlines of V
never enter obstacles. The path is the streamline leaving A toward B, i.e. the
pre-image of the straight line Psi = const in the w = Phi + i Psi plane.
Gamma_k (sign = side, magnitude = detour) selects the homotopy class.
V is linear in Gamma, so changing Gamma costs no new solve.
"""
from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, optimize
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu, spsolve


# --------------------------------------------------------------------------- map
class GridMap:
    """Occupancy grid. occ[i, j] True = occupied. Row i -> y, column j -> x
    (ROS OccupancyGrid convention: cell (i, j) center at
    origin + ((j + .5) * res, (i + .5) * res))."""

    def __init__(self, occ, res=0.05, origin=0j, robot_radius=0.0):
        occ = np.asarray(occ, bool)
        if robot_radius > 0:
            r = int(np.ceil(robot_radius / res))
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            occ = ndimage.binary_dilation(occ, structure=(xx ** 2 + yy ** 2) <= r * r)
        self.occ = occ
        self.res = float(res)
        self.origin = complex(origin)
        self.H, self.W = occ.shape
        # distance (world units) from each cell center to nearest occupied cell
        self.dist = ndimage.distance_transform_edt(~occ) * self.res
        self._label_obstacles()

    # coordinates
    def to_cell(self, z):
        q = (complex(z) - self.origin) / self.res
        return int(np.floor(q.imag)), int(np.floor(q.real))

    def to_world(self, i, j):
        return self.origin + self.res * ((j + 0.5) + 1j * (i + 0.5))

    def inside(self, i, j):
        return 0 <= i < self.H and 0 <= j < self.W

    def _label_obstacles(self):
        lab, n = ndimage.label(self.occ)
        border = set(np.unique(np.concatenate(
            [lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
        self.labels = lab
        # holes = obstacle components not touching the border (they need circulation)
        self.holes = [k for k in range(1, n + 1) if k not in border]


# ------------------------------------------------------------------ the solver
class GridSolver:
    """Pre-computes the map-dependent fields (Laplacian, theta_k).
    Call field(A, B) per query: one extra sparse solve."""

    def __init__(self, gmap: GridMap, seed=None):
        self.m = gmap
        free = ~gmap.occ
        if seed is not None:  # restrict to the free component containing seed
            lab, _ = ndimage.label(free)
            i, j = gmap.to_cell(seed)
            free = lab == lab[i, j]
        self.free = free
        idx = -np.ones(free.shape, int)
        idx[free] = np.arange(free.sum())
        self.idx = idx
        self.n = int(free.sum())

        # edges between 4-neighbours (right and up), both free
        H, W = free.shape
        ex = free[:, :-1] & free[:, 1:]
        ey = free[:-1, :] & free[1:, :]
        self.ex, self.ey = ex, ey
        pi, pj = np.nonzero(ex)
        qi, qj = np.nonzero(ey)
        p = np.concatenate([idx[pi, pj], idx[qi, qj]])
        q = np.concatenate([idx[pi, pj + 1], idx[qi + 1, qj]])
        self._edges = (p, q)
        ones = np.ones(len(p))
        A = coo_matrix((ones, (p, q)), shape=(self.n, self.n))
        A = (A + A.T).tocsr()
        deg = np.asarray(A.sum(axis=1)).ravel()
        self.L = (coo_matrix((deg, (np.arange(self.n), np.arange(self.n))),
                             shape=(self.n, self.n)) - A).tocsr()

        self.holes = [k for k in gmap.holes]
        self.theta_V = [self._theta_field(k) for k in self.holes]

    # ---------------------------------------------------------------- helpers
    def _grad(self, u_grid, sx=None, sy=None):
        """Cell-centred gradient from face differences (no flux through
        obstacles). sx/sy: jump corrections on faces (for multi-valued u)."""
        r = self.m.res
        fx = np.zeros((self.m.H, self.m.W - 1))
        d = u_grid[:, 1:] - u_grid[:, :-1]
        if sx is not None:
            d = d - sx
        fx[self.ex] = d[self.ex] / r
        fy = np.zeros((self.m.H - 1, self.m.W))
        d = u_grid[1:, :] - u_grid[:-1, :]
        if sy is not None:
            d = d - sy
        fy[self.ey] = d[self.ey] / r
        vx = np.zeros((self.m.H, self.m.W))
        vy = np.zeros((self.m.H, self.m.W))
        vx[:, :-1] += fx; vx[:, 1:] += fx
        vy[:-1, :] += fy; vy[1:, :] += fy
        V = 0.5 * (vx + 1j * vy)
        V[~self.free] = 0
        return V

    def _to_grid(self, u):
        g = np.zeros((self.m.H, self.m.W))
        g[self.free] = u
        return g

    def _theta_field(self, k):
        """Circulation field around hole k with unit circulation (ccw)."""
        lab = self.m.labels
        cells = np.argwhere(lab == k)
        # start the cut inside the hole: a horizontal pair of hole cells, topmost
        pairs = [(i, j) for i, j in cells if j + 1 < self.m.W and lab[i, j + 1] == k]
        if pairs:
            i0, j0 = max(pairs, key=lambda c: c[0])
        else:  # 1-cell-wide obstacle: cut along its right edge
            i0, j0 = max(map(tuple, cells), key=lambda c: c[0])
        # vertical cut between columns j0 and j0+1 going up (+i) from row i0
        sx = np.zeros((self.m.H, self.m.W - 1))
        if j0 + 1 < self.m.W:
            sx[i0 + 1:, j0] = 1.0
        sx[~self.ex] = 0.0
        # RHS: (L u)_p = -sum_n s_pn  ->  left cell gets -1, right cell +1
        b = np.zeros(self.n)
        ii = np.nonzero(sx[:, j0])[0] if j0 + 1 < self.m.W else []
        for i in ii:
            b[self.idx[i, j0]] -= 1.0
            b[self.idx[i, j0 + 1]] += 1.0
        if not hasattr(self, "_Lfix"):
            Lf = self.L.tolil()
            Lf[0, :] = 0
            Lf[0, 0] = 1
            self._Lfix = splu(Lf.tocsc())
        b[0] = 0.0
        u = self._Lfix.solve(b)
        return self._grad(self._to_grid(u), sx=sx)

    def _phi_field(self, A, B, ra):
        m = self.m
        Z = m.to_world(*np.mgrid[0:m.H, 0:m.W])
        dA = (np.abs(Z - A) <= ra) & self.free
        dB = (np.abs(Z - B) <= ra) & self.free
        if not dA.any() or not dB.any():
            raise ValueError("A or B is not in free space")
        val = np.zeros((m.H, m.W)); val[dB] = 1.0
        dir_ = (dA | dB)[self.free]
        I = ~dir_
        Lc = self.L.tocsc()
        LII = Lc[I][:, I]
        LID = Lc[I][:, dir_]
        u = np.zeros(self.n)
        u[dir_] = val[self.free][dir_]
        u[I] = spsolve(LII.tocsc(), -LID @ u[dir_])
        return self._grad(self._to_grid(u)), u

    def field(self, A, B, ra=None):
        A, B = complex(A), complex(B)
        for z in (A, B):
            i, j = self.m.to_cell(z)
            if not self.m.inside(i, j) or not self.free[i, j]:
                raise ValueError(f"point {z} is occupied, outside, or unreachable")
        ra = ra if ra is not None else 1.5 * self.m.res
        V_phi, phi = self._phi_field(A, B, ra)
        # Gamma scale per hole: 4 pi r_eff U  (gamma=1 ~ stagnation points meet)
        scale = []
        sp = np.abs(V_phi)
        for k in self.holes:
            hole = self.m.labels == k
            rim = ndimage.binary_dilation(hole) & self.free
            U = sp[rim].mean() if rim.any() else 0.0
            r_eff = np.sqrt(hole.sum() / np.pi) * self.m.res
            scale.append(4 * np.pi * r_eff * U)
        return PotentialField(self, A, B, ra, V_phi, phi, np.array(scale))


# --------------------------------------------------------------- the field
class PotentialField:
    def __init__(self, solver, A, B, ra, V_phi, phi, scale):
        self.s, self.A, self.B, self.ra = solver, A, B, ra
        self.V_phi, self.phi, self.scale = V_phi, phi, scale

    def velocity_grid(self, gammas):
        V = self.V_phi.copy()
        for g, sc, Vt in zip(gammas, self.scale, self.s.theta_V):
            if g:
                V = V + g * sc * Vt
        return V

    def trace(self, gammas, h=None, max_len=None, theta=None):
        m = self.s.m
        h = h or 0.5 * m.res
        max_len = max_len or 6 * (m.H + m.W) * m.res
        V = self.velocity_grid(gammas)
        Vx, Vy = V.real, V.imag

        def interp(z):
            q = (z - m.origin) / m.res
            x, y = q.real - 0.5, q.imag - 0.5
            j, i = int(np.floor(x)), int(np.floor(y))
            if not (0 <= i < m.H - 1 and 0 <= j < m.W - 1):
                return None
            tx, ty = x - j, y - i
            w = ((1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty)
            vx = w[0] * Vx[i, j] + w[1] * Vx[i, j + 1] + w[2] * Vx[i + 1, j] + w[3] * Vx[i + 1, j + 1]
            vy = w[0] * Vy[i, j] + w[1] * Vy[i, j + 1] + w[2] * Vy[i + 1, j] + w[3] * Vy[i + 1, j + 1]
            v = complex(vx, vy)
            a = abs(v)
            return v / a if a > 1e-12 else None

        if theta is None:
            theta = np.angle(self.B - self.A)
        z = self.A + (self.ra + 0.5 * m.res) * np.exp(1j * theta)
        pts = [self.A, z]
        for _ in range(int(max_len / h)):
            if abs(z - self.B) <= self.ra + m.res:
                pts.append(self.B)
                return np.array(pts), True
            k1 = interp(z)
            if k1 is None: break
            k2 = interp(z + h / 2 * k1)
            if k2 is None: break
            k3 = interp(z + h / 2 * k2)
            if k3 is None: break
            k4 = interp(z + h * k3)
            if k4 is None: break
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            pts.append(z)
        return np.array(pts), False

    def w_plane(self, path, gammas):
        """(Phi, Psi) along path by integrating V.dz and V x dz (flux).
        Psi stays ~constant for a true streamline."""
        V = self.velocity_grid(gammas)
        m = self.s.m
        mid = (path[1:] + path[:-1]) / 2
        q = (mid - m.origin) / m.res
        i = np.clip(np.floor(q.imag).astype(int), 0, m.H - 1)
        j = np.clip(np.floor(q.real).astype(int), 0, m.W - 1)
        v = V[i, j]
        dz = np.diff(path)
        dphi = (np.conj(v) * dz).real      # v . dz
        dpsi = (np.conj(v) * dz).imag      # v x dz  (flux across the path)
        return np.concatenate([[0], np.cumsum(dphi)]), np.concatenate([[0], np.cumsum(dpsi)])


# ------------------------------------------------------------ evaluation
def path_length(p):
    return float(np.sum(np.abs(np.diff(p))))


def curvature_cost(p):
    d = np.diff(p)
    d = d[np.abs(d) > 1e-12]
    ang = np.angle(d[1:] / d[:-1])
    return float(np.sum(ang ** 2))


def clearance(p, gmap: GridMap):
    q = (p - gmap.origin) / gmap.res
    i = np.clip(np.floor(q.imag).astype(int), 0, gmap.H - 1)
    j = np.clip(np.floor(q.real).astype(int), 0, gmap.W - 1)
    return float(gmap.dist[i, j].min())


@dataclass
class Candidate:
    gammas: np.ndarray
    path: np.ndarray
    ok: bool
    length: float
    clearance: float
    cost: float

    @property
    def signs(self):
        return tuple(int(np.sign(g)) for g in self.gammas if g != 0)


class Planner:
    def __init__(self, gmap: GridMap, w_curv=0.2, min_clear=None, corridor=None):
        self.m = gmap
        self.w_curv = w_curv
        self.min_clear = gmap.res if min_clear is None else min_clear
        self.corridor = corridor
        self.solver = None

    def _relevant(self, A, B):
        """Holes whose cells lie within `corridor` of segment AB."""
        cor = self.corridor if self.corridor is not None else 0.25 * abs(B - A)
        out = []
        ab = B - A
        for n, k in enumerate(self.solver.holes):
            ii, jj = np.nonzero(self.m.labels == k)
            z = self.m.to_world(ii, jj)
            t = np.clip(((z - A) * np.conj(ab)).real / abs(ab) ** 2, 0, 1)
            if np.min(np.abs(z - (A + t * ab))) < cor:
                out.append(n)
        return out

    def evaluate(self, fld, gammas):
        p, reached = fld.trace(gammas)
        clr = clearance(p, self.m)
        ok = reached and clr >= self.min_clear
        L = path_length(p)
        cost = L + self.w_curv * curvature_cost(p) if ok else np.inf
        return Candidate(np.array(gammas, float), p, ok, L, clr, cost)

    def plan(self, A, B, magnitudes=(0.6, 1.0, 1.5), refine=True, top=3):
        A, B = complex(A), complex(B)
        if self.solver is None or not self.solver.free[self.m.to_cell(A)]:
            self.solver = GridSolver(self.m, seed=A)
        fld = self.solver.field(A, B)
        rel = self._relevant(A, B)
        nh = len(self.solver.holes)
        cands = []
        for signs in itertools.product((+1, -1), repeat=len(rel)):
            for g in magnitudes:
                gam = np.zeros(nh)
                for s, k in zip(signs, rel):
                    gam[k] = s * g
                cands.append(self.evaluate(fld, gam))
        cands.sort(key=lambda c: c.cost)
        if refine and rel:
            refined = [self._refine(fld, c, rel) for c in cands[:top] if c.ok]
            cands = sorted(refined + cands, key=lambda c: c.cost)
        return cands, fld, rel

    def _refine(self, fld, cand, rel):
        """Continuous optimisation of |Gamma_k| (signs fixed) with Nelder-Mead."""
        signs = np.sign(cand.gammas[rel])
        x0 = np.log(np.abs(cand.gammas[rel]))

        def build(x):
            g = cand.gammas.copy()
            g[rel] = signs * np.exp(np.clip(x, -3, 1.5))
            return g

        def obj(x):
            c = self.evaluate(fld, build(x))
            return c.cost if c.ok else 1e6

        res = optimize.minimize(obj, x0, method="Nelder-Mead",
                                options=dict(maxfev=40 * max(1, len(rel)), xatol=1e-2, fatol=1e-3))
        best = self.evaluate(fld, build(res.x))
        return best if best.cost <= cand.cost else cand


# ------------------------------------------------------------ ROS map I/O
def read_pgm(path):
    with open(path, "rb") as f:
        data = f.read()
    tokens, pos = [], 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    magic, w, h, maxv = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    pos += 1
    if magic == b"P5":
        dt = np.uint8 if maxv < 256 else ">u2"
        img = np.frombuffer(data, dtype=dt, count=w * h, offset=pos).reshape(h, w)
    elif magic == b"P2":
        img = np.array(data[pos:].split()[:w * h], int).reshape(h, w)
    else:
        raise ValueError("unsupported PGM")
    return img.astype(float) / maxv


def load_ros_map(yaml_path, robot_radius=0.0):
    """Load a map_server map (yaml + pgm). Unknown cells are treated as occupied."""
    import os
    meta = {}
    with open(yaml_path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    img = read_pgm(os.path.join(os.path.dirname(yaml_path), meta["image"]))
    if int(meta.get("negate", 0)):
        img = 1.0 - img
    p_occ = 1.0 - img
    free = p_occ < float(meta.get("free_thresh", 0.196))
    occ = ~free
    occ = occ[::-1]                      # image row 0 is the top -> flip to y-up
    ox, oy = [float(v) for v in meta["origin"].strip("[]").split(",")[:2]]
    return GridMap(occ, float(meta["resolution"]), complex(ox, oy), robot_radius)
