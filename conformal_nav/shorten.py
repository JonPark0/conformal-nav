"""Tighten a streamline inside its own homotopy class.

The streamline (pre-image of the straight A-B line) fixes WHICH WAY around
every obstacle the robot goes, and it is a valid, collision-free initial guess.
It stays mid-corridor, though, so it is longer than necessary. Here the warp is
relaxed: the path is pulled taut like a string (discrete Laplacian = gradient
of length) while a signed distance field keeps every point at least
`clearance` away from the obstacles. The result is the shortest path of the
same homotopy class with clearance >= c: straight segments joined by arcs of
radius >= c around convex corners, so the curvature stays bounded by ~1/c.

Coarse-to-fine (string spacing 0.3 -> 0.15 -> 0.075 m) keeps the number of
iterations small; nothing here needs the field again, only 1-D arrays of points.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


class SDF:
    """Signed distance (m) to the obstacle boundary of an occupancy grid
    (> 0 in free space), bilinear on cell centres, with gradient."""

    def __init__(self, occ, res, origin=0j):
        occ = np.pad(np.asarray(occ, bool), 1, constant_values=True)   # map edge = wall
        d_out = ndimage.distance_transform_edt(~occ) * res
        d_in = ndimage.distance_transform_edt(occ) * res
        self.s = np.where(occ, -(d_in - 0.5 * res), d_out - 0.5 * res)
        self.res = float(res)
        self.origin = complex(origin) - res * (1 + 1j)                 # padding shift
        self._caps = {}

    def cap(self, c, frac=0.8):
        """Attainable clearance field: min(c, frac * T - half a cell), where T(x)
        is the radius of the largest free ball that contains x (local thickness,
        ~ the half-width of a narrow passage). frac < 1 leaves lateral room in
        passages, so the string does not have to ride the ridge."""
        if c not in self._caps:
            res = self.res
            T = np.maximum(self.s, 0.0)
            for k in range(1, max(1, int(np.ceil(c / res))) + 1):
                yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
                fits = ndimage.binary_dilation(self.s >= k * res, structure=xx ** 2 + yy ** 2 <= k * k)
                T[fits] = np.maximum(T[fits], k * res)
            self._caps[c] = np.where(self.s > 0, np.minimum(c, frac * T - 0.5 * res), c)
        return self._caps[c]

    @classmethod
    def from_gmap(cls, gmap):
        return cls(gmap.occ, gmap.res, gmap.origin)

    @classmethod
    def from_bodies(cls, bodies, res=0.05, margin=1.0, points=()):
        """Rasterise polygons (outer body = free inside, holes = occupied).
        The raster covers the bodies and `points` (e.g. the path) + margin;
        without an outer body its edge acts as a wall."""
        from matplotlib.path import Path
        allv = np.concatenate([b.vertices for b in bodies] + [np.asarray(points, complex).ravel()])
        lo = complex(allv.real.min() - margin, allv.imag.min() - margin)
        W = int(np.ceil((allv.real.max() + margin - lo.real) / res))
        H = int(np.ceil((allv.imag.max() + margin - lo.imag) / res))
        yy, xx = np.mgrid[0:H, 0:W]
        pts = np.c_[(lo.real + (xx.ravel() + 0.5) * res), (lo.imag + (yy.ravel() + 0.5) * res)]
        occ = np.zeros(H * W, bool)
        for b in bodies:
            ins = Path(np.c_[b.vertices.real, b.vertices.imag]).contains_points(pts)
            occ |= ~ins if b.outer else ins
        return cls(occ.reshape(H, W), res, lo)

    def __call__(self, z, field=None):
        """value, gradient (as complex) at points z (1-D complex array)."""
        s = self.s if field is None else field
        q = (np.asarray(z) - self.origin) / self.res - (0.5 + 0.5j)
        H, W = s.shape
        x = np.clip(q.real, 0, W - 1.001)
        y = np.clip(q.imag, 0, H - 1.001)
        j, i = x.astype(int), y.astype(int)
        fx, fy = x - j, y - i
        s00, s01 = s[i, j], s[i, j + 1]
        s10, s11 = s[i + 1, j], s[i + 1, j + 1]
        v = (s00 * (1 - fx) * (1 - fy) + s01 * fx * (1 - fy)
             + s10 * (1 - fx) * fy + s11 * fx * fy)
        gx = ((s01 - s00) * (1 - fy) + (s11 - s10) * fy) / self.res
        gy = ((s10 - s00) * (1 - fx) + (s11 - s01) * fx) / self.res
        return v, gx + 1j * gy


def resample(p, ds):
    """Uniform arclength resampling (end points kept)."""
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(p)))])
    n = max(int(np.ceil(s[-1] / ds)), 2)
    t = np.linspace(0, s[-1], n + 1)
    return np.interp(t, s, p.real) + 1j * np.interp(t, s, p.imag)


def path_length(p):
    return float(np.sum(np.abs(np.diff(p))))


def envelope(f, q, slope):
    """1-D Lipschitz lower envelope along the polyline q:
    min_j f_j + slope * arclength(i, j)  (two passes)."""
    s = slope * np.concatenate([[0], np.cumsum(np.abs(np.diff(q)))])
    fwd = s + np.minimum.accumulate(f - s)
    bwd = -s + np.minimum.accumulate((f + s)[::-1])[::-1]
    return np.minimum(fwd, bwd)


def shorten(path, sdf: SDF, clearance=0.2, levels=(0.15, 0.075, 0.0375), iters=600,
            alpha=0.5, tol=1e-5, slope=0.5):
    """Shortest path in the homotopy class of `path` with clearance >= c.
    The target is relaxed where less is available (SDF.cap: narrow passages
    the path goes through) and near A and B (to what the end points have);
    along the path it may rise only with `slope` (1-D envelope), so it does not
    jump at the mouth of a narrow gap.
    Each level is accepted only if the whole polyline stays out of the
    obstacles (no jump through a wall = homotopy kept); otherwise the previous
    level's result is kept. Returns the original path if nothing passes."""
    path = np.asarray(path, complex)
    A, B = path[0], path[-1]
    sA, sB = sdf(np.array([A, B]))[0]
    capf = sdf.cap(clearance)
    # never closer than half a cell (or than the streamline itself already is)
    floor = max(0.0, min(0.5 * sdf.res, float(sdf(resample(path, 0.25 * sdf.res))[0].min())))

    def target(q):
        f = sdf(q, capf)[0]
        f[0], f[-1] = min(f[0], max(sA, 0)), min(f[-1], max(sB, 0))
        return np.maximum(envelope(f, q, slope), floor)

    def project(q, passes):
        for _ in range(passes):
            c = target(q)[1:-1]
            v, g = sdf(q[1:-1])
            bad = v < c
            if not bad.any():
                break
            n = g[bad] / np.maximum(np.abs(g[bad]), 1e-9)
            q[1:-1][bad] += np.minimum(c[bad] - v[bad], 0.5 * ds) * n

    def valid(q, final):
        v, _ = sdf(q)
        if np.any(v < target(q) - sdf.res) or np.any(v < 0.5 * floor):
            return False
        # chords between nodes: on the last level the clearance target holds
        # everywhere; on coarse levels a chord may cut a corner slightly but
        # never cross an obstacle (that would change the homotopy class)
        fine = resample(q, 0.25 * sdf.res)
        v, _ = sdf(fine)
        if final:
            return not (np.any(v < target(fine) - sdf.res) or np.any(v < 0.5 * floor))
        return not np.any(v < -0.25 * ds)

    best = path
    p = path
    for lev, ds in enumerate(levels):
        p = resample(p, ds)
        L0 = path_length(p)
        for it in range(iters):
            p[1:-1] += alpha * (0.5 * (p[:-2] + p[2:]) - p[1:-1])
            project(p, 2)
            if it % 20 == 19:
                L = path_length(p)
                if L0 - L < tol * L:
                    break
                L0 = L
        project(p, 20)
        final = lev == len(levels) - 1
        if not valid(p, final):
            break
        if final and path_length(p) < path_length(path):
            best = p.copy()
    return best
