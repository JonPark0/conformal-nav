"""Reference planners for the evaluation.

shortest_path  Euclidean shortest path on the inflated map: visibility graph
               over the convex corners of the free-space boundary polygons
               (conformal_nav.panel.bodies_from_grid, simplified to half a cell)
               + Dijkstra. The yardstick for "length / optimal": a path cannot
               be shorter than this (up to the half-cell simplification).
apf            classic artificial potential field (attractive + repulsive,
               gradient descent; Khatib 1986). It has local minima: the U-trap
               scenario shows the property the harmonic field does not have.
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .panel import bodies_from_grid, polygon_area


def _convex_corners(bodies, eps=1e-9):
    """Vertices where the obstacle side is convex (where shortest paths bend)."""
    out = []
    for b in bodies:
        v = b.vertices
        ccw = polygon_area(v) > 0
        a, c = np.roll(v, 1), np.roll(v, -1)
        cross = ((v - a) * np.conj(c - v)).imag * -1          # z-component of (v-a) x (c-v)
        # hole (obstacle inside): convex where the turn follows the loop orientation;
        # outer boundary (obstacle outside): where it turns against it
        conv = cross > eps if ccw else cross < -eps
        if b.outer:
            conv = ~conv & (np.abs(cross) > eps)
        out.append(v[conv])
    return np.concatenate(out) if out else np.zeros(0, complex)


def _edges(bodies):
    a = np.concatenate([b.vertices for b in bodies])
    b = np.concatenate([np.roll(bd.vertices, -1) for bd in bodies])
    return a, b


def _cross(u, v):
    return u.real * v.imag - u.imag * v.real


class VisibilityGraph:
    """Visibility graph of one free-space component of an inflated GridMap.
    Built once per map (and component); queries add A and B."""

    def __init__(self, gmap, seed, tol=None):
        self.gmap = gmap
        self.bodies = bodies_from_grid(gmap, seed, max_len=1e9, tol=tol)
        self.ea, self.eb = _edges(self.bodies)
        self.V = V = _convex_corners(self.bodies)
        n = len(V)
        I, J, W = [], [], []
        for i in range(n):
            j = np.arange(i + 1, n)
            ok = self._visible(V[i], V[j])
            I += [i] * int(ok.sum()); J += list(j[ok]); W += list(np.abs(V[j[ok]] - V[i]))
        self._I, self._J, self._W = np.array(I, int), np.array(J, int), np.array(W)

    def _visible(self, p, Q, samples=None):
        """(len(Q),) segment p-Q[k] crosses no boundary edge (proper crossings)
        and its interior samples are free on the grid."""
        Q = np.atleast_1d(np.asarray(Q, complex))
        out = np.ones(len(Q), bool)
        a, b = self.ea, self.eb
        d = b - a
        for s in range(0, len(Q), 64):
            q = Q[s:s + 64, None]
            r = q - p
            den = _cross(r, d)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = _cross(a - p, d) / den
                u = _cross(a - p, r) / den
            e = 1e-7
            hit = (np.abs(den) > 1e-12) & (t > e) & (t < 1 - e) & (u > e) & (u < 1 - e)
            out[s:s + 64] = ~hit.any(axis=1)
        # interior samples on the grid (catches segments through an obstacle
        # between two of its own corners)
        m = self.gmap
        idx = np.nonzero(out)[0]
        if len(idx):
            L = np.abs(Q[idx] - p)
            k = max(2, int(np.ceil(L.max() / (0.5 * m.res))))
            t = np.linspace(0, 1, k + 1)[1:-1]
            P = p + (Q[idx, None] - p) * t
            qq = (P - m.origin) / m.res
            ii = np.clip(np.floor(qq.imag).astype(int), 0, m.H - 1)
            jj = np.clip(np.floor(qq.real).astype(int), 0, m.W - 1)
            # tolerate grazing: a sample counts as blocked only if its cell and
            # all four edge neighbours are occupied
            occ = m.occ
            blocked = (occ[ii, jj] & occ[np.clip(ii + 1, 0, m.H - 1), jj] & occ[np.clip(ii - 1, 0, m.H - 1), jj]
                       & occ[ii, np.clip(jj + 1, 0, m.W - 1)] & occ[ii, np.clip(jj - 1, 0, m.W - 1)])
            out[idx] = ~blocked.any(axis=1)
        return out

    def query(self, A, B):
        """Shortest polyline A -> B (complex array) or None."""
        A, B = complex(A), complex(B)
        n = len(self.V)
        nodes = np.concatenate([self.V, [A, B]])
        I, J, W = [self._I], [self._J], [self._W]
        for k, z in ((n, A), (n + 1, B)):
            ok = self._visible(z, nodes[:n])
            I.append(np.full(int(ok.sum()), k)); J.append(np.nonzero(ok)[0]); W.append(np.abs(nodes[:n][ok] - z))
        if self._visible(A, np.array([B]))[0]:
            return np.array([A, B])
        I, J, W = np.concatenate(I), np.concatenate(J), np.concatenate(W)
        G = coo_matrix((W, (I, J)), shape=(n + 2, n + 2)).tocsr()
        dist, pred = dijkstra(G, directed=False, indices=n, return_predecessors=True)
        if not np.isfinite(dist[n + 1]):
            return None
        path, k = [n + 1], n + 1
        while k != n:
            k = pred[k]
            path.append(k)
        return nodes[path[::-1]]


def shortest_path(gmap, A, B):
    return VisibilityGraph(gmap, A).query(A, B)


def apf(gmap, A, B, k_att=1.0, k_rep=0.5, d0=0.6, step=0.02, max_steps=4000, tol=0.1):
    """Gradient descent on U = k_att * |x - B| (conic) + k_rep/2 (1/d - 1/d0)^2.
    Returns (path, reached_goal)."""
    m = gmap
    d = np.maximum(m.dist, 0.5 * m.res)
    rep = np.where(d < d0, 0.5 * k_rep * (1 / d - 1 / d0) ** 2, 0.0)
    rep = np.minimum(rep, 1e3)
    gy, gx = np.gradient(rep, m.res)

    def grad_rep(z):
        q = (z - m.origin) / m.res - (0.5 + 0.5j)
        c = [[q.imag], [q.real]]
        return (ndimage.map_coordinates(gx, c, order=1, mode="nearest")[0]
                + 1j * ndimage.map_coordinates(gy, c, order=1, mode="nearest")[0])

    z = complex(A)
    path = [z]
    best, since = abs(z - B), 0
    for _ in range(max_steps):
        g = k_att * (z - B) / max(abs(z - B), 1e-9) + grad_rep(z)
        if abs(g) < 1e-9:
            break
        z = z - step * g / abs(g)
        path.append(z)
        dB = abs(z - B)
        if dB < tol:
            path.append(complex(B))
            return np.array(path), True
        if dB < best - 1e-3:
            best, since = dB, 0
        else:
            since += 1
            if since > 300:              # oscillating in a local minimum
                break
    return np.array(path), False
