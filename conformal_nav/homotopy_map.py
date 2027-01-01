"""Loop-homotopy map of a closed occupancy grid.

A closed map (walls all around) with n obstacle islands ("holes") has a free
space that is topologically the plane with n points removed: every hole can be
shrunk to a representative point c_k without changing which paths can be
deformed into each other. This module builds that picture once per map:

  holes   - obstacle components enclosed by the free component of a seed point
            (components touching the room wall merge with it and add no loop)
  c_k     - a point deep inside each hole (maximum of its distance transform)
  cuts    - a ray from every c_k in one common direction d. The rays never meet,
            so cutting along them leaves a simply connected region.

Homotopy class of a path (start and end fixed): the reduced word of signed ray
crossings, +k for crossing ray k counter-clockwise about c_k, -k for clockwise
(Bhattacharya et al., "Topological constraints in search-based robot path
planning", 2012). Two paths with the same ends are homotopic iff their reduced
words are equal; a closed loop is contractible iff its word is empty. The
per-hole crossing counts are the abelian part (homology, the H-signature).

Complex field: on the cut region the branch
    F_k(z) = log(z - c_k),  arg measured from d in [0, 2 pi)
is single valued and jumps by 2 pi i across ray k. `field` evaluates it,
`winding` integrates dF_k = dz / (z - c_k) along a path (Im / 2 pi = turns about
c_k; an integer for closed loops).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

TWO_PI = 2.0 * np.pi


@dataclass
class Hole:
    label: int              # 1-based index used in words
    cells: np.ndarray       # bool mask (filled) on the grid
    center: complex         # representative point c_k (inside the hole)
    area: float             # m^2


def reduce_word(word):
    """Free reduction: cancel adjacent k, -k."""
    out = []
    for w in word:
        if out and out[-1] == -w:
            out.pop()
        else:
            out.append(w)
    return tuple(out)


def invert(word):
    return tuple(-w for w in reversed(word))


class HomotopyMap:
    """Holes, representative points and cuts of the free component of `seed`.

    min_area (m^2): smaller islands (sensor noise, table legs you do not want to
    distinguish sides of) are not tracked; paths around them count as one class.
    direction: angle of the common cut direction; the default is slightly off
    the grid axes so that cuts do not run along walls."""

    def __init__(self, gmap, seed, min_area=0.0, direction=0.1234):
        self.gmap = gmap
        free = ~gmap.occ
        lab, _ = ndimage.label(free)
        i, j = gmap.to_cell(seed)
        if not free[i, j]:
            raise ValueError("seed is not in free space")
        self.free = lab == lab[i, j]
        # obstacles + other free pockets, padded so the room exterior is one component
        rest = np.pad(~self.free, 1, constant_values=True)
        rl, n = ndimage.label(rest)
        outside = rl[0, 0]
        res2 = gmap.res ** 2
        self.d = np.exp(1j * direction)
        holes, small = [], []
        for k in range(1, n + 1):
            if k == outside:
                continue
            m = ndimage.binary_fill_holes(rl == k)[1:-1, 1:-1]
            area = float(m.sum()) * res2
            if area < min_area:
                small.append(m)
                continue
            dt = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
            ci, cj = np.unravel_index(np.argmax(dt), dt.shape)
            holes.append(Hole(0, m, gmap.to_world(ci, cj), area))
        self.ignored = small
        self._separate(holes)
        for k, h in enumerate(holes):
            h.label = k + 1
        self.holes = holes
        self.c = np.array([h.center for h in holes], complex)

    def _separate(self, holes):
        """Two centers on one line along d would give overlapping cuts: nudge
        a center inside its hole until all perpendicular offsets differ."""
        gm = self.gmap
        for n, h in enumerate(holes):
            for _ in range(50):
                off = [((o.center - h.center) * np.conj(self.d)).imag
                       for o in holes[:n]]
                if all(abs(x) > 1e-6 for x in off):
                    break
                ii, jj = np.nonzero(h.cells)
                k = np.random.default_rng(n).integers(len(ii))
                h.center = gm.to_world(ii[k], jj[k]) + 1e-4 * self.d * 1j

    # ------------------------------------------------------------- invariants
    def word(self, path):
        """Reduced word of signed cut crossings along a polyline (complex array)."""
        p = np.asarray(path, complex)
        if len(p) < 2 or len(self.c) == 0:
            return ()
        a, b = p[:-1], p[1:]
        # coordinates with c_k at 0 and the cut along +x: (n_seg, n_holes)
        ua = (a[:, None] - self.c[None, :]) * np.conj(self.d)
        ub = (b[:, None] - self.c[None, :]) * np.conj(self.d)
        ya, yb = ua.imag, ub.imag
        up = (ya < 0) & (yb >= 0)
        dn = (ya >= 0) & (yb < 0)
        cross = up | dn
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ya / (ya - yb)
            x = ua.real + t * (ub.real - ua.real)
        hit = cross & (x > 0)
        si, kk = np.nonzero(hit)
        if len(si) == 0:
            return ()
        order = np.lexsort((t[si, kk], si))
        sign = np.where(up[si, kk], 1, -1)
        return reduce_word([int(sign[o] * (kk[o] + 1)) for o in order])

    def homology(self, path):
        """Net crossing count per hole (integer vector, the H-signature)."""
        h = np.zeros(len(self.holes), int)
        for w in self.word(path):
            h[abs(w) - 1] += np.sign(w)
        return h

    def homotopic(self, p, q):
        """Same ends assumed: True iff p can be deformed into q in free space."""
        return self.word(p) == self.word(q)

    def contractible(self, loop):
        loop = np.asarray(loop, complex)
        if abs(loop[0] - loop[-1]) > 1e-9:
            loop = np.concatenate([loop, loop[:1]])
        return self.word(loop) == ()

    def classes(self, paths):
        """Group paths (same ends) by homotopy class -> {word: [indices]}."""
        out = {}
        for n, p in enumerate(paths):
            out.setdefault(self.word(p), []).append(n)
        return out

    def representatives(self, A, B, k=6, res=0.2, max_turns=1, max_nodes=2_000_000):
        """Shortest path of each of the k shortest homology classes A -> B.

        Exact search on a coarse grid (cell `res` m) lifted to the covering graph:
        a node is (cell, net crossings per hole), each component limited to
        [-max_turns, max_turns]; an edge that crosses cut k changes component k.
        One Dijkstra from (A, 0) gives the shortest path to (B, h) for every
        reachable h. Holes are taken nearest the A-B segment first until the graph
        has max_nodes nodes; the others are not distinguished.
        Returns [(word, path, length)] sorted by length."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        gm = self.gmap
        A, B = complex(A), complex(B)
        st = max(1, int(round(res / gm.res)))
        ci = np.arange(st // 2, gm.H, st)
        cj = np.arange(st // 2, gm.W, st)
        II, JJ = np.meshgrid(ci, cj, indexing="ij")
        free = self.free[II, JJ]
        h, w = free.shape
        Z = gm.origin + gm.res * ((JJ + 0.5) + 1j * (II + 0.5))

        def node(z):
            d = np.where(free, np.abs(Z - z), np.inf)
            return np.unravel_index(np.argmin(d), d.shape)

        a, b = node(A), node(B)
        # holes nearest the A-B segment first, as many as the node budget allows
        t = np.clip(((self.c - A) * np.conj(B - A)).real / max(abs(B - A) ** 2, 1e-12), 0, 1)
        order = np.argsort(np.abs(self.c - (A + t * (B - A))))
        L = 2 * max_turns + 1
        nf = int(free.sum())
        n = 0
        while n < len(order) and nf * L ** (n + 1) <= max_nodes:
            n += 1
        hs = order[:n]
        # base edges (8-neighbourhood), midpoint checked on the fine grid
        nb = h * w
        idx = np.arange(nb).reshape(h, w)
        U, V = [], []
        for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
            r, c = np.nonzero(free)
            r2, c2 = r + di, c + dj
            m = (r2 < h) & (c2 >= 0) & (c2 < w)
            r, c, r2, c2 = r[m], c[m], r2[m], c2[m]
            m = free[r2, c2] & self.free[(II[r, c] + II[r2, c2]) // 2,
                                         (JJ[r, c] + JJ[r2, c2]) // 2]
            U.append(idx[r[m], c[m]]); V.append(idx[r2[m], c2[m]])
        U, V = np.concatenate(U), np.concatenate(V)
        zf = Z.ravel()
        za, zb = zf[U], zf[V]
        wt = np.abs(zb - za)
        # signed crossing of each tracked cut by each edge, (E, n)
        ua = (za[:, None] - self.c[hs][None, :]) * np.conj(self.d)
        ub = (zb[:, None] - self.c[hs][None, :]) * np.conj(self.d)
        up = (ua.imag < 0) & (ub.imag >= 0)
        dn = (ua.imag >= 0) & (ub.imag < 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = ua.imag / (ua.imag - ub.imag)
        x = ua.real + tt * (ub.real - ua.real)
        delta = np.where(up & (x > 0), 1, 0) - np.where(dn & (x > 0), 1, 0)
        # lift to layers: layer code <-> vector in [-max_turns, max_turns]^n
        nl = L ** n
        vec = np.array(np.unravel_index(np.arange(nl), (L,) * n)).T.reshape(nl, n) - max_turns \
            if n else np.zeros((1, 0), int)
        rows, cols, data = [], [], []
        for s_, t_, dl in ((U, V, delta), (V, U, -delta)):
            for li in range(nl):
                nv = vec[li] + dl
                ok = np.all(np.abs(nv) <= max_turns, axis=1)
                lj = np.ravel_multi_index((nv[ok] + max_turns).T, (L,) * n) if n else \
                    np.zeros(int(ok.sum()), int)
                rows.append(li * nb + s_[ok]); cols.append(lj * nb + t_[ok])
                data.append(wt[ok])
        G = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(nl * nb, nl * nb)).tocsr()
        start = (nl // 2) * nb + idx[a]          # zero vector is the middle code
        dist, pred = dijkstra(G, indices=start, return_predecessors=True)
        goal = np.arange(nl) * nb + idx[b]
        reach = [g for g in goal if np.isfinite(dist[g])]
        out = []
        for g in sorted(reach, key=lambda g: dist[g]):
            chain = [g]
            while chain[-1] != start:
                chain.append(pred[chain[-1]])
            p = np.concatenate([[A], zf[np.array(chain[::-1]) % nb], [B]])
            out.append((self.word(p), p, float(np.sum(np.abs(np.diff(p))))))
        seen, res_ = set(), []
        for o in out:
            if o[0] not in seen:
                seen.add(o[0]); res_.append(o)
        self.tracked = [int(i) + 1 for i in hs]
        return res_[:k]
    # ---------------------------------------------------------- complex field
    def field(self, z):
        """F_k(z) = log|z - c_k| + i arg_d(z - c_k), arg in [0, 2 pi) from the cut.
        Shape z.shape + (n_holes,). Single valued on the cut region."""
        z = np.asarray(z, complex)[..., None]
        u = (z - self.c) * np.conj(self.d)
        return np.log(np.abs(u) + 1e-300) + 1j * np.mod(np.angle(u), TWO_PI)

    def winding(self, path):
        """Integral of dz / (z - c_k) along the path: real part = log radius ratio,
        imaginary part / 2 pi = turns about c_k (integer for closed loops)."""
        p = np.asarray(path, complex)
        u = p[:, None] - self.c[None, :]
        dth = np.angle(u[1:] / u[:-1])
        return np.log(np.abs(u[-1] / u[0])) + 1j * dth.sum(axis=0)

    def cut_segments(self):
        """Visible part of every cut: from c_k to where the ray leaves the map
        rectangle. Returns list of (start, end) complex pairs."""
        gm = self.gmap
        x0, y0 = gm.origin.real, gm.origin.imag
        x1, y1 = x0 + gm.W * gm.res, y0 + gm.H * gm.res
        dx, dy = self.d.real, self.d.imag
        segs = []
        for c in self.c:
            ts = []
            if dx > 0: ts.append((x1 - c.real) / dx)
            if dx < 0: ts.append((x0 - c.real) / dx)
            if dy > 0: ts.append((y1 - c.imag) / dy)
            if dy < 0: ts.append((y0 - c.imag) / dy)
            segs.append((c, c + min(ts) * self.d))
        return segs

    def field_grid(self):
        """The map itself: F_k at every cell center, NaN on cells outside the
        free component. Shape (H, W, n_holes), complex."""
        gm = self.gmap
        jj, ii = np.meshgrid(np.arange(gm.W), np.arange(gm.H))
        z = gm.origin + gm.res * ((jj + 0.5) + 1j * (ii + 0.5))
        F = self.field(z)
        F[~self.free] = np.nan
        return F
