"""Baseline planners for comparison: grid A* (NavFn-like) + simple smoother."""
from __future__ import annotations

import heapq

import numpy as np

from .grid import GridMap

_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def astar(gmap: GridMap, A, B, cost_weight=0.0, decay=3.0):
    """8-connected A* on the inflated grid.

    cost_weight > 0 adds a Nav2-inflation-like penalty
    cost(cell) = 1 + cost_weight * exp(-decay * dist_to_obstacle)
    (dist in metres), which pushes the path away from obstacles.
    Returns complex ndarray of world points (or None)."""
    m = gmap
    s, g = m.to_cell(A), m.to_cell(B)
    if m.occ[s] or m.occ[g]:
        return None
    pen = 1.0 + cost_weight * np.exp(-decay * m.dist) if cost_weight > 0 else None
    H, W = m.H, m.W
    gscore = np.full((H, W), np.inf)
    parent = -np.ones((H, W), int)
    closed = np.zeros((H, W), bool)
    gscore[s] = 0.0

    def hfun(i, j):
        di, dj = abs(i - g[0]), abs(j - g[1])
        return (max(di, dj) + (np.sqrt(2) - 1) * min(di, dj))

    openq = [(hfun(*s), 0.0, s)]
    occ = m.occ
    while openq:
        _, gc, (i, j) = heapq.heappop(openq)
        if closed[i, j]:
            continue
        closed[i, j] = True
        if (i, j) == g:
            break
        for di, dj in _NB:
            ni, nj = i + di, j + dj
            if not (0 <= ni < H and 0 <= nj < W) or occ[ni, nj] or closed[ni, nj]:
                continue
            if di and dj and (occ[i, nj] or occ[ni, j]):   # no corner cutting
                continue
            step = 1.4142135623730951 if di and dj else 1.0
            if pen is not None:
                step *= 0.5 * (pen[i, j] + pen[ni, nj])
            ng = gc + step
            if ng < gscore[ni, nj]:
                gscore[ni, nj] = ng
                parent[ni, nj] = i * W + j
                heapq.heappush(openq, (ng + hfun(ni, nj), ng, (ni, nj)))
    if not closed[g]:
        return None
    cells = [g]
    while cells[-1] != s:
        p = parent[cells[-1]]
        cells.append((p // W, p % W))
    cells = cells[::-1]
    pts = np.array([m.to_world(i, j) for i, j in cells])
    pts[0], pts[-1] = complex(A), complex(B)
    return pts


def smooth(path, gmap: GridMap, w_data=0.2, w_smooth=0.3, iters=500, tol=1e-6):
    """Nav2 'simple smoother'-style gradient smoothing; points that would
    enter an occupied cell are left where they were."""
    if path is None or len(path) < 3:
        return path
    p0 = np.asarray(path, complex)
    p = p0.copy()
    for _ in range(iters):
        upd = w_data * (p0[1:-1] - p[1:-1]) + w_smooth * (p[2:] + p[:-2] - 2 * p[1:-1])
        new = p[1:-1] + upd
        q = (new - gmap.origin) / gmap.res
        i = np.clip(np.floor(q.imag).astype(int), 0, gmap.H - 1)
        j = np.clip(np.floor(q.real).astype(int), 0, gmap.W - 1)
        free = ~gmap.occ[i, j]
        change = np.where(free, upd, 0)
        p[1:-1] += change
        if np.sum(np.abs(change)) < tol:
            break
    return p


# ------------------------------------------------------------------ metrics
def resample(path, ds):
    seg = np.abs(np.diff(path))
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(s[-1] / ds), 2)
    t = np.linspace(0, s[-1], n + 1)
    return np.interp(t, s, path.real) + 1j * np.interp(t, s, path.imag)


def metrics(path, raw_dist, gmap: GridMap, ds=0.05):
    """raw_dist: distance field of the *un-inflated* map (metres)."""
    L = float(np.sum(np.abs(np.diff(path))))
    r = resample(path, ds)
    q = (r - gmap.origin) / gmap.res
    i = np.clip(np.floor(q.imag).astype(int), 0, gmap.H - 1)
    j = np.clip(np.floor(q.real).astype(int), 0, gmap.W - 1)
    clr = raw_dist[i, j]
    d = np.diff(r)
    dth = np.angle(d[1:] / d[:-1])
    kappa = np.abs(dth) / ds
    return dict(length=L, min_clear=float(clr.min()), mean_clear=float(clr.mean()),
                max_kappa=float(kappa.max()) if len(kappa) else 0.0,
                rms_kappa=float(np.sqrt(np.mean(kappa ** 2))) if len(kappa) else 0.0,
                turning=float(np.sum(np.abs(dth))))


def _los(gmap: GridMap, a, b):
    """Line of sight between cells a, b (sampled at quarter-cell steps)."""
    (i0, j0), (i1, j1) = a, b
    n = int(4 * max(abs(i1 - i0), abs(j1 - j0))) + 1
    ii = np.rint(np.linspace(i0, i1, n + 1)).astype(int)
    jj = np.rint(np.linspace(j0, j1, n + 1)).astype(int)
    return not gmap.occ[ii, jj].any()


def theta_star(gmap: GridMap, A, B):
    """Theta* any-angle shortest path (near-Euclidean-optimal reference)."""
    m = gmap
    s, g = m.to_cell(A), m.to_cell(B)
    if m.occ[s] or m.occ[g]:
        return None
    H, W = m.H, m.W
    gs = np.full((H, W), np.inf)
    par = {s: s}
    closed = np.zeros((H, W), bool)
    gs[s] = 0.0

    def h(c):
        return np.hypot(c[0] - g[0], c[1] - g[1])

    openq = [(h(s), s)]
    while openq:
        _, c = heapq.heappop(openq)
        if closed[c]:
            continue
        closed[c] = True
        if c == g:
            break
        pc = par[c]
        for di, dj in _NB:
            n = (c[0] + di, c[1] + dj)
            if not (0 <= n[0] < H and 0 <= n[1] < W) or m.occ[n] or closed[n]:
                continue
            if di and dj and (m.occ[c[0], n[1]] or m.occ[n[0], c[1]]):
                continue
            if _los(m, pc, n):
                cand, p = gs[pc] + np.hypot(n[0] - pc[0], n[1] - pc[1]), pc
            else:
                cand, p = gs[c] + np.hypot(di, dj), c
            if cand < gs[n]:
                gs[n] = cand
                par[n] = p
                heapq.heappush(openq, (cand + h(n), n))
    if not closed[g]:
        return None
    cells = [g]
    while cells[-1] != s:
        cells.append(par[cells[-1]])
    pts = np.array([m.to_world(i, j) for i, j in cells[::-1]])
    pts[0], pts[-1] = complex(A), complex(B)
    return pts
