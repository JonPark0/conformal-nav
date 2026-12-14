"""Where the map matters most for the planned path (focus for SLAM).

Two per-path quantities rank the obstacle surfaces near the path:

  proximity  how much the clearance limits the speed at s (speed profile):
             1 - (v_clear(s) - v_min) / (v_max - v_min). A map error there
             changes the speed (and the safety margin) directly.
  steering   for each hole, how far the streamline moves when its circulation
             changes a little (finite difference of two traces). The holes that
             shape the path; an error in their outline moves the path.

importance() turns them into a grid over the obstacle cells (0..1) that a SLAM
front end can use: more scans / keyframes, finer cells, sensors pointed there.
keyframe_spacing() turns it into a scan spacing along the path.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .speed import Limits, resample


def proximity(profile, lim: Limits):
    span = max(lim.v_max - lim.v_min, 1e-9)
    return np.clip(1 - (profile.v_clear - lim.v_min) / span, 0, 1)


def steering(fld, cand, holes=None, delta=0.15, n=200):
    """(n_holes,) max displacement (m) of the path per unit change of each
    hole's normalised circulation (0 for holes not evaluated / failed traces)."""
    holes = range(len(fld.hole_idx)) if holes is None else holes
    base = _arc(cand.raw if cand.raw is not None else cand.path, n)
    out = np.zeros(len(fld.hole_idx))
    G = []
    for k in holes:
        g = cand.gammas.copy()
        step = delta * max(abs(g[k]), 0.3)
        g[k] += step
        G.append((k, g, step))
    if not G:
        return out
    paths, done = fld.trace(np.array([g for _, g, _ in G]), [cand.theta] * len(G))
    for (k, _, step), p, ok in zip(G, paths, done):
        if ok:
            out[k] = np.max(np.abs(_arc(p, n) - base)) / step
    return out


def _arc(p, n):
    p = np.asarray(p, complex)
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(p)))])
    u = np.linspace(0, s[-1], n)
    return np.interp(u, s, p.real) + 1j * np.interp(u, s, p.imag)


def surface_cells(occ, width=1):
    """Occupied cells within `width` cells of free space (what a sensor sees)."""
    return occ & ndimage.binary_dilation(~occ, iterations=width)


def importance(occ, res, origin, profile, lim: Limits, sigma=0.3, radius=1.5,
               bodies=None, hole_idx=None, steer=None, w_steer=0.7):
    """Importance (0..1) of the obstacle surface cells of an occupancy grid.

    occ: the map as SLAM sees it (not inflated). profile: speed profile of the
    path (conformal_nav.speed). bodies / hole_idx / steer: the planner's bodies
    and steering() values (optional)."""
    occ = np.asarray(occ, bool)
    H, W = occ.shape
    surf = surface_cells(occ)
    ii, jj = np.nonzero(surf)
    xy = complex(origin) + res * ((jj + 0.5) + 1j * (ii + 0.5))
    imp = np.zeros(len(xy))
    pts, d = profile.points, profile.d
    pr = proximity(profile, lim)
    tree = cKDTree(np.c_[pts.real, pts.imag])
    # proximity: the surface next to slow samples (distance beyond d(s) decays)
    sel = pr > 0.02
    if sel.any():
        near = tree.query_ball_point(np.c_[xy.real, xy.imag], r=float(d.max() + 3 * sigma))
        for c, idx in enumerate(near):
            if not idx:
                continue
            idx = np.asarray(idx)
            idx = idx[sel[idx]]
            if len(idx) == 0:
                continue
            gap = np.maximum(np.abs(xy[c] - pts[idx]) - d[idx], 0)
            imp[c] = np.max(pr[idx] * np.exp(-0.5 * (gap / sigma) ** 2))
    # steering: surface of the holes that shape the path, near the path
    if steer is not None and bodies is not None and np.max(steer) > 0:
        sn = steer / np.max(steer)
        verts = np.concatenate([bodies[k].vertices for k in hole_idx])
        owner = np.concatenate([np.full(len(bodies[k].vertices), n) for n, k in enumerate(hole_idx)])
        vt = cKDTree(np.c_[verts.real, verts.imag])
        dv, iv = vt.query(np.c_[xy.real, xy.imag])
        dp, _ = tree.query(np.c_[xy.real, xy.imag])
        on_hole = dv < 3 * res + 0.3              # bodies come from an inflated map
        st = np.where(on_hole, sn[owner[iv]], 0.0) * np.exp(-0.5 * (dp / radius) ** 2)
        imp = np.maximum(imp, w_steer * st)
    out = np.zeros((H, W))
    out[ii, jj] = imp
    return out


def path_importance(imp, res, origin, points, view=1.5):
    """Max importance within `view` metres of each path point."""
    r = max(1, int(round(view / res)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    m = ndimage.maximum_filter(imp, footprint=xx ** 2 + yy ** 2 <= r * r, mode="constant")
    q = (np.asarray(points) - complex(origin)) / res - (0.5 + 0.5j)
    return ndimage.map_coordinates(m, [q.imag, q.real], order=1, mode="nearest")


def keyframe_spacing(w, ds_min=0.1, ds_max=0.5):
    """Scan / keyframe spacing (m) along the path from path importance w(s)."""
    return ds_max - (ds_max - ds_min) * np.clip(w, 0, 1)


def place_keyframes(s, spacing, count=None):
    """Arc-length positions of keyframes with local spacing `spacing(s)`;
    with `count`, the spacing is rescaled to give exactly that many."""
    density = 1 / np.asarray(spacing)
    cum = np.concatenate([[0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(s))])
    n = int(round(cum[-1])) + 1 if count is None else int(count)
    return np.interp(np.linspace(0, cum[-1], n), cum, s)
