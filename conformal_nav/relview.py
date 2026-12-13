"""Path-relative view of a whole map.

The planner keeps A-B straight and bends space; this module draws the map the
other way round: the planned path is pulled straight onto the A-B segment and
everything else (walls, obstacles, free space) is carried along smoothly, so
the map is seen *relative to the path*.

The warp is a displacement field D on the grid nodes:
  - on the path:   D = (straight position) - (path position), the path point at
                   arclength s goes to A + s / len * (B - A)
  - on the border: D = 0 (optional: the map frame stays put)
  - elsewhere:     harmonic (Laplace), i.e. the smoothest field with those values
Drawing the occupancy cells on the displaced nodes (pcolormesh) shows the warped
map without any inverse mapping.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def resample(path, ds):
    path = np.asarray(path, complex)
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(path)))])
    t = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / ds)) + 1, 2))
    return np.interp(t, s, path.real) + 1j * np.interp(t, s, path.imag), t, s[-1]


def relative_warp(shape, res, origin, path, A, B, fix_border=True, src=None, dst=None):
    """Displacement field on the (H+1) x (W+1) cell-corner nodes.

    shape: (H, W) of the occupancy grid. path: complex polyline A..B.
    src / dst: optional extra constraint points (complex) and their targets.
    Returns nodes Z (complex, (H+1, W+1)) and warped nodes Z + D.
    """
    H, W = shape
    ny, nx = H + 1, W + 1
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    Z = origin + res * (jj + 1j * ii)

    p, s, L = resample(path, 0.5 * res)
    tgt = A + (B - A) * s / L
    if src is not None:
        p = np.concatenate([p, np.ravel(src)])
        tgt = np.concatenate([tgt, np.ravel(dst)])
    q = (p - origin) / res
    ci = np.clip(np.rint(q.imag).astype(int), 0, ny - 1)
    cj = np.clip(np.rint(q.real).astype(int), 0, nx - 1)
    k = ci * nx + cj
    n = ny * nx
    cnt = np.bincount(k, minlength=n)
    val = np.bincount(k, (tgt - p).real, n) + 1j * np.bincount(k, (tgt - p).imag, n)
    fixed = cnt > 0
    val[fixed] /= cnt[fixed]
    if fix_border:
        border = np.zeros((ny, nx), bool)
        border[[0, -1], :] = border[:, [0, -1]] = True
        border = border.ravel() & ~fixed
        fixed |= border
        val[border] = 0

    # 5-point Laplacian with Neumann (mirror) edges where the border is free
    idx = np.arange(n).reshape(ny, nx)
    rows, cols = [], []
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a = idx[max(0, -di):ny - max(0, di), max(0, -dj):nx - max(0, dj)]
        b = idx[max(0, di):ny - max(0, -di) or None, max(0, dj):nx - max(0, -dj) or None]
        rows.append(a.ravel()); cols.append(b.ravel())
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    Lap = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    Lap = Lap - sp.diags(np.asarray(Lap.sum(1)).ravel())
    free = ~fixed
    D = val.copy()
    rhs = -(Lap[free][:, fixed] @ val[fixed])
    Af = Lap[free][:, free].tocsc()
    D[free] = spsolve(Af, rhs.real) + 1j * spsolve(Af, rhs.imag)
    return Z, Z + D.reshape(ny, nx)


def folded_fraction(Zw):
    """Share of warped cells whose orientation flipped (the map folds over)."""
    a, b, c = Zw[:-1, :-1], Zw[:-1, 1:], Zw[1:, :-1]
    area = ((b - a).conjugate() * (c - a)).imag
    return float(np.mean(area <= 0))


def unroll(path, half_width, ds, smooth=None):
    """Strip coordinates (s, n) along the path at its true arclength.

    Point (s, n) is at P(s) + n * N(s), N = left unit normal, smoothed over
    `smooth` metres (default: half_width) so that the strip folds less in tight
    turns. Returns s (S,), n (M,), X (M, S) physical positions and a mask of
    samples beyond the local radius of curvature (1 - n * kappa <= 0), where the
    strip overlaps itself.
    """
    p, s, L = resample(path, ds)
    t = np.gradient(p, s)
    t /= np.abs(t)
    w = max(int(round((half_width if smooth is None else smooth) / ds)), 1)
    k = np.exp(-0.5 * (np.arange(-3 * w, 3 * w + 1) / w) ** 2)
    tp = np.concatenate([np.full(3 * w, t[0]), t, np.full(3 * w, t[-1])])
    t = np.convolve(tp, k / k.sum(), mode="valid")
    t /= np.abs(t)
    N = 1j * t
    kappa = (np.gradient(t, s) / N).real                   # signed curvature of the smoothed frame
    n = np.arange(-half_width, half_width + ds / 2, ds)
    X = p[None, :] + n[:, None] * N[None, :]
    fold = 1 - n[:, None] * kappa[None, :] <= 0
    return s, n, X, fold
