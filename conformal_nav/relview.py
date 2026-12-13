"""Surroundings of a path, seen relative to the path.

A strip of half-width R around the planned path is unrolled: the path becomes a
horizontal line at its true arclength, and the walls and obstacles beside it are
carried along. Nothing outside the strip is drawn.

Point (s, n) of the strip is P(s) + n * N(s): P the path at arclength s, N the
left unit normal, smoothed along the path over R so that the strip bends gently
in tight turns. Where n * kappa >= 1 (beyond the radius of curvature of the
smoothed frame) the strip overlaps itself; those samples are flagged.
"""
import numpy as np


def resample(path, ds):
    path = np.asarray(path, complex)
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(path)))])
    t = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / ds)) + 1, 2))
    return np.interp(t, s, path.real) + 1j * np.interp(t, s, path.imag), t, s[-1]


def unroll(path, half_width, ds, smooth=None):
    """Strip coordinates along the path.

    Returns s (S,), n (M,), X (M, S) map positions of the strip samples and a
    bool mask (M, S) of samples where the strip overlaps itself.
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
    kappa = (np.gradient(t, s) / N).real              # signed curvature of the smoothed frame
    n = np.arange(-half_width, half_width + ds / 2, ds)
    X = p[None, :] + n[:, None] * N[None, :]
    overlap = n[:, None] * kappa[None, :] >= 1
    return s, n, X, overlap


def coverage(shape, res, origin, X):
    """Grid cells (H, W) touched by the strip samples X."""
    q = (np.ravel(X) - origin) / res
    i = np.floor(q.imag).astype(int)
    j = np.floor(q.real).astype(int)
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    m = np.zeros(shape, bool)
    m[i[ok], j[ok]] = True
    return m
