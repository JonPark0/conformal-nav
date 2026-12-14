"""Speed profile along a path: where the straight line of the line frame is
stretched (slow) or compressed (fast) in time.

The path is a line in s (arc length). Re-parametrised by time t it is still a
line, but stretched where the robot must slow down:

    v(s) <= v_max
    v(s) <= sqrt(2 a_brake (d(s) - margin))     clearance d(s): able to stop
                                                 within the free space beside it
    v(s) <= sqrt(a_lat / kappa(s))              lateral acceleration in bends

then a forward pass (a_acc) and a backward pass (a_brake), with v = 0 at both
ends: the usual time-optimal parametrisation of a fixed path for a point mass
with these limits. t(s) = int ds / v.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class Limits:
    v_max: float = 1.0        # m/s
    a_acc: float = 0.5        # m/s^2
    a_brake: float = 0.8      # m/s^2
    a_lat: float = 0.6        # m/s^2 (lateral, in bends)
    margin: float = 0.05      # m: clearance at which the speed limit reaches v_min
    v_min: float = 0.05       # m/s: crawl speed (keeps t finite next to walls)


@dataclass
class Profile:
    s: np.ndarray             # arc length (m)
    v: np.ndarray             # speed (m/s)
    t: np.ndarray             # time (s)
    v_clear: np.ndarray       # clearance limit
    v_curv: np.ndarray        # bend limit
    d: np.ndarray             # clearance (m)
    kappa: np.ndarray         # curvature (1/m)
    points: np.ndarray = field(repr=False, default=None)   # resampled path

    @property
    def time(self):
        return float(self.t[-1])

    def binding(self, lim):
        """Per sample: 0 free (v_max / acceleration), 1 clearance, 2 bend."""
        b = np.zeros(len(self.v), int)
        tight = self.v >= 0.98 * np.minimum(self.v_clear, self.v_curv)
        b[tight & (self.v_clear <= self.v_curv) & (self.v_clear < lim.v_max)] = 1
        b[tight & (self.v_curv < self.v_clear) & (self.v_curv < lim.v_max)] = 2
        return b


def resample(path, ds):
    p = np.asarray(path, complex)
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(p)))])
    n = max(2, int(np.ceil(s[-1] / ds)) + 1)
    si = np.linspace(0, s[-1], n)
    return si, np.interp(si, s, p.real) + 1j * np.interp(si, s, p.imag)


def curvature(p, s, smooth=0.1):
    """|kappa| of a uniformly resampled path; the heading is smoothed over
    `smooth` metres (a grid path's corners are bends of that radius)."""
    if len(p) < 3:
        return np.zeros(len(p))
    ds = s[1] - s[0]
    th = np.unwrap(np.angle(np.gradient(p)))
    if smooth > 0:
        th = ndimage.gaussian_filter1d(th, max(smooth / ds, 0.5), mode="nearest")
    return np.abs(np.gradient(th, s))


def profile_from(s, d, kappa, lim: Limits, v0=0.0, v1=0.0):
    """Speed profile from clearance d(s) and curvature kappa(s) samples."""
    v_clear = np.sqrt(2 * lim.a_brake * np.maximum(d - lim.margin, 0.0))
    v_clear = np.clip(v_clear, lim.v_min, lim.v_max)
    with np.errstate(divide="ignore"):
        v_curv = np.where(kappa > 1e-9, np.sqrt(lim.a_lat / np.maximum(kappa, 1e-9)), np.inf)
    v_curv = np.clip(v_curv, lim.v_min, lim.v_max)
    v = np.minimum(v_clear, v_curv)
    v[0] = min(v[0], v0)
    v[-1] = min(v[-1], v1)
    ds = np.diff(s)
    for i in range(len(v) - 1):                       # accelerate
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2 * lim.a_acc * ds[i]))
    for i in range(len(v) - 2, -1, -1):               # brake
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * lim.a_brake * ds[i]))
    vm = np.maximum(0.5 * (v[1:] + v[:-1]), 1e-6)
    t = np.concatenate([[0], np.cumsum(ds / vm)])
    return v, t, v_clear, v_curv


def speed_profile(path, clearance, lim: Limits = None, ds=0.05, smooth=0.1):
    """clearance: callable (points -> metres) or an array matching `path`."""
    lim = lim or Limits()
    s, p = resample(path, ds)
    if callable(clearance):
        d = np.asarray(clearance(p), float)
    else:
        p0 = np.asarray(path, complex)
        s0 = np.concatenate([[0], np.cumsum(np.abs(np.diff(p0)))])
        d = np.interp(s, s0, np.asarray(clearance, float))
    k = curvature(p, s, smooth)
    v, t, vc, vk = profile_from(s, d, k, lim)
    return Profile(s, v, t, vc, vk, d, k, p)


def grid_clearance(gmap):
    """Clearance (m) from a GridMap's distance field (robot radius already in
    the map's inflation), bilinear."""
    dist = np.maximum(gmap.dist - 0.5 * gmap.res, 0.0)

    def f(z):
        q = (np.asarray(z) - gmap.origin) / gmap.res - (0.5 + 0.5j)
        return ndimage.map_coordinates(dist, [q.imag, q.real], order=1, mode="nearest")
    return f


def polygon_clearance(bodies):
    """Clearance (m) to the panels of a set of bodies."""
    a = np.concatenate([b.vertices for b in bodies])
    b = np.concatenate([np.roll(bd.vertices, -1) for bd in bodies])
    ab = b - a
    n2 = np.maximum(np.abs(ab) ** 2, 1e-18)

    def f(z):
        z = np.asarray(z, complex)
        out = np.empty(len(z))
        for i0 in range(0, len(z), 256):
            q = z[i0:i0 + 256, None]
            t = np.clip(((q - a) * np.conj(ab)).real / n2, 0, 1)
            out[i0:i0 + 256] = np.min(np.abs(q - (a + t * ab)), axis=1)
        return out
    return f
