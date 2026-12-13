"""Complex-potential space-warping path planner (2D proof of concept).

Idea: in the w-plane (w = Phi + i*Psi) the path is a straight line Psi = const.
The physical path is its pre-image: the streamline of a harmonic flow that
leaves A (source), ends at B (sink) and bends around obstacles.

Warp controls (complex numbers):
  - Obstacle.gamma : circulation sign/strength -> which side to pass (homotopy class)
  - Warp.kappa     : user push at `point`: arg(kappa)=direction, |kappa|=strength
                     (realized as a virtual circular body placed on the opposite
                     side; every harmonic warp needs a singularity somewhere, so
                     it is kept off the path)
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

TWO_PI = 2.0 * np.pi


@dataclass
class Obstacle:
    center: complex
    radius: float           # already inflated by robot radius
    gamma: float = 0.0      # normalized circulation: +ccw (pass right side), -cw


@dataclass
class Warp:
    point: complex          # where to bend (on/near the A-B line)
    kappa: complex          # push: arg = direction, |kappa| ~ push distance

    def virtual_body(self) -> "Obstacle":
        r = abs(self.kappa)
        u = self.kappa / r if r > 0 else 1.0
        return Obstacle(self.point - 1.2 * r * u, r, 0.0)


@dataclass
class Field:
    A: complex
    B: complex
    obstacles: list[Obstacle]
    warps: list[Warp] = field(default_factory=list)
    m: float = 1.0          # source/sink strength
    image_iters: int = 3    # refinement of doublet strengths (multi-obstacle coupling)

    def __post_init__(self):
        # real obstacles + virtual bodies from warps (not collision-checked)
        self._bodies = list(self.obstacles) + [w.virtual_body() for w in self.warps
                                               if abs(w.kappa) > 0]
        self._solve()

    # --- potential construction -------------------------------------------
    def _base_dw(self, z, skip=None):
        """dw/dz of everything except obstacle `skip`'s own doublet/circulation."""
        dw = self.m / TWO_PI * (1.0 / (z - self.A) - 1.0 / (z - self.B))
        for j, o in enumerate(self._bodies):
            if j == skip:
                continue
            dw += -self._D[j] / (z - o.center) ** 2
            dw += -1j * self._G[j] / (TWO_PI * (z - o.center))
        return dw

    def _solve(self):
        n = len(self._bodies)
        self._D = np.zeros(n, complex)
        self._G = np.zeros(n)
        for _ in range(self.image_iters):
            for k, o in enumerate(self._bodies):
                Wb = self._base_dw(o.center, skip=k)          # local "uniform" flow
                # Milne-Thomson circle theorem: w = Wb z + conj(Wb) a^2/(z-c)
                self._D[k] = np.conj(Wb) * o.radius ** 2
                # gamma=1 -> stagnation points meet on the circle (Gamma = 4 pi a U)
                self._G[k] = o.gamma * 4.0 * np.pi * o.radius * abs(Wb)

    def dw(self, z):
        return self._base_dw(z)

    def velocity(self, z):
        return np.conj(self.dw(z))

    # --- streamline tracing -------------------------------------------------
    def trace(self, theta=None, h=0.02, max_len=200.0, goal_tol=0.05):
        """Trace streamline leaving A at angle theta (default: straight toward B).
        Returns (path ndarray[complex], reached_goal)."""
        if theta is None:
            theta = np.angle(self.B - self.A)
        z = self.A + 2 * h * np.exp(1j * theta)
        pts = [self.A, z]

        def f(p):
            v = self.velocity(p)
            return v / (abs(v) + 1e-12)

        for _ in range(int(max_len / h)):
            if abs(z - self.B) < goal_tol:
                pts.append(self.B)
                return np.array(pts), True
            k1 = f(z); k2 = f(z + h / 2 * k1); k3 = f(z + h / 2 * k2); k4 = f(z + h * k3)
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            pts.append(z)
        return np.array(pts), False

    def to_w_plane(self, path):
        """Map path to w-plane by integrating dw along it (avoids log branch cuts)."""
        mid = (path[1:] + path[:-1]) / 2
        dw = self.dw(mid) * np.diff(path)
        return np.concatenate([[0], np.cumsum(dw)])


# --- evaluation & homotopy search ---------------------------------------------
def path_length(p):
    return float(np.sum(np.abs(np.diff(p))))


def min_clearance(p, obstacles):
    if not obstacles:
        return np.inf
    return float(min(np.min(np.abs(p - o.center)) - o.radius for o in obstacles))


def curvature_cost(p):
    d = np.diff(p)
    ang = np.angle(d[1:] / (d[:-1] + 1e-12))
    return float(np.sum(ang ** 2))


def relevant(A, B, obstacles, corridor=1.0):
    """Obstacles whose inflated disk is within `corridor` of segment AB."""
    out = []
    ab = B - A
    for i, o in enumerate(obstacles):
        t = np.clip(((o.center - A) * np.conj(ab)).real / abs(ab) ** 2, 0, 1)
        if abs(o.center - (A + t * ab)) - o.radius < corridor:
            out.append(i)
    return out


@dataclass
class Candidate:
    signs: tuple
    gamma: float
    path: np.ndarray
    ok: bool
    length: float
    clearance: float
    cost: float
    field: Field


def plan(A, B, obstacles, warps=(), gammas=(0.6, 1.0, 1.5), corridor=1.0,
         w_curv=0.5, min_clear=0.0, h=0.02):
    """Enumerate circulation signs (homotopy classes) x magnitudes, return all
    candidates sorted best-first (feasible ones first)."""
    rel = relevant(A, B, obstacles, corridor)
    cands = []
    for signs in itertools.product((+1, -1), repeat=len(rel)):
        for g in gammas:
            obs = [Obstacle(o.center, o.radius, 0.0) for o in obstacles]
            for s, i in zip(signs, rel):
                obs[i].gamma = s * g
            fld = Field(A, B, obs, list(warps))
            p, reached = fld.trace(h=h)
            clr = min_clearance(p, obs)
            ok = reached and clr >= min_clear
            L = path_length(p)
            cost = L + w_curv * curvature_cost(p) if ok else np.inf
            cands.append(Candidate(signs, g, p, ok, L, clr, cost, fld))
    cands.sort(key=lambda c: c.cost)
    return cands, rel
