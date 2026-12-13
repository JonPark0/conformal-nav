"""Live replanning with moving obstacles.

Three things make a replan cheap:

1. The static boundary system is factorised once per map (PanelSystem, global
   frame, independent of A and B). Moving obstacles are added per update by
   block elimination (DynamicSystem): O(P_s^2 P_d) instead of O(P^3).
2. Warm start: the previous plan's circulations (one sign = one side per
   obstacle) and its exit angle are tried first; only obstacles that are new
   near the robot's corridor get both signs. The full homotopy search runs only
   if no warm candidate is valid.
3. Exit angle = current heading: the new path leaves the robot in the direction
   it is already moving (no jump in the commanded heading between replans).

Moving obstacles are given as circles with a velocity; each is replaced by the
region it sweeps over the next `horizon` seconds (a capsule), inflated by the
robot radius, so the plan keeps away from where the obstacle is going.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path

from .panel import Body, DynamicSystem, PanelPlanner, PanelSystem, simplify_loop
from .shorten import SDF, path_length, shorten


@dataclass
class Mover:
    """Moving circular obstacle (person, robot): position, velocity, radius."""
    id: int
    pos: complex
    vel: complex
    radius: float


def capsule(a, b, r, n=10):
    """Closed CCW loop around the segment a-b at distance r."""
    d = b - a
    u = d / abs(d) if abs(d) > 1e-9 else 1.0
    ang = np.linspace(-np.pi / 2, np.pi / 2, n)
    right = b + r * u * np.exp(1j * ang)                   # cap around b
    left = a + r * u * np.exp(1j * (ang + np.pi))          # cap around a
    return np.concatenate([right, left])


class LivePlanner(PanelPlanner):
    """PanelPlanner for repeated queries on one map with moving obstacles."""

    def __init__(self, gmap, robot_radius=0.15, horizon=1.0, warm=True, **kw):
        super().__init__(gmap=gmap, **kw)
        self.robot_radius = robot_radius
        self.horizon = horizon
        self.warm = warm
        self._systems = {}          # free-component label -> PanelSystem
        self.prev = None            # (static gammas, {mover id: gamma}, theta, path)
        self.stats = {}

    # -- obstacles
    def mover_bodies(self, movers, A, B):
        """Swept capsules of the movers (skipping any that cover A or B or that
        touch the static map: those are left to the next update)."""
        out, ids = [], []
        for m in movers:
            loop = capsule(m.pos, m.pos + m.vel * self.horizon, m.radius + self.robot_radius)
            loop = simplify_loop(loop, 1e-6, self.max_len)
            path = Path(np.c_[loop.real, loop.imag])
            if path.contains_points([[A.real, A.imag], [B.real, B.imag]]).any():
                continue
            q = (loop - self.gmap.origin) / self.gmap.res
            i = np.clip(np.floor(q.imag).astype(int), 0, self.gmap.H - 1)
            j = np.clip(np.floor(q.real).astype(int), 0, self.gmap.W - 1)
            if self.gmap.occ[i, j].any():
                continue
            out.append(Body(loop))
            ids.append(m.id)
        return out, ids

    def _static(self, A):
        bodies = self._bodies_for(A)
        key = self._seed_lab
        if key not in self._systems:
            self._systems[key] = PanelSystem(bodies)
        return bodies, self._systems[key]

    # -- planning
    def update(self, A, B, movers=(), heading=None):
        """Plan from the robot position A (heading: unit complex or None) to B."""
        A, B = complex(A), complex(B)
        static_bodies, sys_s = self._static(A)
        dyn, ids = self.mover_bodies(movers, A, B)
        bodies = static_bodies + dyn
        system = DynamicSystem(sys_s, dyn) if dyn else sys_s
        self._dyn = dyn
        nh_s = sum(not b.outer for b in static_bodies)
        nh = nh_s + len(dyn)
        theta0 = 0.0 if heading is None else float(np.angle(heading / (B - A)))
        theta0 = float(np.clip(theta0, -1.2, 1.2))

        init, rel = None, None
        if self.warm and self.prev is not None:
            g_s, g_d, th_prev, prev_path = self.prev
            base = np.zeros(nh)
            base[:nh_s] = g_s if len(g_s) == nh_s else 0.0
            new = []
            for n, mid in enumerate(ids):
                if mid in g_d:
                    base[nh_s + n] = g_d[mid]
                elif self._near(dyn[n], A, B, prev_path):
                    new.append(nh_s + n)
            init = []
            for signs in itertools.product((1.0, -1.0), repeat=len(new)):
                g = base.copy()
                g[new] = signs
                for th in (theta0, theta0 - 0.15, theta0 + 0.15):
                    init.append((g, th))
                for f in (0.7, 1.4):
                    init.append((g * f, theta0))
            rel = sorted(set(np.nonzero(base)[0]) | set(new))
        warm = init is not None
        cands, fld, rel = self.plan(A, B, bodies=bodies, system=system, init=init, rel=rel,
                                    refine=False)
        if not cands[0].ok and warm:                        # warm start failed: full search
            warm = False
            cands, fld, rel = self.plan(A, B, bodies=bodies, system=system, refine=True,
                                        refine_iters=1)
        best = cands[0]
        self.stats = dict(warm=warm, n_cand=len(cands), n_dyn=len(dyn))
        if best.ok:
            g = np.asarray(best.gammas)
            self.prev = (g[:nh_s].copy(), {mid: g[nh_s + n] for n, mid in enumerate(ids)},
                         best.theta, best.path)
        else:
            self.prev = None
        return best, fld

    def _near(self, body, A, B, path, margin=1.0):
        """Mover close to the previous path (or to the A-B segment)."""
        pts = path if path is not None else np.linspace(A, B, 50)
        return np.min(np.abs(pts[:, None] - body.vertices[None, :])) < margin

    def _tighten(self, c, bodies):
        """Tightening against the static map AND the movers' swept regions."""
        occ = self.gmap.occ.copy()
        if self._dyn:
            yy, xx = np.mgrid[0:self.gmap.H, 0:self.gmap.W]
            pts = np.c_[(xx.ravel() + 0.5) * self.gmap.res + self.gmap.origin.real,
                        (yy.ravel() + 0.5) * self.gmap.res + self.gmap.origin.imag]
            for b in self._dyn:
                occ |= Path(np.c_[b.vertices.real, b.vertices.imag]).contains_points(
                    pts).reshape(occ.shape)
        sdf = SDF(occ, self.gmap.res, self.gmap.origin)
        p = None
        prev = getattr(self, "_prev_short", None)
        if prev is not None and np.array_equal(np.sign(prev[0]), np.sign(c.gammas)):
            # warm string: the rest of the previous tightened path, from the
            # robot's position on; kept only if it is still clear of the movers
            g, q = prev
            k = int(np.argmin(np.abs(q - c.path[0])))
            q0 = np.concatenate([c.path[:1], q[k + 1:]]) if k + 1 < len(q) else None
            if q0 is not None and len(q0) > 2 and sdf(q0)[0].min() > 0:
                p = shorten(q0, sdf, self.shorten, levels=(0.0375,), iters=300)
                if p is q0:
                    p = None
        if p is None:
            p = shorten(c.path, sdf, self.shorten)
        if p is not c.path:
            c.stream, c.path = c.path, p
            c.length = path_length(p)
            self._prev_short = (np.array(c.gammas), p)
        else:
            self._prev_short = None
