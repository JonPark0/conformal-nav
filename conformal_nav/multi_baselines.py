"""Reference methods for several robots, all returning a FleetPlan.

independent : every robot takes its fastest path and starts at once.
prioritized : robots plan in input order on the same candidate paths as
              MultiRobotPlanner; earlier robots are fixed, later ones wait.
cbs         : conflict-based search (Sharon et al. 2015) on a 4-connected grid,
              optimal for that grid. Instant starts, stops and turns.
orca        : optimal reciprocal collision avoidance (van den Berg et al. 2011),
              local velocities along the shortest path. No acceleration limits.
"""
from __future__ import annotations

import heapq
import itertools
import time
from collections import deque

import numpy as np

from .coordination import Trajectory, find_conflicts, verify
from .multi import FleetPlan
from .reference import VisibilityGraph
from .speed import Limits


def _candidates(planner, tasks):
    bad = planner._check_input(tasks)
    if bad:
        return None, FleetPlan(False, [], "invalid_input", bad)
    options = [planner.options(a, b) for a, b in tasks]
    none = tuple(i for i, o in enumerate(options) if not o)
    return options, FleetPlan(False, [], "no_path", none) if none else None


def independent(planner, tasks):
    """Fastest path of every robot, no coordination. Colliding plans come back
    with ok = False and their trajectories."""
    options, failed = _candidates(planner, tasks)
    if failed:
        return failed
    chosen = [o[0] for o in options]
    robots = [o.track.trajectory() for o in chosen]
    bad = [v for v in verify(robots, planner.D, planner.limits, planner.gmap) if v.kind == "distance"]
    return FleetPlan(not bad, robots, "no_schedule" if bad else None,
                     bad[0].robots if bad else (), chosen)


def prioritized(planner, tasks):
    options, failed = _candidates(planner, tasks)
    if failed:
        return failed
    done = []                                           # (option, node times)
    for r, opts in enumerate(options):
        best = None
        for o in opts:
            t, forbidden = o.track.times, []
            for p, T in done:
                for c in find_conflicts(p.track, o.track, planner.D_check):
                    # this robot second: delay >= hi; first: delay <= lo
                    hi = np.inf if c.i_first is None else max(
                        T[q.cell_first + 1] - t[q.cell_second] for q in c.i_first)
                    lo = -np.inf if c.j_first is None else min(
                        T[q.cell_second] - t[q.cell_first + 1] for q in c.j_first)
                    forbidden.append((lo, hi))
            d = 0.0
            moved = True
            while moved and np.isfinite(d):
                moved = False
                for lo, hi in forbidden:
                    if lo < d < hi:
                        d, moved = hi, True
            if np.isfinite(d) and (best is None or d + t[-1] < best[1][-1]):
                best = o, d + t
        if best is None:
            return FleetPlan(False, [], "no_schedule", (r,))
        done.append(best)
    return FleetPlan(True, [o.track.trajectory(T) for o, T in done], options=[o for o, _ in done])


# ------------------------------------------------------------------------- CBS
class _Lattice:
    """4-connected grid of pitch g over the free space."""

    def __init__(self, gmap, g, offset):
        self.gmap, self.g = gmap, g
        nx, ny = int(gmap.W * gmap.res / g) + 1, int(gmap.H * gmap.res / g) + 1
        free = {}
        for a, b in itertools.product(range(nx), range(ny)):
            z = gmap.origin + g * (a + 1j * b) + offset
            c = gmap.to_cell(z)
            if gmap.inside(*c) and not gmap.occ[c]:
                free[a, b] = z
        self.pos = free
        self.nb = {n: [m for m in ((n[0] + 1, n[1]), (n[0] - 1, n[1]), (n[0], n[1] + 1), (n[0], n[1] - 1))
                       if m in free and _clear(gmap, free[n], free[m])] for n in free}

    def nearest(self, z):
        """Closest node in reach of a straight line, or None."""
        for n in sorted(self.pos, key=lambda n: (abs(self.pos[n] - z), n))[:4]:
            if abs(self.pos[n] - z) <= self.g and _clear(self.gmap, self.pos[n], z):
                return n
        return None

    def distances(self, goal):
        d, q = {goal: 0}, deque([goal])
        while q:
            n = q.popleft()
            for m in self.nb[n]:
                if m not in d:
                    d[m] = d[n] + 1
                    q.append(m)
        return d


def _clear(gmap, a, b):
    z = np.linspace(a, b, max(2, int(abs(b - a) / (0.25 * gmap.res)) + 1))
    q = (z - gmap.origin) / gmap.res
    return not gmap.occ[np.floor(q.imag).astype(int), np.floor(q.real).astype(int)].any()


def _low_level(lat, start, goal, h, banned, t_goal):
    """Shortest time-expanded path avoiding `banned` vertices (n, t) and moves
    (a, b, t); the goal counts only from t_goal on."""
    limit = len(lat.pos) + max([b[-1] for b in banned], default=0) + 1
    heap, parent = [(h[start], 0, start)], {(start, 0): None}
    while heap:
        _, mt, n = heapq.heappop(heap)
        t = -mt
        if n == goal and t >= t_goal:
            out, s = [], (n, t)
            while s is not None:
                out.append(s[0])
                s = parent[s]
            return out[::-1]
        if t >= limit:
            continue
        for m in lat.nb[n] + [n]:
            s = (m, t + 1)
            if s in parent or m not in h or s in banned or (n, m, t) in banned:
                continue
            parent[s] = (n, t)
            heapq.heappush(heap, (t + 1 + h[m], -(t + 1), m))
    return None


def _first_conflict(paths):
    at = lambda p, t: p[min(t, len(p) - 1)]
    for t in range(max(map(len, paths))):
        seen = {}
        for r, p in enumerate(paths):
            if at(p, t) in seen:
                return seen[at(p, t)], r, (at(p, t), t), (at(p, t), t)
            seen[at(p, t)] = r
        for r, p in enumerate(paths):
            a, b = at(p, t), at(p, t + 1)
            s = seen.get(b)
            if a != b and s is not None and s != r and at(paths[s], t + 1) == a:
                return r, s, (a, b, t), (b, a, t)
    return None


def cbs(gmap, tasks, D, v_max=1.0, max_nodes=5000, time_limit=60.0):
    """Grid pitch sqrt(2) D: a robot that enters a node while another leaves it
    at a right angle stays D away. Cost: sum of arrival times. Starts and goals
    are moved to lattice nodes (stats["snap"]: largest shift in m), since a
    robot parked between nodes would block neighbours the search cannot see."""
    deadline = time.monotonic() + time_limit
    tasks = [(complex(a), complex(b)) for a, b in tasks]
    if not tasks:
        return FleetPlan(True, [])
    g = np.sqrt(2) * D * (1 + 1e-9)
    dt, lim = g / v_max, Limits(v_max=v_max)
    setup = None
    for a, b in itertools.product(range(4), repeat=2):      # best of 16 lattice offsets
        lat = _Lattice(gmap, g, 0.25 * g * (a + 1j * b))
        S, G = [lat.nearest(t[0]) for t in tasks], [lat.nearest(t[1]) for t in tasks]
        if None in S or None in G or len(set(S)) < len(S) or len(set(G)) < len(G):
            continue
        snap = max(abs(lat.pos[n] - z) for t, s, e in zip(tasks, S, G) for n, z in zip((s, e), t))
        if setup is None or snap < setup[0]:
            setup = snap, lat, S, G
    if setup is None:
        return FleetPlan(False, [], "invalid_input")
    snap, lat, S, G = setup
    H = [lat.distances(n) for n in G]
    none = tuple(i for i in range(len(tasks)) if S[i] not in H[i])
    if none:
        return FleetPlan(False, [], "no_path", none)

    def solve(r, banned):
        t_goal = max([b[-1] + 1 for b in banned if len(b) == 2 and b[0] == G[r]], default=0)
        return _low_level(lat, S[r], G[r], H[r], banned, t_goal)

    paths = [solve(r, frozenset()) for r in range(len(tasks))]
    count, nodes, pair = itertools.count(), 0, ()
    heap = [(sum(map(len, paths)), next(count), paths, [frozenset()] * len(tasks))]
    while heap:
        if nodes >= max_nodes or time.monotonic() > deadline:
            return FleetPlan(False, [], "budget", pair, stats=dict(nodes=nodes))
        nodes += 1
        _, _, paths, banned = heapq.heappop(heap)
        c = _first_conflict(paths)
        if c is None:
            robots = []
            for p in paths:
                z = np.array([lat.pos[n] for n in (p if len(p) > 1 else p * 2)])
                robots.append(Trajectory(z, dt * np.arange(len(z)) * (len(p) > 1),
                                         np.full(len(z) - 1, v_max)))
            bad = [v for v in verify(robots, D, lim, gmap) if v.kind != "acceleration"]
            assert not bad, bad
            return FleetPlan(True, robots, stats=dict(nodes=nodes, snap=snap))
        pair = c[:2]
        for r, ban in ((c[0], c[2]), (c[1], c[3])):
            b = list(banned)
            b[r] = b[r] | {ban}
            p = solve(r, b[r])
            if p is not None:
                new = list(paths)
                new[r] = p
                heapq.heappush(heap, (sum(map(len, new)), next(count), new, b))
    return FleetPlan(False, [], "no_schedule", pair, stats=dict(nodes=nodes))


# ------------------------------------------------------------------------ ORCA
def _det(a, b):
    return (np.conj(a) * b).imag


def _dot(a, b):
    return (np.conj(a) * b).real


def _on_line(lines, k, radius, want, direction):
    """Best velocity on the boundary of half plane k inside the disk and the
    half planes before it; None if there is none."""
    p, d = lines[k]
    b = _dot(p, d)
    disc = b * b + radius * radius - abs(p) ** 2
    if disc < 0:
        return None
    lo, hi = -b - np.sqrt(disc), -b + np.sqrt(disc)
    for q, e in lines[:k]:
        den, num = _det(d, e), _det(e, p - q)
        if abs(den) < 1e-9:
            if num < 0:
                return None
            continue
        t = num / den
        if den >= 0:
            hi = min(hi, t)
        else:
            lo = max(lo, t)
        if lo > hi:
            return None
    if direction:
        t = hi if _dot(want, d) > 0 else lo
    else:
        t = min(max(_dot(d, want - p), lo), hi)
    return p + t * d


def _velocity(lines, radius, want, direction=False):
    """Velocity closest to `want` (or furthest along it) in the disk and left of
    all lines (point, direction). Returns (velocity, index of the failed line)."""
    if direction:
        v = want * radius
    else:
        v = want if abs(want) <= radius else want / abs(want) * radius
    for k, (p, d) in enumerate(lines):
        if _det(d, p - v) > 0:
            new = _on_line(lines, k, radius, want, direction)
            if new is None:
                return v, k
            v = new
    return v, len(lines)


def _least_violation(lines, start, radius, v):
    """Velocity that minimises the largest violation of the lines from `start`."""
    dist = 0.0
    for k in range(start, len(lines)):
        p, d = lines[k]
        if _det(d, p - v) <= dist:
            continue
        proj = []
        for q, e in lines[:k]:
            den = _det(d, e)
            if abs(den) < 1e-9:
                if _dot(d, e) > 0:
                    continue
                point = 0.5 * (p + q)
            else:
                point = p + _det(e, p - q) / den * d
            proj.append((point, (e - d) / abs(e - d)))
        new, fail = _velocity(proj, radius, 1j * d, direction=True)
        if fail == len(proj):
            v = new
        dist = _det(d, p - v)
    return v


def _orca_line(rel_p, rel_v, v, R, horizon, dt):
    """Half plane of allowed velocities against one robot, half the effort each."""
    if abs(rel_p) > R:
        w = rel_v - rel_p / horizon
        b = _dot(w, rel_p)
        if b < 0 and b * b > R * R * abs(w) ** 2:       # closest to the cap of the cone
            n = w / abs(w)
            d, u = -1j * n, (R / horizon - abs(w)) * n
        else:                                           # closest to a leg
            leg = np.sqrt(abs(rel_p) ** 2 - R * R)
            if _det(rel_p, w) > 0:
                d = rel_p * (leg + 1j * R) / abs(rel_p) ** 2
            else:
                d = -rel_p * (leg - 1j * R) / abs(rel_p) ** 2
            u = _dot(rel_v, d) * d - rel_v
    else:                                               # too close: separate within dt
        w = rel_v - rel_p / dt
        n = w / max(abs(w), 1e-12)
        d, u = -1j * n, (R / dt - abs(w)) * n
    return v + 0.5 * u, d


def orca(gmap, tasks, D, v_max=1.0, dt=0.1, horizon=3.0, t_max=120.0):
    """Every robot heads for the furthest visible point of its shortest path and
    takes the closest velocity that ORCA and the walls allow."""
    from scipy import ndimage
    tasks = [(complex(a), complex(b)) for a, b in tasks]
    if not tasks:
        return FleetPlan(True, [])
    routes = [np.array([a, b]) if a == b else VisibilityGraph(gmap, a).query(a, b) for a, b in tasks]
    none = tuple(i for i, r in enumerate(routes) if r is None)
    if none:
        return FleetPlan(False, [], "no_path", none)
    goal = np.array([b for _, b in tasks])
    pos = np.array([a for a, _ in tasks])
    vel, n = np.zeros(len(tasks), complex), len(tasks)
    R = D + 0.02                                        # discretisation margin
    gy, gx = np.gradient(gmap.dist, gmap.res)
    log, at = [pos.copy()], [1] * n

    def sample(f, z):
        q = (z - gmap.origin) / gmap.res - (0.5 + 0.5j)
        return float(ndimage.map_coordinates(f, [[q.imag], [q.real]], order=1, mode="nearest")[0])

    for step in range(int(t_max / dt)):
        if np.all(np.abs(pos - goal) < 0.02):
            break
        new = vel.copy()
        for i in range(n):
            p = pos[i]
            route = routes[i]
            for k in range(len(route) - 1, at[i], -1):
                if _clear(gmap, p, route[k]):
                    at[i] = k
                    break
            if abs(route[at[i]] - p) < 0.05 and at[i] < len(route) - 1:
                at[i] += 1
            to = route[at[i]] - p
            last = at[i] == len(route) - 1
            want = to / max(abs(to), 1e-12) * (min(v_max, abs(to) / dt) if last else v_max)
            want *= np.exp(0.02j * (1 + i % 3))         # breaks exact symmetry
            lines = []
            d = sample(gmap.dist, p) - gmap.res         # walls: v . g >= -d / dt
            g = complex(sample(gx, p), sample(gy, p))
            if abs(g) > 1e-6 and d < 2 * v_max * dt:
                g /= abs(g)
                lines.append((-d / dt * g * 0.5, -1j * g))
            walls = len(lines)
            near = [j for j in range(n) if j != i and abs(pos[j] - p) < R + 2 * v_max * horizon]
            for j in sorted(near, key=lambda j: abs(pos[j] - p)):
                lines.append(_orca_line(pos[j] - p, vel[i] - vel[j], vel[i], R, horizon, dt))
            v, fail = _velocity(lines, v_max, want)
            if fail < len(lines):
                v = _least_violation(lines, max(fail, walls), v_max, v)
            new[i] = v
        vel = new
        pos = pos + dt * vel
        log.append(pos.copy())
    else:
        late = tuple(int(i) for i in np.nonzero(np.abs(pos - goal) >= 0.02)[0])
        return FleetPlan(False, [], "no_schedule", late)
    log = np.array(log + [goal])
    t = dt * np.arange(len(log))
    robots = []
    for i in range(n):                                  # arrival: last time it was away from B
        away = np.nonzero(np.abs(log[:, i] - goal[i]) >= 0.02)[0]
        e = min(int(away[-1]) + 2, len(log) - 1) if len(away) else 1
        z = np.append(log[:e, i], goal[i])
        robots.append(Trajectory(z, t[:e + 1], np.full(e, v_max)))
    bad = [v for v in verify(robots, D, Limits(v_max=v_max), gmap) if v.kind != "acceleration"]
    return FleetPlan(not bad, robots, "no_schedule" if bad else None, bad[0].robots if bad else ())
