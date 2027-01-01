"""Several robots with assigned goals on one map.

Every robot gets a few candidate streamlines (different homotopy classes, and
different exit angles inside a class). A search picks one path per robot and,
wherever two paths come too close, which robot goes first; the timing of each
choice comes from conformal_nav.coordination. Paths may cross in space, never
in time.

The boundary system of the map does not depend on A and B, so one factorisation
serves all robots.
"""
from __future__ import annotations

import heapq
import itertools
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .coordination import (Track, _map_violation, find_conflicts, holds, make_track, start_delays,
                           verify)
from .panel import PanelPlanner, PanelSystem
from .speed import Limits, polygon_clearance

EXIT_OFFSETS = tuple(s * d for d in (0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.4) for s in (-1, 1))
CONFLICT_COST = 3.0             # s: what an open conflict adds to a node's search priority
MAX_DETOUR = 1.5                # slowest candidate / fastest candidate


@dataclass
class PathOption:
    path: np.ndarray
    track: Track
    word: tuple                 # homotopy class (HomotopyMap.word)
    gammas: np.ndarray
    theta: float
    bend: float                 # sum of squared turning angles
    time: float                 # travel time alone on the map


@dataclass
class FleetPlan:
    ok: bool
    robots: list                # Trajectory per robot, [] on failure
    reason: str = None          # invalid_input | no_path | no_schedule | budget
    blocking: tuple = ()        # robots that caused the failure
    options: list = field(default_factory=list)     # chosen PathOption per robot
    precedences: tuple = ()
    stats: dict = field(default_factory=dict)


def _bend(path):
    d = np.diff(path)
    d = d[np.abs(d) > 1e-12]
    return float(np.sum(np.angle(d[1:] / d[:-1]) ** 2)) if len(d) > 1 else 0.0


def _separation(p, q, n=50):
    """Largest distance between two paths at equal fractions of their length."""
    w = np.linspace(0, 1, n)
    return np.max(np.abs(np.interp(w, np.linspace(0, 1, len(p)), p)
                         - np.interp(w, np.linspace(0, 1, len(q)), q)))


class MultiRobotPlanner:
    """Central planner for robots of equal radius and limits.

    gmap: GridMap already inflated by `radius`. The distance between two robot
    centres stays >= 2 radius + margin. Robots occupy their start from t = 0 and
    stay at their goal."""

    def __init__(self, gmap, radius=0.15, margin=0.1, limits=None, k=6, ds=0.1,
                 speed_opt=True, joint=False, w_smooth=0.05, w_curv=0.2,
                 max_nodes=2000, time_limit=60.0):
        self.gmap = gmap
        self.radius, self.margin = radius, margin
        self.D = 2 * radius + margin
        self.D_check = self.D + ds
        self.limits = limits or Limits()
        self.k, self.ds = k, ds
        self.speed_opt, self.joint = speed_opt, joint
        self.w_smooth, self.w_curv = w_smooth, w_curv
        self.max_nodes, self.time_limit = max_nodes, time_limit
        self._planner = PanelPlanner(gmap=gmap, homotopy="map", speed=self.limits)
        self._systems = {}      # free component -> (bodies, PanelSystem, clearance)

    # -- candidate paths of one robot
    def _system(self, A):
        key = self._planner._label(A)
        if key not in self._systems:
            bodies = self._planner._bodies_for(A)
            self._systems[key] = bodies, PanelSystem(bodies), polygon_clearance(bodies)
        return self._systems[key]

    def _option(self, path, clearance, gammas, theta, word=None, hm=None):
        """PathOption of a polyline, or None if its cells touch an obstacle."""
        track = make_track(path, clearance, self.limits, self.ds)
        if _map_violation(track.trajectory(), self.gmap) is not None:
            return None
        if word is None:
            word = hm.word(path) if hm is not None else ()
        return PathOption(path, track, word, np.asarray(gammas), float(theta), _bend(path),
                          float(track.times[-1]))

    def _trace(self, A, B):
        """Streamline options of all classes, best of each class first."""
        pl = self._planner
        bodies, system, clearance = self._system(A)
        cands, fld, _ = pl.plan(A, B, bodies=bodies, system=system)
        hm = pl.homotopy_map(A)
        best = list(pl.last_classes) or [c for c in cands[:1] if c.ok]
        G = [c.gammas for c in best for _ in EXIT_OFFSETS]
        T = [c.theta + d for c in best for d in EXIT_OFFSETS]
        more = pl._evaluate(fld, np.array(G), T) if best else []
        out = [self._option(c.path, clearance, c.gammas, c.theta, hm=hm) for c in best + more if c.ok]
        return [o for o in out if o is not None]

    def options(self, A, B):
        """Up to k different paths A -> B, fastest first; [] if there is none."""
        A, B = complex(A), complex(B)
        pl = self._planner
        if pl._label(A) != pl._label(B):
            return []
        _, _, clearance = self._system(A)
        straight = self._option(np.array([A, B]), clearance, [], 0.0)
        if abs(B - A) <= 2 * self.ds and straight is not None:
            return [straight]                           # nothing to choose on one or two cells
        pool = sorted(self._trace(A, B), key=lambda o: o.time)
        if not pool:
            return [straight] if straight is not None else []
        pool = [o for o in pool if o.time <= MAX_DETOUR * pool[0].time]
        out, rest, seen = [], [], set()
        for o in pool:
            (rest if o.word in seen else out).append(o)
            seen.add(o.word)
        out = out[:self.k]
        for o in rest:
            if len(out) == self.k:
                break
            if all(o.word != p.word or _separation(o.path, p.path) >= 0.5 * self.D for p in out):
                out.append(o)
        return sorted(out, key=lambda o: o.time)

    # -- fleet
    def _check_input(self, tasks):
        """Robots with an unusable task, () if all are fine."""
        gm = self.gmap
        for i, task in enumerate(tasks):
            for z in task:
                if not np.isfinite(z):
                    return (i,)
                c = gm.to_cell(z)
                if not gm.inside(*c) or gm.occ[c]:
                    return (i,)
        for i in range(len(tasks)):
            for j in range(i + 1, len(tasks)):
                if any(abs(a - b) < self.D_check for a, b in zip(tasks[i], tasks[j])):
                    return (i, j)
        return ()

    def plan(self, tasks):
        """tasks: [(start, goal), ...] as complex points. Returns a FleetPlan."""
        tasks = [(complex(a), complex(b)) for a, b in tasks]
        bad = self._check_input(tasks)
        if bad:
            return FleetPlan(False, [], "invalid_input", bad)
        options = [self.options(a, b) for a, b in tasks]
        none = tuple(i for i, o in enumerate(options) if not o)
        if none:
            return FleetPlan(False, [], "no_path", none)
        return self._search(options)

    # -- search over paths and passing orders
    def _conflicts(self, options, i, a, j, b):
        """Conflicts of robot i on option a with robot j on option b (i < j)."""
        oi, oj = options[i][a], options[j][b]
        key = (i, j, id(oi), id(oj))
        if key not in self._cache:
            self._cache[key] = (oi, oj, find_conflicts(oi.track, oj.track, self.D_check, i, j))
        return self._cache[key][2]

    def _never_compatible(self, options, i, j):
        """True if no pair of options of robots i and j has a passing order."""
        return all(any(c.i_first is None and c.j_first is None
                       for c in self._conflicts(options, i, a, j, b))
                   for a in range(len(options[i])) for b in range(len(options[j])))

    def _expand(self, options, choice, decided):
        """Timing of a node: (T, constraints, open conflicts) or None if the
        decided orders contradict each other. An undecided conflict that the
        timing happens to respect adds its order to the constraints."""
        n = len(options)
        base = [options[i][choice[i]].track.times for i in range(n)]
        order = {d[:3]: d[3] for d in decided}
        precs, undecided = [], []
        for i, j in itertools.combinations(range(n), 2):
            for k, c in enumerate(self._conflicts(options, i, choice[i], j, choice[j])):
                first = order.get((i, j, k))
                if first is None:
                    undecided.append((k, c))
                else:
                    precs += c.i_first if first == i else c.j_first
        d = start_delays(base, precs)
        if d is None:
            return None
        T = [t + x for t, x in zip(base, d)]
        conflicts = []
        for k, c in undecided:
            for precs_c in (c.i_first, c.j_first):
                if precs_c is not None and holds(precs_c, T):
                    precs += precs_c
                    break
            else:
                if c.i_first is None and c.j_first is None:
                    t = 0.0
                else:
                    t = float(np.min(np.maximum(T[c.i][c.cells[:, 0]], T[c.j][c.cells[:, 1]])))
                conflicts.append((t, c.i, c.j, k, c))
        return T, tuple(precs), conflicts

    def _search(self, options, fixed=None):
        """Best-first search. fixed: {robot: option index} that must not change."""
        fixed = fixed or {}
        n = len(options)
        self._cache = {}
        deadline = time.monotonic() + self.time_limit
        count = itertools.count()
        branched, rejected, nodes = Counter(), 0, 0
        heap, seen = [], set()

        def push(choice, decided):
            key = (choice, decided)
            if key in seen:
                return
            seen.add(key)
            r = self._expand(options, choice, decided)
            if r is not None:
                cost = sum(float(t[-1]) for t in r[0])
                heapq.heappush(heap, (cost + CONFLICT_COST * len(r[2]), len(r[2]), next(count), choice, decided, r))

        def fail(reason):
            pair = min(branched, key=lambda p: (-branched[p], p)) if branched else ()
            return FleetPlan(False, [], reason, pair, stats=dict(nodes=nodes, rejected=rejected))

        push(tuple(fixed.get(i, 0) for i in range(n)), frozenset())
        while heap:
            if nodes >= self.max_nodes or time.monotonic() > deadline:
                return fail("budget")
            nodes += 1
            _, _, _, choice, decided, (T, precs, conflicts) = heapq.heappop(heap)
            if not conflicts:
                chosen = [options[i][choice[i]] for i in range(n)]
                robots = [o.track.trajectory(t) for o, t in zip(chosen, T)]
                if verify(robots, self.D, self.limits, self.gmap):
                    rejected += 1
                    continue
                return FleetPlan(True, robots, options=chosen, precedences=precs,
                                 stats=dict(nodes=nodes, rejected=rejected))
            _, i, j, k, c = min(conflicts, key=lambda x: x[:4])
            branched[i, j] += 1
            if c.i_first is None and c.j_first is None and self._never_compatible(options, i, j):
                branched = Counter({(i, j): 1})
                return fail("no_schedule")
            if c.i_first is not None:
                push(choice, decided | {(i, j, k, i)})
            if c.j_first is not None:
                push(choice, decided | {(i, j, k, j)})
            for r in (i, j):
                if r in fixed:
                    continue
                keep = frozenset(d for d in decided if r not in d[:2])
                for a in range(len(options[r])):
                    if a != choice[r]:
                        push(choice[:r] + (a,) + choice[r + 1:], keep)
        return fail("no_schedule")
