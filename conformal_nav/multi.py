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

from .coordination import (Precedence, Track, _map_violation, find_conflicts, groups, holds,
                           make_track, optimise_speed, schedule_objective, start_delays, verify)
from .panel import PanelPlanner, PanelSystem
from .speed import Limits, polygon_clearance

EXIT_OFFSETS = tuple(s * d for d in (0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.4) for s in (-1, 1))
# search priority (s) added per open conflict, and per conflict that no order
# resolves: first close to the cheapest plan, then greedy for crowded fleets
CAREFUL, GREEDY = (3.0, 10.0), (30.0, 100.0)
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
        limits = limits or Limits()
        if not all(np.isfinite(x) and x >= 0 for x in (radius, margin)):
            raise ValueError("radius and margin must be finite and >= 0")
        if not all(np.isfinite(x) and x > 0 for x in (ds, limits.v_max, limits.v_min, limits.a_acc,
                                                      limits.a_brake, limits.a_lat)):
            raise ValueError("ds, speed and acceleration limits must be finite and > 0")
        self.gmap = gmap
        self.radius, self.margin = radius, margin
        self.D = 2 * radius + margin
        self.D_check = self.D + ds
        self.limits = limits
        self.k, self.ds = k, ds
        self.speed_opt, self.joint = speed_opt, joint
        self.w_smooth, self.w_curv = w_smooth, w_curv
        self.max_nodes, self.time_limit = max_nodes, time_limit
        self._planner = PanelPlanner(gmap=gmap, homotopy="map", speed=self.limits)
        self._cache, self._n_speed = {}, 0              # conflicts; speed-optimised nodes
        self._fields = {}       # (start, goal) -> LineFrameField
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
        self._fields[A, B] = fld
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
        deadline = time.monotonic() + self.time_limit
        plan = self._search(options, deadline)
        if plan.ok and self.joint:
            plan = self._refine(plan, tasks, deadline)
        return plan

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

    def _timing(self, tracks, precs, speed):
        """Node times under the constraints, or None: start delays where they
        suffice, optimised speeds for groups of robots where they do not."""
        T = [None] * len(tracks)
        for g in groups(len(tracks), precs):
            pos = {r: n for n, r in enumerate(g)}
            sub = [Precedence(pos[p.first], p.cell_first, pos[p.second], p.cell_second)
                   for p in precs if p.first in pos]
            mine = [tracks[r] for r in g]
            d = start_delays([t.times for t in mine], sub)
            if d is not None:
                times = [t.times + x for t, x in zip(mine, d)]
            elif speed:
                s = optimise_speed(mine, sub, self.limits, self.w_smooth, iters=3)
                if s is None:
                    return None
                self._n_speed += 1
                times = s.times
            else:
                return None
            for r, t in zip(g, times):
                T[r] = t
        return T

    def _expand(self, options, choice, decided, speed=False):
        """Timing of a node: (T, constraints, open conflicts) or None if the
        decided orders contradict each other. An undecided conflict that the
        timing happens to respect adds its order to the constraints."""
        n = len(options)
        order = {d[:3]: d[3] for d in decided}
        precs, undecided = [], []
        for i, j in itertools.combinations(range(n), 2):
            for k, c in enumerate(self._conflicts(options, i, choice[i], j, choice[j])):
                first = order.get((i, j, k))
                if first is None:
                    undecided.append((k, c))
                else:
                    precs += c.i_first if first == i else c.j_first
        T = self._timing([options[i][choice[i]].track for i in range(n)], precs, speed)
        if T is None:
            return None
        conflicts = []
        for k, c in undecided:
            for precs_c in (c.i_first, c.j_first):
                if precs_c is not None and holds(precs_c, T, 1e-6):
                    precs += precs_c
                    break
            else:
                if c.i_first is None and c.j_first is None:
                    t = 0.0
                else:
                    t = float(np.min(np.maximum(T[c.i][c.cells[:, 0]], T[c.j][c.cells[:, 1]])))
                conflicts.append((t, c.i, c.j, k, c))
        return T, tuple(precs), conflicts

    def _objective(self, chosen, times):
        return schedule_objective([o.track for o in chosen], times, self.w_smooth) \
            + self.w_curv * sum(o.bend for o in chosen)

    def _finish(self, chosen, T, precs, polish=True):
        """Verified plan from a conflict-free node, None if it fails the check."""
        tracks = [o.track for o in chosen]
        found = [T]
        if self.speed_opt and polish:
            s = optimise_speed(tracks, precs, self.limits, self.w_smooth)
            if s is not None:
                found.append(s.times)
        for times in sorted(found, key=lambda t: self._objective(chosen, t)):
            robots = [t.trajectory(x) for t, x in zip(tracks, times)]
            if not verify(robots, self.D, self.limits, self.gmap):
                return FleetPlan(True, robots, options=chosen, precedences=precs,
                                 stats=dict(objective=self._objective(chosen, times)))
        return None

    def _search(self, options, deadline=np.inf):
        """Passes over the same search space, each up to max_nodes nodes: start
        delays only (careful, then greedy), then with speeds optimised where
        start delays cannot satisfy the orders."""
        self._cache, self._n_speed = {}, 0
        passes = [(CAREFUL, False), (GREEDY, False)] + [(GREEDY, True)] * self.speed_opt
        nodes, plan = 0, None
        for weights, speed in passes:
            if plan is not None and plan.reason == "no_schedule" and not speed:
                continue                                # the space is exhausted already
            if plan is not None and plan.stats["hopeless"]:
                break
            plan = self._search_pass(options, weights, speed, deadline)
            nodes += plan.stats["nodes"]
            if plan.ok:
                break
        plan.stats.update(nodes=nodes, speed_nodes=self._n_speed)
        return plan

    def _search_pass(self, options, weights, speed, deadline, decided=frozenset(), polish=True):
        """Best-first search over (option per robot, decided passing orders)."""
        n = len(options)
        count = itertools.count()
        branched, rejected, nodes = Counter(), 0, 0
        heap, seen = [], set()

        def push(choice, decided):
            key = (choice, decided)
            if key in seen:
                return
            seen.add(key)
            r = self._expand(options, choice, decided, speed)
            if r is not None:
                cost = sum(float(t[-1]) for t in r[0])
                cost += sum(weights[c.i_first is None and c.j_first is None] for *_, c in r[2])
                heapq.heappush(heap, (cost, len(r[2]), next(count), choice, decided, r))

        def fail(reason, pair=None):
            hopeless = pair is not None
            if pair is None and branched:
                pair = min(branched, key=lambda p: (-branched[p], p))
            return FleetPlan(False, [], reason, pair or (),
                             stats=dict(nodes=nodes, rejected=rejected, hopeless=hopeless))

        push((0,) * n, decided)
        while heap:
            if nodes >= self.max_nodes or time.monotonic() > deadline:
                return fail("budget")
            nodes += 1
            _, _, _, choice, decided, (T, precs, conflicts) = heapq.heappop(heap)
            if not conflicts:
                plan = self._finish([options[i][choice[i]] for i in range(n)], T, precs, polish)
                if plan is None:
                    rejected += 1
                    continue
                plan.stats.update(nodes=nodes, rejected=rejected)
                return plan
            _, i, j, k, c = min(conflicts, key=lambda x: x[:4])
            branched[i, j] += 1
            if c.i_first is None and c.j_first is None and self._never_compatible(options, i, j):
                return fail("no_schedule", (i, j))
            if c.i_first is not None:
                push(choice, decided | {(i, j, k, i)})
            if c.j_first is not None:
                push(choice, decided | {(i, j, k, j)})
            for r in (i, j):
                keep = frozenset(d for d in decided if r not in d[:2])
                for a in range(len(options[r])):
                    if a != choice[r]:
                        push(choice[:r] + (a,) + choice[r + 1:], keep)
        return fail("no_schedule")

    # -- joint refinement of path shapes and speeds
    def _variants(self, option, A, B, rng, n=8):
        """Options near `option`: other circulation magnitudes and exit angles,
        same signs and same homotopy class."""
        fld = self._fields.get((A, B))
        if fld is None or len(option.gammas) != len(fld.hole_idx):
            return []                                   # a straight segment
        G = option.gammas * np.exp(rng.normal(0, 0.3, (n, len(option.gammas))))
        T = option.theta + rng.normal(0, 0.2, n)
        clearance, hm = self._system(A)[2], self._planner.homotopy_map(A)
        out = [self._option(c.path, clearance, c.gammas, c.theta, hm=hm)
               for c in self._planner._evaluate(fld, G, T) if c.ok]
        return [o for o in out if o is not None and o.word == option.word]

    def _orders(self, chosen, times, skip):
        """Passing orders of a plan between all robots but `skip`."""
        single, out = [[o] for o in chosen], set()
        for i, j in itertools.combinations(range(len(chosen)), 2):
            if skip in (i, j):
                continue
            for k, c in enumerate(self._conflicts(single, i, 0, j, 0)):
                first = i if c.i_first is not None and holds(c.i_first, times, 1e-5) else j
                out.add((i, j, k, first))
        return frozenset(out)

    def _refine(self, plan, tasks, deadline, sweeps=3):
        """Vary one robot's path at a time, the most delayed first, and keep a
        variant when the whole plan gets better."""
        rng = np.random.default_rng(0)
        before = plan.stats["objective"]
        tried = accepted = 0
        for _ in range(sweeps):
            improved = False
            late = [r.t[-1] - o.time for r, o in zip(plan.robots, plan.options)]
            for r in sorted(range(len(tasks)), key=lambda r: (-late[r], r)):
                if time.monotonic() > deadline:
                    break
                decided = self._orders(plan.options, [x.t for x in plan.robots], r)
                best = None
                for o in self._variants(plan.options[r], *tasks[r], rng):
                    tried += 1
                    single = [[o] if i == r else [p] for i, p in enumerate(plan.options)]
                    new = self._search_pass(single, CAREFUL, False, deadline, decided, polish=False)
                    if new.ok and (best is None or new.stats["objective"] < best.stats["objective"]):
                        best = new
                if best is None:
                    continue
                best = self._finish(best.options, [x.t for x in best.robots], best.precedences)
                if best is not None and best.stats["objective"] < plan.stats["objective"] - 1e-6:
                    best.stats = {**plan.stats, **best.stats}
                    plan, improved, accepted = best, True, accepted + 1
            if not improved:
                break
        plan.stats.update(objective_before_joint=before, joint_tried=tried, joint_accepted=accepted)
        return plan
