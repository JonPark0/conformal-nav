"""Evaluation of multi-robot planning (conformal_nav.multi).

    python3 -m examples.multi_robot                  # all runs -> out/multi/summary.csv, summary.md
    python3 -m examples.multi_robot --quick          # one seed, up to 5 robots
    python3 -m examples.multi_robot --only C1,C2
    python3 -m examples.multi_robot --figures        # out/multi/multi_robot.png, .gif

| id | map | property shown |
|----|-----|----------------|
| C1 | intersection of two 2.4 m hallways | passing at different times |
| C2 | 1.6 m hallway, head on | passing side by side |
| C3 | circle in an open room, everyone to the opposite point | dense symmetric traffic |
| C4 | office map, random starts and goals | number of robots |
| C5 | dead-end lane for one robot, head on | safe failure |

Every result is checked by conformal_nav.coordination.verify. A method only
counts as successful without distance, map and speed violations; CBS and ORCA do
not model acceleration, so theirs is not checked.
"""
import argparse
import csv
import itertools
import os
import time
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from conformal_nav.coordination import closest_approach, verify
from conformal_nav.grid import GridMap
from conformal_nav.multi import MultiRobotPlanner
from conformal_nav.multi_baselines import cbs, independent, orca, prioritized
from conformal_nav.speed import curvature, resample
from examples import style
from examples.benchmark import RES, ROBOT_R
from examples.demo_grid import office
from examples.scenarios import room

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "multi")
MARGIN = 0.1
D = 2 * ROBOT_R + MARGIN
SPACING = D + 0.2                       # between random starts / goals
CASES = [("C1", n, 0) for n in (2, 4, 8)] + [("C2", 2, 0)] + [("C3", n, 0) for n in (4, 8, 12)] \
    + [("C4", n, s) for n in (2, 5, 10, 20) for s in range(10)] + [("C5", 2, 0)]
METHODS = ["independent", "prioritized", "cbs", "orca", "delays", "speed", "joint"]
LABEL = {"independent": "no coordination", "prioritized": "prioritised", "cbs": "CBS (grid)",
         "orca": "ORCA", "delays": "ours, start delays", "speed": "ours, + speed",
         "joint": "ours, + joint"}
NO_ACCEL = ("cbs", "orca")


# --------------------------------------------------------------- scenarios
def scenario(name, n, seed=0):
    """(inflated GridMap, [(start, goal), ...])"""
    occ, xx, yy = room()
    c = 6 + 4j
    if name == "C1":
        occ |= (abs(yy - 4) > 1.2) & (abs(xx - 6) > 1.2)
        side = (-0.5j, 0.5, 0.5j, -0.5)                       # right-hand lane of each arm
        out = (-4.5, -3.2j, 4.5, 3.2j)
        tasks = [(c + o + s, c - o + s) for o, s in zip(out, side)]
        tasks += [(c + o - s, c - o - s) for o, s in zip(out, side)]
        tasks = [tasks[k] for k in ([0, 1] if n == 2 else range(n))]
    elif name == "C2":
        occ |= (abs(yy - 4) > 0.8) & (xx > 3) & (xx < 9)
        tasks = [(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j)]
    elif name == "C3":
        tasks = [(complex(c + 3.3 * z), complex(c - 3.3 * z))
                 for z in np.exp(2j * np.pi * np.arange(n) / n)]
    elif name == "C4":
        occ = office()
    elif name == "C5":
        occ |= abs(yy - 4) > 0.35
        tasks = [(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j)]
    gm = GridMap(occ, RES, robot_radius=ROBOT_R)
    if name == "C4":
        rng = np.random.default_rng([seed, n])
        lab, _ = ndimage.label(~gm.occ)
        cells = np.argwhere((lab == np.argmax(np.bincount(lab[lab > 0]))) & (gm.dist > 0.1))

        def points():
            out = []
            while len(out) < n:
                z = complex(gm.to_world(*cells[rng.integers(len(cells))]))
                if all(abs(z - q) >= SPACING for q in out):
                    out.append(z)
            return out
        tasks = list(zip(points(), points()))
    return gm, tasks


# -------------------------------------------------------------------- runs
def run_method(method, gm, tasks):
    if method == "cbs":
        return cbs(gm, tasks, D, max_nodes=100_000)
    if method == "orca":
        return orca(gm, tasks, D)
    p = MultiRobotPlanner(gm, ROBOT_R, MARGIN, speed_opt=method in ("speed", "joint"),
                          joint=method == "joint")
    return {"independent": independent, "prioritized": prioritized}.get(
        method, MultiRobotPlanner.plan)(p, tasks)


def max_curvature(path):
    s, p = resample(path, 0.05)
    return float(curvature(p, s).max()) if s[-1] > 0.2 else 0.0


def run(args):
    case, method = args
    gm, tasks = scenario(*case)
    t0 = time.perf_counter()
    plan = run_method(method, gm, tasks)
    cpu = time.perf_counter() - t0
    row = dict(scenario=case[0], robots=case[1], seed=case[2], method=method, ok=plan.ok,
               reason=plan.reason or "", blocking=" ".join(map(str, plan.blocking)), cpu=cpu)
    if plan.robots:
        R = plan.robots
        skip = ("acceleration",) if method in NO_ACCEL else ()
        bad = [v for v in verify(R, D, MultiRobotPlanner(gm).limits, gm) if v.kind not in skip]
        row.update(
            violations=len(bad),
            min_dist=min((closest_approach(a, b)[0] for a, b in itertools.combinations(R, 2)),
                         default=np.inf),
            arrival_sum=sum(float(r.t[-1]) for r in R), makespan=max(float(r.t[-1]) for r in R),
            length=sum(float(np.abs(np.diff(r.path)).sum()) for r in R),
            kappa=max(max_curvature(r.path) for r in R),
            objective=plan.stats.get("objective", ""), speed_nodes=plan.stats.get("speed_nodes", ""))
    return row


def summarise(rows):
    """Markdown table: one line per scenario, fleet size and method."""
    solo = {(r["scenario"], r["robots"], r["seed"]): r.get("arrival_sum") for r in rows
            if r["method"] == "independent"}
    out = ["| scenario | robots | method | solved | violations | min dist [m] | arrivals / solo | "
           "last arrival [s] | length [m] | max kappa [1/m] | cpu [s] | failures |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in itertools.groupby(rows, key=lambda r: (r["scenario"], r["robots"])):
        g = list(g)
        for m in METHODS:
            mine = [r for r in g if r["method"] == m]
            if not mine:
                continue
            good = [r for r in mine if r["ok"]]
            med = lambda f, rs=good: f"{np.median([f(r) for r in rs]):.2f}" if rs else "-"
            ref = lambda r: solo.get((r["scenario"], r["robots"], r["seed"]))
            fails = {}
            for r in mine:
                if not r["ok"]:
                    fails[r["reason"]] = fails.get(r["reason"], 0) + 1
            out.append(
                f"| {key[0]} | {key[1]} | {LABEL[m]} | {len(good)}/{len(mine)} | "
                f"{sum(r.get('violations', 0) for r in mine)} | "
                + (f"{min(r['min_dist'] for r in mine if r.get('violations') is not None):.2f}"
                   if any(r.get("violations") is not None for r in mine) else "-")
                + f" | {med(lambda r: r['arrival_sum'] / ref(r), [r for r in good if ref(r)])}"
                f" | {med(lambda r: r['makespan'])} | {med(lambda r: r['length'])}"
                f" | {med(lambda r: r['kappa'])} | {med(lambda r: r['cpu'], mine)} | "
                + ", ".join(f"{k} {v}" for k, v in sorted(fails.items())) + " |")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------- figures
def _draw(ax, gm, plan, colors, title):
    style.occupancy(ax, gm.occ, gm.res, gm.origin)
    for r, c in zip(plan.robots, colors):
        ax.plot(r.path.real, r.path.imag, color=c, lw=1.4)
        ax.plot(r.path[0].real, r.path[0].imag, "o", color=c, ms=5)
        ax.plot(r.path[-1].real, r.path[-1].imag, "*", color=c, ms=9)
    ax.set(title=title, aspect="equal", xticks=[], yticks=[])


def figures(out):
    style.apply()
    os.makedirs(out, exist_ok=True)
    shown = [("C1", 4, 0), ("C2", 2, 0), ("C3", 8, 0), ("C4", 10, 0)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 5.6), height_ratios=(2, 1))
    for (name, n, seed), (ax, bx) in zip(shown, axes.T):
        gm, tasks = scenario(name, n, seed)
        plan = run_method("speed", gm, tasks)
        colors = plt.cm.tab10(np.arange(n) % 10)
        _draw(ax, gm, plan, colors, f"{name}: {n} robots")
        t = np.linspace(0, max(r.t[-1] for r in plan.robots), 800)
        P = np.array([r.at(t) for r in plan.robots])
        gap = np.min([np.abs(P[i] - P[j]) for i, j in itertools.combinations(range(n), 2)], axis=0)
        bx.plot(t, gap, color=style.PATH)
        bx.axhline(D, color=style.APF, ls="--", lw=1)
        bx.set(xlabel="t [s]", ylim=(0, 2), ylabel="closest pair [m]")
        if name == "C3":
            animate(gm, plan, colors, os.path.join(out, "multi_robot.gif"))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "multi_robot.png"))
    plt.close(fig)


def animate(gm, plan, colors, path, fps=10):
    from matplotlib.animation import FuncAnimation, PillowWriter
    fig, ax = plt.subplots(figsize=(6, 4))
    _draw(ax, gm, plan, colors, "")
    discs = [ax.add_patch(plt.Circle((0, 0), ROBOT_R, color=c, zorder=5)) for c in colors]
    T = np.arange(0, max(r.t[-1] for r in plan.robots) + 1, 2 / fps)       # 2x real time

    def frame(k):
        for d, r in zip(discs, plan.robots):
            z = r.at(float(T[k]))
            d.center = (z.real, z.imag)
        return discs
    FuncAnimation(fig, frame, frames=len(T)).save(path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one seed, up to 5 robots")
    ap.add_argument("--only", default="", help="comma-separated scenario ids")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--figures", action="store_true", help="draw the figures only")
    a = ap.parse_args()
    if a.figures:
        return figures(OUT)
    only = [x for x in a.only.split(",") if x]
    cases = [c for c in CASES if (not only or c[0] in only)
             and (not a.quick or (c[1] <= 5 and c[2] == 0))]
    jobs = [(c, m) for c in cases for m in METHODS]
    os.makedirs(OUT, exist_ok=True)
    rows = []
    with Pool(a.jobs) as pool:
        for r in pool.imap(run, jobs):
            rows.append(r)
            print(r["scenario"], r["robots"], r["seed"], r["method"],
                  "ok" if r["ok"] else r["reason"], f"{r['cpu']:.1f} s", flush=True)
    fields = ["scenario", "robots", "seed", "method", "ok", "reason", "blocking", "violations",
              "min_dist", "arrival_sum", "makespan", "length", "kappa", "objective",
              "speed_nodes", "cpu"]
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    md = summarise(rows)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
