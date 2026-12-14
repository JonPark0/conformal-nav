"""Travel time of the streamline chosen by length (+ curvature) vs by time.

    python -m examples.speed_bench           # -> out/speed/summary.md

Same queries as the benchmark maps. Every path is timed with the same speed
profile (conformal_nav.speed, grid clearance, Limits()).
"""
import os
import time

import numpy as np

from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner
from conformal_nav.speed import Limits, grid_clearance, speed_profile
from examples.benchmark import RES, ROBOT_R, corridor_map, maze_map, random_map, sample_queries
from examples.demo_grid import office

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "speed")
LIM = Limits()
METHODS = {
    "panel (length)": dict(),
    "panel_short (0.2 m)": dict(shorten=0.2),
    "panel (time)": dict(speed=LIM),
}


def main(k=8):
    maps = {"office": office(), "rand": random_map(np.random.default_rng(2)),
            "corridor": corridor_map(), "maze": maze_map(np.random.default_rng(3))}
    lines = ["| map | method | length [m] | time [s] | mean speed [m/s] | cpu [s] |",
             "|---|---|---|---|---|---|"]
    for name, occ in maps.items():
        gm = GridMap(occ, RES, robot_radius=ROBOT_R)
        gc = grid_clearance(gm)
        qs = sample_queries(gm, np.random.default_rng(0), k)
        res = {m: [] for m in METHODS}
        for A, B in qs:
            row = {}
            for m, kw in METHODS.items():
                t0 = time.time()
                c = PanelPlanner(gmap=gm, **kw).plan(A, B)[0][0]
                dt = time.time() - t0
                if not c.ok:
                    break
                row[m] = (c.length, speed_profile(c.path, gc, LIM).time, dt)
            if len(row) == len(METHODS):
                for m in METHODS:
                    res[m].append(row[m])
        for m in METHODS:
            r = np.array(res[m])
            lines.append(f"| {name} ({len(r)}) | {m} | {r[:, 0].mean():.2f} | {r[:, 1].mean():.2f} | "
                         f"{(r[:, 0] / r[:, 1]).mean():.2f} | {np.median(r[:, 2]):.2f} |")
    s = "\n".join(lines)
    print(s)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
