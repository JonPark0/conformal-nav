"""Cross-check the C++ core (ros2/conformal_nav_planner, conformal_nav_cli)
against the Python panel planner on the benchmark maps and queries.

    python -m examples.cpp_crosscheck --cli PATH/TO/conformal_nav_cli [--shorten 0.2]
"""
import argparse
import os
import subprocess
import tempfile
import time

import numpy as np
from scipy import ndimage

from conformal_nav.baselines import metrics
from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner
from examples.benchmark import RES, ROBOT_R, corridor_map, maze_map, random_map, sample_queries
from examples.demo_grid import office

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "bench")


def write_grid(gm, path):
    with open(path, "w") as f:
        f.write(f"{gm.W} {gm.H} {gm.res} {gm.origin.real} {gm.origin.imag}\n")
        np.savetxt(f, gm.occ.astype(int), fmt="%d")


def run_cli(cli, grid_txt, A, B, shorten=0.0):
    out = subprocess.run([cli, grid_txt, *map(str, (A.real, A.imag, B.real, B.imag, shorten))],
                         capture_output=True, text=True)
    lines = out.stdout.strip().splitlines()
    ok, _, _, _, ms = lines[0].split()
    pts = np.array([[float(v) for v in ln.split()] for ln in lines[1:]])
    return ok == "1", pts[:, 0] + 1j * pts[:, 1], float(ms) / 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--maps", type=int, default=5)
    ap.add_argument("--queries", type=int, default=10)
    ap.add_argument("--mazes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shorten", type=float, default=0.0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    maps = [("office", office())] + [(f"rand{i}", random_map(rng)) for i in range(args.maps)]
    maps += [("corridor", corridor_map())] + [(f"maze{i}", maze_map(rng)) for i in range(args.mazes)]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for mname, raw in maps:
            gm = GridMap(raw, RES, robot_radius=ROBOT_R)
            raw_dist = ndimage.distance_transform_edt(~raw) * RES
            txt = os.path.join(tmp, mname + ".txt")
            write_grid(gm, txt)
            panel = PanelPlanner(gmap=gm, shorten=args.shorten or None)
            for A, B in sample_queries(gm, rng, args.queries):
                t = time.perf_counter()
                c, _, _ = panel.plan(A, B)
                tp = time.perf_counter() - t
                okc, pc, tc = run_cli(args.cli, txt, A, B, args.shorten)
                r = dict(map=mname.rstrip("0123456789"), straight=abs(B - A),
                         py_ok=c[0].ok, cpp_ok=okc, py_t=tp, cpp_t=tc)
                if c[0].ok:
                    r.update({"py_" + k: v for k, v in metrics(c[0].path, raw_dist, gm).items()})
                if okc:
                    r.update({"cpp_" + k: v for k, v in metrics(pc, raw_dist, gm).items()})
                rows.append(r)
                print(f"{mname:9s} py {c[0].ok:d} {tp:6.3f}s  cpp {okc:d} {tc:6.3f}s", flush=True)

    both = [r for r in rows if r["py_ok"] and r["cpp_ok"]]
    lines = [f"Queries: {len(rows)}; both solved: {len(both)}; shorten: {args.shorten}", "",
             "| impl | success | length / straight | min clear [m] | max kappa [1/m] | time [s] |",
             "|---|---|---|---|---|---|"]
    for impl in ("py", "cpp"):
        succ = np.mean([r[impl + "_ok"] for r in rows])
        med = lambda k: np.median([r[f"{impl}_{k}"] for r in both])  # noqa: E731
        ratio = np.median([r[impl + "_length"] / r["straight"] for r in both])
        name = "Python" if impl == "py" else "C++"
        lines.append(f"| {name} | {succ * 100:.0f}% | {ratio:.3f} | {med('min_clear'):.3f} | "
                     f"{med('max_kappa'):.1f} | {np.median([r[impl + '_t'] for r in rows]):.4f} |")
    lines += ["", "Per map type, median time [s] (Python / C++) and C++ speed-up:", "",
              "| map | Python | C++ | speed-up |", "|---|---|---|---|"]
    for g in dict.fromkeys(r["map"] for r in rows):
        sub = [r for r in rows if r["map"] == g]
        a, b = np.median([r["py_t"] for r in sub]), np.median([r["cpp_t"] for r in sub])
        lines.append(f"| {g} | {a:.3f} | {b:.4f} | {a / b:.0f}x |")
    os.makedirs(OUT, exist_ok=True)
    name = "cpp_vs_python" + (f"_short{args.shorten}" if args.shorten else "") + ".md"
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
