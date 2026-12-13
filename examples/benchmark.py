"""Benchmark: conformal (harmonic streamline) planner vs grid A* baselines.

Methods
  astar          : 8-connected A* on the inflated grid (shortest, jagged)
  astar_smooth   : astar + Nav2-simple-smoother-style smoothing
  navfn_smooth   : A* with inflation cost (NavFn-like) + smoothing
  theta_star     : Theta* any-angle path (near-Euclidean-shortest reference)
  conformal      : this project (homotopy enumeration + Gamma refinement)

Metrics: success, length, min/mean clearance to raw (un-inflated) obstacles,
max / RMS curvature, total turning, per-query time.
"""
import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from conformal_nav.baselines import astar, metrics, smooth, theta_star
from conformal_nav.grid import GridMap, GridSolver, Planner
from examples.demo_grid import office

RES = 0.05
ROBOT_R = 0.15
OUT = os.path.join(os.path.dirname(__file__), "..", "out", "bench")
METHODS = ["astar", "astar_smooth", "navfn_smooth", "theta_star", "conformal"]


def random_map(rng, H=160, W=240, n=9):
    occ = np.zeros((H, W), bool)
    occ[:2, :] = occ[-2:, :] = occ[:, :2] = occ[:, -2:] = True
    yy, xx = (np.mgrid[0:H, 0:W] + 0.5) * RES
    for _ in range(n):
        cx, cy = rng.uniform(1, W * RES - 1), rng.uniform(1, H * RES - 1)
        if rng.random() < 0.5:
            r = rng.uniform(0.3, 0.8)
            occ |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        else:
            w, h = rng.uniform(0.3, 1.6), rng.uniform(0.3, 1.6)
            occ |= (abs(xx - cx) <= w / 2) & (abs(yy - cy) <= h / 2)
    return occ


def sample_queries(gm, rng, k, min_dist=4.0):
    lab, _ = ndimage.label(~gm.occ)
    main = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    cells = np.argwhere((lab == main) & (gm.dist > 0.2))
    out = []
    while len(out) < k:
        a, b = cells[rng.integers(len(cells), size=2)]
        A, B = gm.to_world(*a), gm.to_world(*b)
        if abs(A - B) >= min_dist:
            out.append((A, B))
    return out


def run_method(name, gm, planner, A, B):
    t = time.perf_counter()
    if name == "astar":
        p = astar(gm, A, B)
    elif name == "astar_smooth":
        p = smooth(astar(gm, A, B), gm)
    elif name == "navfn_smooth":
        p = smooth(astar(gm, A, B, cost_weight=3.0, decay=4.0), gm)
    elif name == "theta_star":
        p = theta_star(gm, A, B)
    else:
        cands, _, _ = planner.plan(A, B)
        p = cands[0].path if cands and cands[0].ok else None
    return p, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=4)
    ap.add_argument("--queries", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    maps = [("office", office())] + [(f"rand{i}", random_map(rng)) for i in range(args.maps)]
    rows, example = [], None
    for mname, raw in maps:
        gm = GridMap(raw, RES, robot_radius=ROBOT_R)
        raw_dist = ndimage.distance_transform_edt(~raw) * RES
        planner = Planner(gm)
        queries = sample_queries(gm, rng, args.queries)
        t = time.perf_counter()
        planner.solver = GridSolver(gm, seed=queries[0][0])     # map precompute
        t_pre = time.perf_counter() - t
        print(f"[{mname}] holes={len(gm.holes)} precompute={t_pre:.2f}s")
        for qi, (A, B) in enumerate(queries):
            paths = {}
            for meth in METHODS:
                p, dt = run_method(meth, gm, planner, A, B)
                paths[meth] = p
                row = dict(map=mname, q=qi, method=meth, ok=p is not None, time=dt,
                           straight=abs(B - A))
                if p is not None:
                    row.update(metrics(p, raw_dist, gm))
                rows.append(row)
            if mname == "office" and example is None and all(v is not None for v in paths.values()):
                example = (gm, A, B, paths)

    with open(os.path.join(OUT, "results.csv"), "w", newline="") as f:
        keys = ["map", "q", "method", "ok", "time", "straight", "length", "min_clear",
                "mean_clear", "max_kappa", "rms_kappa", "turning"]
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

    # ---- summary (only queries where every method succeeded, for fairness)
    by_q = {}
    for r in rows:
        by_q.setdefault((r["map"], r["q"]), {})[r["method"]] = r
    common = [v for v in by_q.values() if all(v[m]["ok"] for m in METHODS)]
    lines = [f"Queries: {len(by_q)} total, {len(common)} solved by all methods "
             f"(robot radius {ROBOT_R} m, res {RES} m)", "",
             "| method | success | length / straight | min clear [m] | mean clear [m] | "
             "max kappa [1/m] | RMS kappa [1/m] | turning [rad] | time [s] |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        succ = np.mean([v[m]["ok"] for v in by_q.values()])
        def med(k):
            return np.median([v[m][k] for v in common])
        ratio = np.median([v[m]["length"] / v[m]["straight"] for v in common])
        lines.append(f"| {m} | {succ * 100:.0f}% | {ratio:.3f} | {med('min_clear'):.3f} | "
                     f"{med('mean_clear'):.3f} | {med('max_kappa'):.1f} | {med('rms_kappa'):.2f} | "
                     f"{med('turning'):.2f} | {med('time'):.3f} |")
    lines.append("")
    lines.append("Values are medians over queries solved by all methods.")
    # paired comparison of conformal against each baseline
    lines += ["", "Paired (per query) conformal vs baseline, median ratio conformal/baseline:", "",
              "| baseline | length | min clear | RMS kappa | conformal shorter in |",
              "|---|---|---|---|---|"]
    for m in METHODS[:-1]:
        r = lambda k: np.median([v["conformal"][k] / max(v[m][k], 1e-9) for v in common])
        shorter = np.mean([v["conformal"]["length"] < v[m]["length"] for v in common])
        lines.append(f"| {m} | {r('length'):.3f} | {r('min_clear'):.2f} | "
                     f"{r('rms_kappa'):.2f} | {shorter * 100:.0f}% |")
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(summary + "\n")

    # ---- figures
    if example:
        gm, A, B, paths = example
        fig, ax = plt.subplots(figsize=(11, 7))
        ext = (0, gm.W * RES, 0, gm.H * RES)
        ax.imshow(gm.occ, origin="lower", extent=ext, cmap="Greys", alpha=0.8)
        for (m, p), c in zip(paths.items(), ["C1", "C2", "C3", "C4", "b"]):
            ax.plot(p.real, p.imag, color=c, lw=3 if m == "conformal" else 1.6, label=m)
        ax.plot(A.real, A.imag, "go", ms=10); ax.plot(B.real, B.imag, "r*", ms=15)
        ax.legend(); ax.set_aspect("equal"); ax.set_title("example query (office)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "example.png"), dpi=110)

    fig, axs = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, (k, lab) in zip(axs, [("ratio", "length / straight"), ("min_clear", "min clearance [m]"),
                                   ("rms_kappa", "RMS curvature [1/m]"), ("time", "time [s]")]):
        data = []
        for m in METHODS:
            if k == "ratio":
                data.append([v[m]["length"] / v[m]["straight"] for v in common])
            else:
                data.append([v[m][k] for v in common])
        ax.boxplot(data, tick_labels=METHODS, showfliers=False)
        ax.set_title(lab); ax.tick_params(axis="x", rotation=25)
        if k == "time":
            ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "boxplots.png"), dpi=110)


if __name__ == "__main__":
    main()
