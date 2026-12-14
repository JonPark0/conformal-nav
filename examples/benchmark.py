"""Benchmark: conformal (harmonic streamline) planner vs grid A* baselines.

Methods
  astar          : 8-connected A* on the inflated grid (shortest, jagged)
  astar_smooth   : astar + Nav2-simple-smoother-style smoothing
  navfn_smooth   : A* with inflation cost (NavFn-like) + smoothing
  theta_star     : Theta* any-angle path (near-Euclidean-shortest reference)
  grid           : this project, grid Laplace solver (homotopy enumeration + Gamma refinement)
  panel          : this project, line-frame panel solver (1-D arrays, no grid)
  panel_enum     : panel with the old 2^k circulation-sign enumeration (no coarse A*)
  panel_short    : panel + tightening in its homotopy class (clearance 0.2 m)

Metrics: success, length / optimal (Euclidean shortest path on the inflated map,
conformal_nav.reference.VisibilityGraph), min/mean clearance to raw (un-inflated)
obstacles, max / RMS curvature, total turning, per-query time.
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
from conformal_nav.panel import PanelPlanner
from conformal_nav.reference import VisibilityGraph
from examples.demo_grid import office

RES = 0.05
ROBOT_R = 0.15
OUT = os.path.join(os.path.dirname(__file__), "..", "out", "bench")
METHODS = ["astar", "astar_smooth", "navfn_smooth", "theta_star", "grid", "panel_enum", "panel",
           "panel_short"]
SHORTEN = 0.2
OURS = "panel_short"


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


def maze_map(rng, cols=12, rows=8, cell=1.0, wall=0.1, loops=0.12):
    """Recursive-backtracker maze (cell x cell m) with a fraction of extra openings."""
    W, H = int(cols * cell / RES), int(rows * cell / RES)
    occ = np.zeros((H, W), bool)
    t = max(1, int(round(wall / RES)))
    c = int(round(cell / RES))
    for i in range(rows + 1):
        occ[min(i * c, H - t):min(i * c, H - t) + t, :] = True
    for j in range(cols + 1):
        occ[:, min(j * c, W - t):min(j * c, W - t) + t] = True
    seen = np.zeros((rows, cols), bool)
    stack = [(0, 0)]; seen[0, 0] = True

    def open_wall(a, b):
        (i0, j0), (i1, j1) = a, b
        if i0 == i1:   # horizontal neighbours -> vertical wall at column max(j)
            x = max(j0, j1) * c
            occ[i0 * c + t:(i0 + 1) * c, x:x + t] = False
        else:
            y = max(i0, i1) * c
            occ[y:y + t, j0 * c + t:(j0 + 1) * c] = False

    while stack:
        i, j = stack[-1]
        nb = [(i + di, j + dj) for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if 0 <= i + di < rows and 0 <= j + dj < cols and not seen[i + di, j + dj]]
        if not nb:
            stack.pop(); continue
        n = nb[rng.integers(len(nb))]
        open_wall((i, j), n); seen[n] = True; stack.append(n)
    for _ in range(int(loops * rows * cols)):        # extra openings -> loops / holes
        i, j = rng.integers(rows), rng.integers(cols)
        if rng.random() < 0.5 and j + 1 < cols:
            open_wall((i, j), (i, j + 1))
        elif i + 1 < rows:
            open_wall((i, j), (i + 1, j))
    return occ


def corridor_map(H=160, W=240):
    """Hallway with offices on both sides, 0.9 m doors."""
    occ = np.zeros((H, W), bool)
    occ[:2, :] = occ[-2:, :] = occ[:, :2] = occ[:, -2:] = True
    yy, xx = (np.mgrid[0:H, 0:W] + 0.5) * RES
    for y0 in (3.2, 4.8):                                # hallway walls (1.4 m wide)
        occ |= (abs(yy - y0) <= 0.06)
    for x in np.arange(2.4, 12, 2.4):                    # office partitions
        occ |= (abs(xx - x) <= 0.06) & ((yy < 3.2) | (yy > 4.8))
    for x in np.arange(1.2, 12, 2.4):                    # doors
        occ &= ~((abs(xx - x) <= 0.45) & (abs(yy - 3.2) <= 0.1))
        occ &= ~((abs(xx - x + 0.6) <= 0.45) & (abs(yy - 4.8) <= 0.1))
    occ |= (abs(xx - 6.0) <= 0.3) & (abs(yy - 4.0) <= 0.25)   # cart in the hallway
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


def run_method(name, gm, planner, panel, A, B):
    t = time.perf_counter()
    if name == "astar":
        p = astar(gm, A, B)
    elif name == "astar_smooth":
        p = smooth(astar(gm, A, B), gm)
    elif name == "navfn_smooth":
        p = smooth(astar(gm, A, B, cost_weight=3.0, decay=4.0), gm)
    elif name == "theta_star":
        p = theta_star(gm, A, B)
    elif name == "grid":
        cands, _, _ = planner.plan(A, B)
        p = cands[0].path if cands and cands[0].ok else None
    else:
        try:
            cands, _, _ = panel[name].plan(A, B)
            p = cands[0].path if cands and cands[0].ok else None
        except Exception as e:  # noqa: BLE001 - report as failure
            print("panel error:", e)
            p = None
    return p, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=4)
    ap.add_argument("--queries", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mazes", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    maps = [("office", office())] + [(f"rand{i}", random_map(rng)) for i in range(args.maps)]
    maps += [("corridor", corridor_map())] + [(f"maze{i}", maze_map(rng)) for i in range(args.mazes)]
    rows, examples = [], {}
    for mname, raw in maps:
        gm = GridMap(raw, RES, robot_radius=ROBOT_R)
        raw_dist = ndimage.distance_transform_edt(~raw) * RES
        planner = Planner(gm)
        panel = {"panel": PanelPlanner(gmap=gm),
                 "panel_enum": PanelPlanner(gmap=gm, homotopy="enumerate"),
                 "panel_short": PanelPlanner(gmap=gm, shorten=SHORTEN)}
        queries = sample_queries(gm, rng, args.queries)
        t = time.perf_counter()
        planner.solver = GridSolver(gm, seed=queries[0][0])     # map precompute
        t_pre = time.perf_counter() - t
        print(f"[{mname}] holes={len(gm.holes)} grid precompute={t_pre:.2f}s", flush=True)
        vgs = {}
        for qi, (A, B) in enumerate(queries):
            key = PanelPlanner(gmap=gm)._label(A)
            if key not in vgs:
                vgs[key] = VisibilityGraph(gm, A)
            opt = vgs[key].query(A, B)
            L_opt = float(np.sum(np.abs(np.diff(opt)))) if opt is not None else abs(B - A)
            paths = {}
            for meth in METHODS:
                p, dt = run_method(meth, gm, planner, panel, A, B)
                paths[meth] = p
                row = dict(map=mname, q=qi, method=meth, ok=p is not None, time=dt,
                           straight=abs(B - A), optimal=L_opt)
                if p is not None:
                    row.update(metrics(p, raw_dist, gm))
                rows.append(row)
            grp = mname.rstrip("0123456789")
            if grp not in examples and all(v is not None for v in paths.values()):
                examples[grp] = (gm, A, B, paths)

    with open(os.path.join(OUT, "results.csv"), "w", newline="") as f:
        keys = ["map", "q", "method", "ok", "time", "straight", "optimal", "length", "min_clear",
                "mean_clear", "max_kappa", "rms_kappa", "turning"]
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

    # ---- summary (only queries where every method succeeded, for fairness)
    by_q = {}
    for r in rows:
        by_q.setdefault((r["map"], r["q"]), {})[r["method"]] = r
    common = [v for v in by_q.values() if all(v[m]["ok"] for m in METHODS)]
    lines = [f"Queries: {len(by_q)} total, {len(common)} solved by all methods "
             f"(robot radius {ROBOT_R} m, res {RES} m)", "",
             "| method | success | length / optimal | min clear [m] | mean clear [m] | "
             "max kappa [1/m] | RMS kappa [1/m] | turning [rad] | time [s] |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        succ = np.mean([v[m]["ok"] for v in by_q.values()])
        def med(k):
            return np.median([v[m][k] for v in common])
        ratio = np.median([v[m]["length"] / v[m]["optimal"] for v in common])
        lines.append(f"| {m} | {succ * 100:.0f}% | {ratio:.3f} | {med('min_clear'):.3f} | "
                     f"{med('mean_clear'):.3f} | {med('max_kappa'):.1f} | {med('rms_kappa'):.2f} | "
                     f"{med('turning'):.2f} | {med('time'):.3f} |")
    lines.append("")
    lines.append("Values are medians over queries solved by all methods.")
    # paired comparison of conformal against each baseline
    lines += ["", f"Paired (per query) {OURS} vs others, median ratio {OURS}/other:", "",
              f"| other | length | min clear | RMS kappa | {OURS} shorter in |",
              "|---|---|---|---|---|"]
    for m in [x for x in METHODS if x != OURS]:
        r = lambda k: np.median([v[OURS][k] / max(v[m][k], 1e-9) for v in common])
        shorter = np.mean([v[OURS]["length"] < v[m]["length"] for v in common])
        lines.append(f"| {m} | {r('length'):.3f} | {r('min_clear'):.2f} | "
                     f"{r('rms_kappa'):.2f} | {shorter * 100:.0f}% |")
    # per map type: success rate and medians over that type's common queries
    lines += ["", "Per map type (success over all queries; medians over queries solved by all):", "",
              "| map type | method | success | length / optimal | min clear [m] | max kappa [1/m] | time [s] |",
              "|---|---|---|---|---|---|---|"]
    for grp in ["office", "rand", "corridor", "maze"]:
        qs = [v for (mn, _), v in by_q.items() if mn.rstrip("0123456789") == grp]
        cm = [v for v in qs if all(v[m]["ok"] for m in METHODS)]
        for m in METHODS:
            succ = np.mean([v[m]["ok"] for v in qs])
            if cm:
                ratio = np.median([v[m]["length"] / v[m]["optimal"] for v in cm])
                mc = np.median([v[m]["min_clear"] for v in cm])
                mk = np.median([v[m]["max_kappa"] for v in cm])
            else:
                ratio = mc = mk = float("nan")
            tm = np.median([v[m]["time"] for v in qs])
            lines.append(f"| {grp} ({len(qs)}) | {m} | {succ * 100:.0f}% | {ratio:.3f} | {mc:.3f} | "
                         f"{mk:.1f} | {tm:.3f} |")
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(summary + "\n")

    # ---- figures
    for grp, (gm, A, B, paths) in examples.items():
        fig, ax = plt.subplots(figsize=(11, 7))
        ext = (0, gm.W * RES, 0, gm.H * RES)
        ax.imshow(gm.occ, origin="lower", extent=ext, cmap="Greys", alpha=0.8)
        for (m, p), c in zip(paths.items(), ["C1", "C2", "C3", "C4", "C5", "y", "b", "m"]):
            ax.plot(p.real, p.imag, color=c, lw=3 if m.startswith("panel") else 1.6, label=m)
        ax.plot(A.real, A.imag, "go", ms=10); ax.plot(B.real, B.imag, "r*", ms=15)
        ax.legend(fontsize=8); ax.set_aspect("equal"); ax.set_title(f"example query ({grp})")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"example_{grp}.png"), dpi=110)
        plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(20, 4.2))
    for ax, (k, lab) in zip(axs, [("ratio", "length / optimal"), ("min_clear", "min clearance [m]"),
                                   ("rms_kappa", "RMS curvature [1/m]"), ("time", "time [s]")]):
        data = []
        for m in METHODS:
            if k == "ratio":
                data.append([v[m]["length"] / v[m]["optimal"] for v in common])
            else:
                data.append([v[m][k] for v in common])
        ax.boxplot(data, tick_labels=METHODS, showfliers=False)
        ax.set_title(lab); ax.tick_params(axis="x", rotation=25)
        if k == "time":
            ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "boxplots.png"), dpi=110)


if __name__ == "__main__":
    main()
