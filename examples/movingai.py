"""MovingAI "room" benchmark maps (Sturtevant 2012), as an external yardstick.

    python -m examples.movingai              # -> out/movingai/summary.md, examples.png

The maps and scenarios are downloaded from movingai.com into out/movingai/
(not redistributed here; Open Data Commons Attribution License). Cite:

    N. Sturtevant, "Benchmarks for Grid-Based Pathfinding", IEEE Transactions on
    Computational Intelligence and AI in Games, 4(2):144-148, 2012.

The room maps are 512 x 512 cells of square rooms with one-cell doors. Here a
cell is CELL m (an indoor scale: 8room = 3.5 m rooms, 0.5 m doors), up-sampled
to 5 cm, inflated by the robot radius. Each query plans in a window around
start / goal (+ MARGIN cells; the window edge is a wall). Scenarios are taken
from the benchmark's .scen files (optimal 8-connected length between LMIN and
LMAX cells), every STRIDE-th one. Reference: Euclidean shortest path on the same
inflated window (visibility graph); the benchmark's own octile optimum is listed
for comparison.
"""
import argparse
import io
import os
import time
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from conformal_nav.baselines import astar, metrics, smooth, theta_star
from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner
from conformal_nav.reference import VisibilityGraph

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "movingai")
URL = "https://movingai.com/benchmarks/room/"
RES, ROBOT_R = 0.05, 0.15
CELL = 0.5
UP = int(round(CELL / RES))
MARGIN, LMIN, LMAX, STRIDE = 6, 16, 48, 7
METHODS = ["optimal", "theta_star", "astar_smooth", "panel", "panel_short"]


def fetch(name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        with urllib.request.urlopen(URL + name, timeout=60) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    return zipfile.ZipFile(path)


def read_map(zf, name):
    lines = zf.read(name).decode().splitlines()
    h = int(lines[1].split()[1]); w = int(lines[2].split()[1])
    rows = lines[4:4 + h]
    return np.array([[c not in ".G" for c in r[:w]] for r in rows], bool)


def read_scen(zf, name):
    out = []
    for ln in zf.read(name).decode().splitlines()[1:]:
        f = ln.split("\t")
        if len(f) >= 9:
            out.append((int(f[4]), int(f[5]), int(f[6]), int(f[7]), float(f[8])))
    return out


def window(occ, sx, sy, gx, gy):
    """Up-sampled window around start / goal: (occ, A, B) in metres."""
    H, W = occ.shape
    i0 = max(min(sy, gy) - MARGIN, 0); i1 = min(max(sy, gy) + MARGIN + 1, H)
    j0 = max(min(sx, gx) - MARGIN, 0); j1 = min(max(sx, gx) + MARGIN + 1, W)
    sub = occ[i0:i1, j0:j1]
    big = np.kron(sub, np.ones((UP, UP), bool))
    big[:2, :] = big[-2:, :] = big[:, :2] = big[:, -2:] = True
    A = complex((sx - j0 + 0.5) * CELL, (sy - i0 + 0.5) * CELL)
    B = complex((gx - j0 + 0.5) * CELL, (gy - i0 + 0.5) * CELL)
    return big, A, B


def run(m, gm, vg, A, B):
    t = time.perf_counter()
    if m == "optimal":
        p = vg.query(A, B)
    elif m == "theta_star":
        p = theta_star(gm, A, B)
    elif m == "astar_smooth":
        a = astar(gm, A, B)
        p = smooth(a, gm) if a is not None else None
    else:
        pl = PanelPlanner(gmap=gm, shorten=0.2 if m == "panel_short" else None)
        try:
            c = pl.plan(A, B)[0][0]
            p = c.path if c.ok else None
        except Exception as e:  # noqa: BLE001 - counted as a failure
            print("panel error:", e)
            p = None
    return p, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="*", default=[f"8room_00{k}" for k in range(5)])
    ap.add_argument("--per-map", type=int, default=6)
    a = ap.parse_args()
    zm, zs = fetch("room-map.zip"), fetch("room-scen.zip")
    rows, shown = [], []
    for name in a.maps:
        occ = read_map(zm, name + ".map")
        sc = [s for s in read_scen(zs, name + ".map.scen") if LMIN <= s[4] <= LMAX][::STRIDE][:a.per_map]
        for qi, (sx, sy, gx, gy, opt8) in enumerate(sc):
            big, A, B = window(occ, sx, sy, gx, gy)
            gm = GridMap(big, RES, robot_radius=ROBOT_R)
            raw = ndimage.distance_transform_edt(~big) * RES
            lab, _ = ndimage.label(~gm.occ)
            if lab[gm.to_cell(A)] == 0 or lab[gm.to_cell(A)] != lab[gm.to_cell(B)]:
                continue                     # not connected in the window at this robot size
            vg = VisibilityGraph(gm, A)
            r = dict(map=name, q=qi, opt8=opt8 * CELL)
            paths = {}
            for m in METHODS:
                p, dt = run(m, gm, vg, A, B)
                paths[m] = p
                r[m] = (p is not None, dt, metrics(p, raw, gm) if p is not None else None)
            rows.append(r)
            if len(shown) < 4 and all(paths[m] is not None for m in METHODS):
                shown.append((name, big, A, B, paths))
            print(f"{name} q{qi}: " + " ".join(
                f"{m}={'ok' if r[m][0] else 'FAIL'}" for m in METHODS), flush=True)

    ok_all = [r for r in rows if all(r[m][0] for m in METHODS)]
    lines = [f"MovingAI room maps {', '.join(a.maps)}: {len(rows)} queries "
             f"(cell {CELL} m, robot radius {ROBOT_R} m), {len(ok_all)} solved by all methods.", "",
             "| method | success | length / optimal | min clear [m] | max kappa [1/m] | plan [s] |",
             "|---|---|---|---|---|---|"]
    for m in METHODS:
        succ = np.mean([r[m][0] for r in rows])
        ratio = np.median([r[m][2]["length"] / r["optimal"][2]["length"] for r in ok_all])
        mc = np.median([r[m][2]["min_clear"] for r in ok_all])
        mk = "-" if m == "optimal" else f"{np.median([r[m][2]['max_kappa'] for r in ok_all]):.1f}"
        tm = np.median([r[m][1] for r in rows])
        lines.append(f"| {m} | {succ * 100:.0f}% | {ratio:.3f} | {mc:.2f} | {mk} | {tm:.2f} |")
    oct_ratio = np.median([r["optimal"][2]["length"] / r["opt8"] for r in ok_all])
    lines += ["", f"Euclidean optimum (inflated, any-angle) / benchmark octile optimum: median {oct_ratio:.3f}."]
    s = "\n".join(lines)
    print(s)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(s + "\n")

    if shown:
        fig, axes = plt.subplots(1, len(shown), figsize=(4.2 * len(shown), 4.4))
        for ax, (name, big, A, B, paths) in zip(np.atleast_1d(axes), shown):
            Wm, Hm = big.shape[1] * RES, big.shape[0] * RES
            ax.imshow(np.where(big, 0.25, 1.0), cmap="gray", origin="lower", vmin=0, vmax=1,
                      extent=(0, Wm, 0, Hm))
            for m, c, w, ls in (("optimal", "k", 1.2, "--"), ("theta_star", "tab:purple", 1.0, "-"),
                                ("panel", "tab:blue", 2.4, "-")):
                ax.plot(paths[m].real, paths[m].imag, color=c, lw=w, ls=ls, label=m)
            ax.plot(A.real, A.imag, "o", color="tab:green"); ax.plot(B.real, B.imag, "*", color="tab:red", ms=12)
            ax.set_title(name, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper left")
        fig.suptitle("MovingAI room maps (Sturtevant 2012), 0.5 m cells", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "examples.png"), dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
