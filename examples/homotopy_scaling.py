"""Planning time vs number of obstacles near the A-B line.

    python -m examples.homotopy_scaling      # -> out/scaling/scaling.png, summary.md

A 14 x 6 m room with n pillars scattered along the A-B line: every pillar can be
passed on either side, so enumerating circulation signs costs 2^n traces. The
hybrid planner takes the homotopy class from a coarse grid A* path instead.
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "scaling")
RES = 0.05


def forest(n, rng, W=14.0, H=6.0):
    h, w = int(H / RES), int(W / RES)
    occ = np.zeros((h, w), bool)
    occ[[0, -1], :] = True
    occ[:, [0, -1]] = True
    yy, xx = np.mgrid[0:h, 0:w] * RES
    for x in np.linspace(1.5, W - 1.5, n):
        y, r = H / 2 + rng.uniform(-0.6, 0.6), rng.uniform(0.15, 0.25)
        occ |= (xx - x) ** 2 + (yy - y) ** 2 < r * r
    return occ, 0.6 + H / 2 * 1j, W - 0.6 + H / 2 * 1j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="*", default=[2, 4, 6, 8, 10, 12, 16, 20, 24])
    ap.add_argument("--enum-max", type=int, default=12, help="largest n run with enumeration")
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    res = {"hybrid": {}, "enumerate": {}}
    for n in args.n:
        for mode in ("hybrid", "enumerate"):
            if mode == "enumerate" and n > args.enum_max:
                continue
            ts, ls, oks = [], [], []
            for sd in range(args.seeds):
                occ, A, B = forest(n, np.random.default_rng(100 * n + sd))
                pl = PanelPlanner(gmap=GridMap(occ, RES, robot_radius=0.1), homotopy=mode)
                pl._bodies_for(A)                                  # boundary tracing not timed
                t = time.perf_counter()
                c, _, _ = pl.plan(A, B)
                ts.append(time.perf_counter() - t)
                oks.append(c[0].ok)
                ls.append(c[0].length / abs(B - A) if c[0].ok else np.nan)
            res[mode][n] = (np.median(ts), np.mean(oks), np.nanmedian(ls))
            print(f"n={n:2d} {mode:9s} time {np.median(ts):7.2f} s  ok {np.mean(oks) * 100:3.0f}%  "
                  f"length/straight {np.nanmedian(ls):.3f}", flush=True)

    lines = ["| pillars n | hybrid time [s] | enumerate time [s] | hybrid length / straight | "
             "enumerate length / straight |", "|---|---|---|---|---|"]
    for n in args.n:
        h = res["hybrid"][n]
        e = res["enumerate"].get(n)
        lines.append(f"| {n} | {h[0]:.2f} | {e[0]:.2f} | {h[2]:.3f} | {e[2]:.3f} |" if e else
                     f"| {n} | {h[0]:.2f} | - | {h[2]:.3f} | - |")
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(summary + "\n")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode, c in (("enumerate", "C3"), ("hybrid", "C0")):
        ns = sorted(res[mode])
        ax.semilogy(ns, [res[mode][n][0] for n in ns], "o-", color=c, label=mode)
    ax.set_xlabel("pillars near the A-B line (n)")
    ax.set_ylabel("planning time [s] (median)")
    ax.set_title("homotopy class: 2^n sign enumeration vs coarse A* (hybrid)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "scaling.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
