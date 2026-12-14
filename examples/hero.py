"""The idea in one figure (README / docs front page).

    python -m examples.hero                  # -> out/hero.png

Left: the field of the chosen circulations. Every streamline leaving A (one per
exit angle) ends at B; the planner keeps one of them (blue).
Right: the same path in the warped frame: the path is a straight line and the
walls / obstacles beside it are bent instead (strip of +-1.2 m unrolled along
the path).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner
from conformal_nav.relview import unroll
from examples import style
from examples.demo_grid import office

OUT = os.path.join(os.path.dirname(__file__), "..", "out")
RES, ROBOT_R = 0.05, 0.15


def main():
    style.apply()
    occ = office()
    gm = GridMap(occ, RES, robot_radius=ROBOT_R)
    A, B = 1.0 + 1.5j, 11.0 + 4.0j
    cands, fld, _ = PanelPlanner(gmap=gm).plan(A, B)
    best = cands[0]
    # the streamline family of the chosen circulations: one per exit angle
    th = best.theta + np.linspace(-1.35, 1.35, 31)
    paths, done = fld.trace(np.repeat(best.gammas[None], len(th), 0), th)

    R = 1.5
    s, n, X, overlap = unroll(best.path, R, RES / 2)
    fig = plt.figure(figsize=(10, 10.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[8, 2 * R + 0.4], hspace=0.18)
    a1 = fig.add_subplot(gs[0])
    style.occupancy(a1, occ, RES)
    for p, ok in zip(paths, done):
        if ok:
            a1.plot(p.real, p.imag, color="0.55", lw=0.6)
    a1.plot(best.path.real, best.path.imag, color=style.PATH, lw=3)
    a1.plot([A.real, B.real], [A.imag, B.imag], "k--", lw=0.8)
    style.endpoints(a1, A, B)
    a1.set_aspect("equal"); a1.set_xticks([]); a1.set_yticks([])
    a1.set_title("physical plane: streamlines from A all end at B; the planner keeps one")

    a2 = fig.add_subplot(gs[1])
    i = np.clip((X.imag / RES).astype(int), 0, occ.shape[0] - 1)
    j = np.clip((X.real / RES).astype(int), 0, occ.shape[1] - 1)
    a2.pcolormesh(s, n, np.where(occ[i, j], style.OBST, style.FREE), cmap="gray", vmin=0, vmax=1,
                  shading="nearest")
    # the other streamlines in strip coordinates (s, n): nearest path sample
    from scipy.spatial import cKDTree
    k0 = int(np.argmin(np.abs(n)))
    P = X[k0]                                     # the path
    N = (X[k0 + 1] - P) / (n[k0 + 1] - n[k0])     # the strip's (smoothed) normal
    tree = cKDTree(np.c_[P.real, P.imag])
    for p, ok in zip(paths, done):
        if not ok:
            continue
        d, k = tree.query(np.c_[p.real, p.imag])
        nn = (np.conj(N[k]) * (p - P[k])).real
        m = np.abs(nn) <= R
        q = np.where(m, nn, np.nan)
        a2.plot(s[k], q, color="0.55", lw=0.6)
    a2.axhline(0, color=style.PATH, lw=3)
    a2.plot(0, 0, "o", color=style.START, ms=8); a2.plot(s[-1], 0, "*", color=style.GOAL, ms=13)
    a2.set_xlim(-0.3, s[-1] + 0.3); a2.set_aspect("equal")
    a2.set_xlabel("along the path [m]"); a2.set_ylabel("beside [m]")
    a2.set_title("warped frame (strip of +-1.5 m along the path): the path is straight, "
                 "the surroundings and the other streamlines bend")
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "hero.png"))
    print("->", os.path.join(OUT, "hero.png"))


if __name__ == "__main__":
    main()
