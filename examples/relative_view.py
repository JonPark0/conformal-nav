"""Surroundings of the planned path, seen relative to the path.

    python -m examples.relative_view            # -> out/relative/*.png, *.gif

Top: the map; the strip of half-width R around the path is highlighted.
Below: the strip unrolled: the path is a horizontal line at its true length and
the walls and obstacles beside it come along (conformal_nav.relview). Long paths
wrap over several rows. The GIF shows the strip unrolling from the map.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from scipy import ndimage

from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner
from conformal_nav.relview import coverage, unroll
from examples.benchmark import RES, ROBOT_R, corridor_map, maze_map
from examples.demo_grid import office

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "relative")
ROW = 14.0               # metres of path per row of the unrolled strip


def cmap_():
    c = plt.get_cmap("viridis").copy()
    c.set_under("black")
    c.set_bad((0, 0, 0, 0))
    return c


def sample(val, X):
    i = np.clip(np.floor(X.imag / RES).astype(int), 0, val.shape[0] - 1)
    j = np.clip(np.floor(X.real / RES).astype(int), 0, val.shape[1] - 1)
    return val[i, j]


def render(name, occ, A, B, out, radius=1.0):
    gm = GridMap(occ, RES, robot_radius=ROBOT_R)
    path = PanelPlanner(gmap=gm).plan(A, B)[0][0].path
    ds = RES / 2
    s, n, X, overlap = unroll(path, radius, ds)
    L = s[-1]
    val = ndimage.distance_transform_edt(~occ) * RES
    val[occ] = -1.0
    vmax = np.percentile(val[val > 0], 95)
    V = sample(val, X)
    cov = coverage(occ.shape, RES, 0j, X)
    W, H = occ.shape[1] * RES, occ.shape[0] * RES
    cm = cmap_()

    nrow = int(np.ceil(L / ROW))
    h_map = 13 * H / W * 0.75
    h_row = 2 * radius * 13 / ROW * 0.9 + 0.6
    fig = plt.figure(figsize=(13, h_map + nrow * h_row + 0.6))
    gs = fig.add_gridspec(1 + nrow, 1, height_ratios=[h_map] + [h_row] * nrow, hspace=0.5)
    a1 = fig.add_subplot(gs[0])
    a1.imshow(val, origin="lower", extent=(0, W, 0, H), cmap=cm, vmin=1e-3, vmax=vmax, alpha=0.25)
    a1.imshow(np.ma.masked_where(~cov, val), origin="lower", extent=(0, W, 0, H), cmap=cm,
              vmin=1e-3, vmax=vmax)
    a1.plot(path.real, path.imag, "r", lw=2)
    a1.plot(A.real, A.imag, "go", ms=8); a1.plot(B.real, B.imag, "r*", ms=12)
    a1.set_xlim(0, W); a1.set_ylim(0, H)
    a1.set_title(f"[{name}] map: strip of +-{radius:.1f} m around the path")
    for r in range(nrow):
        a2 = fig.add_subplot(gs[1 + r])
        a2.pcolormesh(s, n, V, cmap=cm, vmin=1e-3, vmax=vmax, shading="nearest")
        if overlap.any():
            a2.contourf(s, n, overlap.astype(float), levels=[0.5, 1.5], colors="none",
                        hatches=["////"])
        a2.axhline(0, color="r", lw=2)
        if r == 0:
            a2.plot(0, 0, "go", ms=8)
        if r == nrow - 1:
            a2.plot(L, 0, "r*", ms=12)
        a2.set_xlim(r * ROW, (r + 1) * ROW if nrow > 1 else L); a2.set_ylim(-radius, radius)
        a2.set_aspect("equal"); a2.set_ylabel("left [m]")
        if r == 0:
            a2.set_title(f"unrolled: path horizontal, true length {L:.1f} m ({L / abs(B - A):.2f} x |AB|); "
                         f"hatched = strip overlaps itself ({overlap.mean() * 100:.1f}%)")
        if r == nrow - 1:
            a2.set_xlabel("along the path [m] (A -> B)")
    fn = os.path.join(out, f"relative_{name}.png")
    fig.savefig(fn, dpi=110, bbox_inches="tight"); plt.close(fig)

    # GIF: the strip moves from the map onto a horizontal line starting at A
    Y = A + (s[None, :] + 1j * n[:, None])
    allp = np.concatenate([X.ravel(), Y.ravel()])
    ext = (min(0, allp.real.min()) - 0.3, max(W, allp.real.max()) + 0.3,
           min(0, allp.imag.min()) - 0.3, max(H, allp.imag.max()) + 0.3)
    fig, ax = plt.subplots(figsize=(11, 11 * (ext[3] - ext[2]) / (ext[1] - ext[0]) + 0.6))
    frames = np.concatenate([np.zeros(6), np.linspace(0, 1, 30), np.ones(10), np.linspace(1, 0, 30)])

    def frame(a):
        ax.clear()
        e = 0.5 - 0.5 * np.cos(np.pi * a)
        ax.imshow(val, origin="lower", extent=(0, W, 0, H), cmap=cm, vmin=1e-3, vmax=vmax,
                  alpha=0.25 * (1 - e) + 0.05)
        P = (1 - e) * X + e * Y
        ax.pcolormesh(P.real, P.imag, V, cmap=cm, vmin=1e-3, vmax=vmax, shading="gouraud")
        c = P[len(n) // 2]
        ax.plot(c.real, c.imag, "r", lw=2)
        ax.plot(A.real, A.imag, "go", ms=8)
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect("equal")
        ax.set_title(f"[{name}] unrolling the surroundings of the path: {e * 100:3.0f}%")
    anim = animation.FuncAnimation(fig, frame, frames=frames)
    gif = os.path.join(out, f"relative_{name}.gif")
    anim.save(gif, writer=animation.PillowWriter(fps=12), dpi=60)
    plt.close(fig)
    print(f"{name}: L={L:.1f} m ({L / abs(B - A):.2f} x), overlap {overlap.mean() * 100:.1f}% "
          f"-> {fn}, {gif}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="*", default=["office", "corridor", "maze"])
    ap.add_argument("--radius", type=float, default=1.0, help="strip half-width [m]")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cases = {
        "office": (office(), 1.0 + 1.5j, 11.0 + 4.0j),
        "corridor": (corridor_map(), 0.9 + 6.5j, 10.6 + 1.5j),
        "maze": (maze_map(np.random.default_rng(3)), 0.55 + 0.55j, 11.45 + 7.45j),
    }
    for m in args.maps:
        render(m, *cases[m], OUT, radius=args.radius)


if __name__ == "__main__":
    main()
