"""Whole map seen relative to the planned path.

    python -m examples.relative_view            # -> out/relative/*.png, *.gif

Left: physical map with a 0.5 m reference grid and the path.
Right: the same map warped so that the path is the straight A-B segment; walls,
obstacles and the reference grid are carried along by a smooth (harmonic) field.
The GIF morphs between the two.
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
from conformal_nav.relview import folded_fraction, relative_warp, unroll
from examples.benchmark import RES, ROBOT_R, corridor_map, maze_map
from examples.demo_grid import office

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "relative")
GRID_STEP = 0.5          # reference grid [m]


def sample(val, X):
    """Nearest-cell value of the map at physical points X (complex)."""
    i = np.clip(np.floor(X.imag / RES).astype(int), 0, val.shape[0] - 1)
    j = np.clip(np.floor(X.real / RES).astype(int), 0, val.shape[1] - 1)
    return val[i, j]


def render_strip(name, occ, A, B, path, val, vmax, out, half_width=1.0):
    """Unrolled corridor along the path (true length), and a GIF of the unrolling."""
    ds = RES / 2
    s, n, X, fold = unroll(path, half_width, ds)
    V = sample(val, X)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_under("black")
    L = s[-1]
    fig, ax = plt.subplots(figsize=(min(4 + 1.6 * L, 30), 3.2))
    ax.pcolormesh(s, n, V, cmap=cmap, vmin=1e-3, vmax=vmax, shading="nearest")
    if fold.any():
        ax.contourf(s, n, fold.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    ax.axhline(0, color="r", lw=2)
    ax.set_xlabel("along the path [m] (true arclength)"); ax.set_ylabel("left of path [m]")
    ax.set_title(f"[{name}] corridor seen from the path, unrolled (L = {L:.1f} m, "
                 f"{L / abs(B - A):.2f} x straight); hatched = strip overlaps itself")
    ax.set_aspect("equal")
    fn = os.path.join(out, f"unrolled_{name}.png")
    fig.savefig(fn, dpi=110, bbox_inches="tight"); plt.close(fig)

    # GIF: the strip moves from the map onto a straight line from A
    e = (B - A) / abs(B - A)
    Y = A + e * (s[None, :] + 1j * n[:, None])
    allp = np.concatenate([X.ravel(), Y.ravel()])
    ext = (min(0, allp.real.min()) - 0.3, max(occ.shape[1] * RES, allp.real.max()) + 0.3,
           min(0, allp.imag.min()) - 0.3, max(occ.shape[0] * RES, allp.imag.max()) + 0.3)
    fig, ax = plt.subplots(figsize=(10, 10 * (ext[3] - ext[2]) / (ext[1] - ext[0]) + 0.6))
    frames = np.concatenate([np.zeros(6), np.linspace(0, 1, 30), np.ones(10), np.linspace(1, 0, 30)])
    W = occ.shape[1] * RES
    H = occ.shape[0] * RES

    def frame(a):
        ax.clear()
        w = 0.5 - 0.5 * np.cos(np.pi * a)
        ax.imshow(np.where(val < 0, -1.0, val), origin="lower", extent=(0, W, 0, H),
                  cmap=cmap, vmin=1e-3, vmax=vmax, alpha=0.25)
        P = (1 - w) * X + w * Y
        ax.pcolormesh(P.real, P.imag, V, cmap=cmap, vmin=1e-3, vmax=vmax, shading="nearest")
        c = P[len(n) // 2]
        ax.plot(c.real, c.imag, "r", lw=2)
        ax.plot(A.real, A.imag, "go", ms=8)
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect("equal")
        ax.set_title(f"[{name}] unrolling the corridor along the path: {w * 100:3.0f}%")
    anim = animation.FuncAnimation(fig, frame, frames=frames)
    gif = os.path.join(out, f"unrolled_{name}.gif")
    anim.save(gif, writer=animation.PillowWriter(fps=12), dpi=60)
    plt.close(fig)
    print(f"{name}: unrolled L={L:.1f} m, overlap {fold.mean() * 100:.1f}% -> {fn}, {gif}")


def cell_colours(occ):
    d = ndimage.distance_transform_edt(~occ) * RES
    d[occ] = -1
    return d


def draw(ax, P, val, occ, path, A, B, ext, vmax, title, alpha_bg=1.0):
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_under("black")
    pm = ax.pcolormesh(P.real, P.imag, val, cmap=cmap, vmin=1e-3, vmax=vmax, shading="flat",
                       alpha=alpha_bg)
    step = int(round(GRID_STEP / RES))
    for i in range(0, P.shape[0], step):
        ax.plot(P[i].real, P[i].imag, color="w", lw=0.5, alpha=0.6)
    for j in range(0, P.shape[1], step):
        ax.plot(P[:, j].real, P[:, j].imag, color="w", lw=0.5, alpha=0.6)
    ax.plot(path.real, path.imag, "r", lw=2.5, label="path")
    ax.plot([A.real, B.real], [A.imag, B.imag], "k--", lw=0.8, label="A-B line")
    ax.plot(A.real, A.imag, "go", ms=9)
    ax.plot(B.real, B.imag, "r*", ms=13)
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect("equal")
    ax.set_title(title)
    return pm


def render(name, occ, A, B, out, fix_border=True):
    gm = GridMap(occ, RES, robot_radius=ROBOT_R)
    best = PanelPlanner(gmap=gm).plan(A, B)[0][0]
    path = best.path
    Z, Zw = relative_warp(occ.shape, RES, 0j, path, A, B, fix_border=fix_border)
    fold = folded_fraction(Zw)
    straight = A + (B - A) * np.linspace(0, 1, 50)
    val = cell_colours(occ)
    vmax = np.percentile(val[val > 0], 95)
    ext = (0, occ.shape[1] * RES, 0, occ.shape[0] * RES)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 6.6))
    draw(a1, Z, val, occ, path, A, B, ext, vmax, f"[{name}] physical map")
    pm = draw(a2, Zw, val, occ, straight, A, B, ext, vmax,
              f"[{name}] relative to the path: path pulled straight, map follows")
    a1.legend(loc="upper right", fontsize=8)
    fig.colorbar(pm, ax=[a1, a2], label="distance to nearest obstacle [m] (black = obstacle)",
                 shrink=0.85, extend="min")
    fn = os.path.join(out, f"relative_{name}.png")
    fig.savefig(fn, dpi=110, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    frames = np.concatenate([np.linspace(0, 1, 24), np.ones(8), np.linspace(1, 0, 24), np.zeros(8)])
    # the path itself, carried by the same warp (it ends on the straight segment)
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(path)))])

    def frame(a):
        ax.clear()
        e = 0.5 - 0.5 * np.cos(np.pi * a)
        P = (1 - e) * Z + e * Zw
        pth = (1 - e) * path + e * (A + (B - A) * s / s[-1])
        draw(ax, P, val, occ, pth, A, B, ext, vmax,
             f"[{name}] warp {e * 100:3.0f}%  (0% = map, 100% = relative to the path)")
    anim = animation.FuncAnimation(fig, frame, frames=frames)
    gif = os.path.join(out, f"relative_{name}.gif")
    anim.save(gif, writer=animation.PillowWriter(fps=12), dpi=70)
    plt.close(fig)
    render_strip(name, occ, A, B, path, val, vmax, out)
    print(f"{name}: path/straight {s[-1] / abs(B - A):.3f}, folded cells {fold * 100:.2f}% -> {fn}, {gif}")
    return fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="*", default=["office", "corridor", "maze"])
    ap.add_argument("--free-border", action="store_true", help="let the map frame move too")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cases = {
        "office": (office(), 1.0 + 1.5j, 11.0 + 4.0j),
        "corridor": (corridor_map(), 0.9 + 6.5j, 10.6 + 1.5j),
        "maze": (maze_map(np.random.default_rng(3)), 0.55 + 0.55j, 11.45 + 7.45j),
    }
    for n in args.maps:
        render(n, *cases[n], OUT, fix_border=not args.free_border)


if __name__ == "__main__":
    main()
