"""Space-warp view of a planned path.

Builds the curvilinear (Phi, Psi) mesh around the best path:
  rows    = neighbouring streamlines Psi = Psi* + d  (exit angles theta* + d)
  columns = equipotentials Phi = const
and shows it three ways:
  1. physical plane: the mesh is bent around the obstacles
  2. straightened (w-plane) view: the same mesh as a rectangle, the path is a
     straight line and every obstacle collapses to a horizontal slit
  3. GIF morph between the two
Cells are coloured by distance to the nearest obstacle.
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
from examples.benchmark import RES, ROBOT_R, corridor_map, maze_map
from examples.demo_grid import office

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "warp")


def warp_mesh(fld, best, n_lines=161, n_cols=400, spread=2.4):
    """Positions X[k, j] of streamline k at equipotential j (global coords)."""
    d = np.linspace(-spread, spread, n_lines)
    G = np.repeat(best.gammas[None], n_lines, axis=0)
    paths, done = fld.trace(G, best.theta + d)
    # keep the contiguous block of successful streamlines around the centre
    c = n_lines // 2
    lo, hi = c, c
    while lo > 0 and done[lo - 1]:
        lo -= 1
    while hi < n_lines - 1 and done[hi + 1]:
        hi += 1
    d, paths = d[lo:hi + 1], paths[lo:hi + 1]
    ci = c - lo

    def phi_along(pg):
        z = fld.frame.to_local(pg)[1:-1]                # drop A and the B snap point
        S = np.broadcast_to(fld.strengths(best.gammas), (len(z) - 1, fld.P))
        dphi = (fld.dw((z[1:] + z[:-1]) / 2, S) * np.diff(z)).real
        return pg[1:-1], np.concatenate([[0], np.cumsum(dphi)])

    lines = [phi_along(p) for p in paths]
    # columns: uniform in arclength of the central path; streamlines that end a
    # little earlier near B are held at their last point (all converge on B)
    pc, phc = lines[ci]
    sc = np.concatenate([[0], np.cumsum(np.abs(np.diff(pc)))])
    s_cols = np.linspace(0, sc[-1], n_cols)
    phi_cols = np.interp(s_cols, sc, phc)
    X = np.empty((len(lines), n_cols), complex)
    for k, (p, ph) in enumerate(lines):
        ph = np.maximum.accumulate(ph)                  # guard tiny non-monotonic noise
        X[k] = np.interp(phi_cols, ph, p.real) + 1j * np.interp(phi_cols, ph, p.imag)
    return X, d, s_cols, ci


def straightened(fld, X, d, s_cols, ci):
    """Rectangle placed along the A-B line, lateral scale matched at the centre."""
    lat = np.median(np.abs(np.gradient(X, d, axis=0)[ci]))   # metres per unit Psi
    u = s_cols / s_cols[-1] * abs(fld.B - fld.A)       # fits the A-B segment in the morph
    U, V = np.meshgrid(u, d * lat)
    e = (fld.B - fld.A) / abs(fld.B - fld.A)
    return fld.A + e * (U + 1j * V), lat


def cell_values(gm, raw_dist, X):
    mid = (X[1:, 1:] + X[:-1, :-1] + X[1:, :-1] + X[:-1, 1:]) / 4
    q = (mid - gm.origin) / gm.res
    i = np.clip(np.floor(q.imag).astype(int), 0, gm.H - 1)
    j = np.clip(np.floor(q.real).astype(int), 0, gm.W - 1)
    val = raw_dist[i, j].copy()
    val[gm.occ[i, j]] = 0.0
    return val


def render(name, occ, A, B, out):
    gm = GridMap(occ, RES, robot_radius=ROBOT_R)
    raw_dist = ndimage.distance_transform_edt(~occ) * RES
    c, fld, rel = PanelPlanner(gmap=gm).plan(A, B)
    best = c[0]
    X, d, s_cols, ci = warp_mesh(fld, best)
    Y, lat = straightened(fld, X, d, s_cols, ci)
    val = cell_values(gm, raw_dist, X)
    vmax = np.percentile(val, 95)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_under("black")          # cells whose centre is inside an obstacle (slits)
    vmin = 1e-3
    ext = (0, gm.W * RES, 0, gm.H * RES)

    def mesh_lines(ax, P, step_r=6, step_c=20, color="w"):
        for k in range(0, P.shape[0], step_r):
            ax.plot(P[k].real, P[k].imag, color=color, lw=0.4, alpha=0.7)
        for j in range(0, P.shape[1], step_c):
            ax.plot(P[:, j].real, P[:, j].imag, color=color, lw=0.4, alpha=0.7)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(19, 7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a1.imshow(occ, origin="lower", extent=ext, cmap="Greys", alpha=0.9)
    pm = a1.pcolormesh(X.real, X.imag, val, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.85)
    mesh_lines(a1, X)
    a1.plot(best.path.real, best.path.imag, "r", lw=2.5, label="best path")
    a1.plot([A.real, B.real], [A.imag, B.imag], "k--", lw=0.8, label="A-B line")
    a1.set_aspect("equal"); a1.set_xlim(ext[:2]); a1.set_ylim(ext[2:])
    a1.set_title(f"[{name}] physical plane: mesh of streamlines (Psi) x equipotentials (Phi)")
    a1.legend(loc="upper right", fontsize=8)

    s = s_cols                                          # arclength of the best path
    a2.pcolormesh(s, d * lat, val, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
    U, V = np.meshgrid(s, d * lat)
    mesh_lines(a2, U + 1j * V)
    a2.axhline(0, color="r", lw=2.5)
    a2.set_aspect("auto")
    a2.set_xlabel("along path (equipotentials Phi, placed at best-path arclength, m)")
    a2.set_ylabel("across path (Psi, scaled at centre, m)")
    a2.set_title("straightened (w-plane): path = straight line, obstacles -> black slits")
    fig.colorbar(pm, ax=[a1, a2], label="distance to nearest obstacle [m]", shrink=0.8,
                 extend="min")
    fn = os.path.join(out, f"warp_{name}.png")
    fig.savefig(fn, dpi=110, bbox_inches="tight"); plt.close(fig)

    # morph animation physical <-> straightened
    fig, ax = plt.subplots(figsize=(10, 7))
    frames = np.concatenate([np.linspace(0, 1, 24) ** 2 * 0 + np.linspace(0, 1, 24),
                             np.ones(8), np.linspace(1, 0, 24), np.zeros(8)])
    def draw(a):
        ax.clear()
        ease = 0.5 - 0.5 * np.cos(np.pi * a)
        P = (1 - ease) * X + ease * Y
        ax.imshow(occ, origin="lower", extent=ext, cmap="Greys", alpha=0.35 * (1 - ease))
        ax.pcolormesh(P.real, P.imag, val, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.9)
        mesh_lines(ax, P)
        ax.plot(P[ci].real, P[ci].imag, "r", lw=2.5)
        ax.plot(A.real, A.imag, "go", ms=9); ax.plot(B.real, B.imag, "r*", ms=13)
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect("equal")
        ax.set_title(f"[{name}] warp {ease * 100:3.0f}%  (0% = physical, 100% = straight line)")
    anim = animation.FuncAnimation(fig, draw, frames=frames)
    gif = os.path.join(out, f"warp_{name}.gif")
    anim.save(gif, writer=animation.PillowWriter(fps=12), dpi=70)
    plt.close(fig)
    print(f"{name}: rows={X.shape[0]} cols={X.shape[1]} lat_scale={lat:.3f} -> {fn}, {gif}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="*", default=["office", "corridor", "maze"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cases = {
        "office": (office(), 1.0 + 1.5j, 11.0 + 4.0j),
        "corridor": (corridor_map(), 0.9 + 6.5j, 10.6 + 1.5j),
        "maze": (maze_map(np.random.default_rng(3)), 0.55 + 0.55j, 11.45 + 7.45j),
    }
    for n in args.maps:
        render(n, *cases[n], OUT)


if __name__ == "__main__":
    main()
