"""Speed profile + map importance, and a toy mapping run that spends a fixed
scan budget along the path in three ways.

    python -m examples.slam_focus            # -> out/focus/*.png, summary.md

1. Plan with the speed limits (PanelPlanner(speed=Limits())): cost = travel time.
2. Speed profile along the path, shown on the map and on the unrolled strip
   with time on the horizontal axis (slow parts are stretched).
3. Importance of the obstacle surfaces (conformal_nav.focus).
4. Toy SLAM: N lidar scans from noisy poses (log-odds occupancy mapping), placed
   uniformly in distance / uniformly in time (constant scan rate) / by the
   importance. Error of the clearance the planner relies on, at the samples
   where clearance limits the speed.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy import ndimage

from conformal_nav.focus import (importance, keyframe_spacing, path_importance,
                                 place_keyframes, proximity, steering)
from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner
from conformal_nav.relview import unroll
from conformal_nav.speed import Limits, grid_clearance, speed_profile
from examples.benchmark import RES, ROBOT_R, corridor_map, maze_map
from examples.demo_grid import office

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "focus")
LIM = Limits()

SCENES = {
    "office": (office, 1 + 1j, 11 + 7j),
    "corridor": (corridor_map, 0.6 + 4j, 11.4 + 4j),
    "maze": (lambda: maze_map(np.random.default_rng(3)), 0.5 + 0.5j, 11.5 + 7.5j),
}


# ------------------------------------------------------------------ toy SLAM
FOV = np.deg2rad(120)     # forward-looking depth sensor
R_MAX = 3.0
SPACING = 0.8             # mean scan spacing (m): a sparse budget


def scan(occ, pose, n_beams=120, r_max=R_MAX, sigma_r=0.02, rng=None):
    """Ranges of a forward 2-D depth sensor at the true pose (x + iy, heading)."""
    z, th = pose
    ang = th + np.linspace(-FOV / 2, FOV / 2, n_beams)
    step = RES / 2
    t = np.arange(step, r_max, step)
    P = z + t[None, :] * np.exp(1j * ang)[:, None]
    i = np.clip((P.imag / RES).astype(int), 0, occ.shape[0] - 1)
    j = np.clip((P.real / RES).astype(int), 0, occ.shape[1] - 1)
    hit = occ[i, j]
    first = np.where(hit.any(1), hit.argmax(1), len(t))
    r = np.where(first < len(t), t[np.minimum(first, len(t) - 1)], np.inf)
    if rng is not None:
        r = r + rng.normal(0, sigma_r, len(r))
    return ang - th, r


def integrate(L, pose, ang, r, r_max=R_MAX, l_occ=0.85, l_free=-0.4):
    z, th = pose
    step = RES / 2
    H, W = L.shape
    for a, rr in zip(ang, r):
        e = np.exp(1j * (th + a))
        rf = min(rr, r_max)
        t = np.arange(0, rf - RES / 2, step)
        P = z + t * e
        i = (P.imag / RES).astype(int); j = (P.real / RES).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < H) & (j < W)
        cells = np.unique(i[ok] * W + j[ok])
        L.flat[cells] += l_free
        if np.isfinite(rr) and rr < r_max:
            q = z + rr * e
            ii, jj = int(q.imag / RES), int(q.real / RES)
            if 0 <= ii < H and 0 <= jj < W:
                L[ii, jj] += l_occ - l_free * (ii * W + jj in cells)
    np.clip(L, -6, 6, out=L)


def run_mapping(occ, poses, rng, sigma_xy=0.06, sigma_th=0.02):
    L = np.zeros(occ.shape)
    for z, th in poses:
        ang, r = scan(occ, (z, th), rng=rng)
        est = (z + complex(*rng.normal(0, sigma_xy, 2)), th + rng.normal(0, sigma_th))
        integrate(L, est, ang, r)
    return L > 0


def poses_at(points, s, s_k):
    z = np.interp(s_k, s, points.real) + 1j * np.interp(s_k, s, points.imag)
    d = np.gradient(points)
    th = np.interp(s_k, s, np.unwrap(np.angle(d)))
    return list(zip(z, th))


# ------------------------------------------------------------------ figure
def render(name, make, A, B, seeds=6):
    occ = make()
    gm = GridMap(occ, RES, robot_radius=ROBOT_R)
    pl = PanelPlanner(gmap=gm, speed=LIM)
    cands, fld, rel = pl.plan(A, B)
    c = cands[0]
    base = PanelPlanner(gmap=gm).plan(A, B)[0][0]
    gc = grid_clearance(gm)
    pr = speed_profile(c.path, gc, LIM)
    pr_base = speed_profile(base.path, gc, LIM)
    st = steering(fld, c)
    imp = importance(occ, RES, 0j, pr, LIM, bodies=fld.bodies, hole_idx=fld.hole_idx, steer=st)
    w = path_importance(imp, RES, 0j, pr.points)
    prox = proximity(pr, LIM)

    # --- toy SLAM, same number of scans for each placement
    s, pts = pr.s, pr.points
    N = int(np.ceil(s[-1] / SPACING))
    place = {
        "uniform distance": np.linspace(0, s[-1], N),
        "uniform time": np.interp(np.linspace(0, pr.t[-1], N), pr.t, s),
        "importance": place_keyframes(s, keyframe_spacing(w), count=N),
    }
    true_d = np.maximum(ndimage.distance_transform_edt(~occ) * RES, 0)
    crit = prox > 0.3
    if crit.sum() < 5:
        crit = prox >= np.quantile(prox, 0.8)
    res_err = {}
    for k, sk in place.items():
        errs = []
        for sd in range(seeds):
            rng = np.random.default_rng(100 + sd)
            est = run_mapping(occ, poses_at(pts, s, sk), rng)
            est_d = ndimage.distance_transform_edt(~est) * RES
            q = pts[crit]
            i = np.clip((q.imag / RES).astype(int), 0, occ.shape[0] - 1)
            j = np.clip((q.real / RES).astype(int), 0, occ.shape[1] - 1)
            errs.append(np.abs(est_d[i, j] - true_d[i, j]))
        e = np.concatenate(errs)
        res_err[k] = (float(np.mean(e)), float(np.quantile(e, 0.95)), sk)

    # --- figure
    Wm, Hm = occ.shape[1] * RES, occ.shape[0] * RES
    fig = plt.figure(figsize=(14, 10.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[Hm / Wm * 7, 1.3, 1.6], hspace=0.45, wspace=0.3)
    a1 = fig.add_subplot(gs[0, 0])
    a1.imshow(np.where(occ, 0.2, 1.0), cmap="gray", origin="lower", extent=(0, Wm, 0, Hm), vmin=0, vmax=1)
    a1.plot(base.path.real, base.path.imag, color="0.5", ls="--", lw=1.2,
            label=f"length cost: {base.length:.1f} m, {pr_base.time:.1f} s")
    sc = a1.scatter(pts.real, pts.imag, c=pr.v, s=5, cmap="viridis", vmin=0, vmax=LIM.v_max,
                    label=f"time cost: {c.length:.1f} m, {pr.time:.1f} s")
    a1.plot(A.real, A.imag, "go", ms=7); a1.plot(B.real, B.imag, "r*", ms=11)
    fig.colorbar(sc, ax=a1, fraction=0.03, label="v [m/s]")
    a1.legend(loc="upper left", fontsize=8)
    a1.set_title(f"[{name}] speed profile (v_max {LIM.v_max}, a_brake {LIM.a_brake}, a_lat {LIM.a_lat})")
    a1.set_xlim(0, Wm); a1.set_ylim(0, Hm)

    a2 = fig.add_subplot(gs[0, 1])
    a2.imshow(np.where(occ, 0.2, 1.0), cmap="gray", origin="lower", extent=(0, Wm, 0, Hm), vmin=0, vmax=1)
    im = a2.imshow(np.ma.masked_where(imp <= 0.02, imp), cmap="inferno_r", origin="lower",
                   extent=(0, Wm, 0, Hm), vmin=0, vmax=1)
    a2.plot(pts.real, pts.imag, "c", lw=1)
    sk = res_err["importance"][2]
    kz = np.interp(sk, s, pts.real) + 1j * np.interp(sk, s, pts.imag)
    a2.plot(kz.real, kz.imag, "b.", ms=4, label=f"{N} scans placed by importance")
    a2.legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=a2, fraction=0.03, label="importance")
    a2.set_title("map importance (proximity + steering)")
    a2.set_xlim(0, Wm); a2.set_ylim(0, Hm)

    # strip unrolled with time on the horizontal axis
    a3 = fig.add_subplot(gs[1, :])
    ss, n, X, _ = unroll(c.path, 1.0, RES / 2)
    T = np.interp(ss, pr.s, pr.t)
    i = np.clip((X.imag / RES).astype(int), 0, occ.shape[0] - 1)
    j = np.clip((X.real / RES).astype(int), 0, occ.shape[1] - 1)
    a3.pcolormesh(T, n, np.where(occ[i, j], 0.2, 1.0), cmap="gray", vmin=0, vmax=1, shading="nearest")
    # the path line, coloured by how much it is stretched in time (v_max / v),
    # with distance ticks every 0.5 m (labels every 2 m): sparse ticks = slow
    # (stretched), dense ticks = fast (compressed)
    stretch = np.clip(LIM.v_max / np.maximum(pr.v, 1e-6), 1, 4)
    seg = np.stack([np.c_[pr.t[:-1], np.zeros(len(pr.t) - 1)], np.c_[pr.t[1:], np.zeros(len(pr.t) - 1)]], 1)
    lc = LineCollection(seg, cmap="plasma_r", norm=plt.Normalize(1, 4), linewidths=3)
    lc.set_array(0.5 * (stretch[1:] + stretch[:-1]))
    a3.add_collection(lc)
    for d in np.arange(0, pr.s[-1] + 1e-9, 0.5):
        major = abs(d / 2 - round(d / 2)) < 1e-9
        td = np.interp(d, pr.s, pr.t)
        h = 0.28 if major else 0.14
        a3.plot([td, td], [-h, h], color="k", lw=1.2 if major else 0.7)
        if major and d > 0:
            a3.text(td, h + 0.04, f"{d:g} m", ha="center", va="bottom", fontsize=7)
    cb = fig.colorbar(lc, ax=a3, fraction=0.02, pad=0.01)
    cb.set_label("stretch v_max/v", fontsize=8)
    a3.set_xlim(0, pr.t[-1]); a3.set_ylabel("n [m]")
    a3.set_title("surroundings unrolled along the path, horizontal axis = time [s]; "
                 "ticks every 0.5 m of path: sparse = slow (stretched), dense = fast")

    a4 = fig.add_subplot(gs[2, :])
    a4.plot(pr.s, pr.v, "k", lw=1.5, label="v(s)")
    a4.plot(pr.s, np.minimum(pr.v_clear, LIM.v_max), "C0", lw=0.8, alpha=0.8, label="clearance limit")
    a4.plot(pr.s, np.minimum(pr.v_curv, LIM.v_max), "C1", lw=0.8, alpha=0.8, label="bend limit")
    a4.fill_between(pr.s, 0, w * LIM.v_max, color="C3", alpha=0.15, label="path importance (scaled)")
    a4.set_xlim(0, pr.s[-1]); a4.set_ylim(0, LIM.v_max * 1.08)
    a4.set_xlabel("s [m]"); a4.set_ylabel("v [m/s]")
    a4.legend(loc="lower right", fontsize=8, ncol=4)
    txt = "   ".join(f"{k}: {m * 100:.1f} cm (p95 {q * 100:.1f})" for k, (m, q, _) in res_err.items())
    a4.set_title(f"toy SLAM, {N} scans each - clearance error at slow samples: {txt}", fontsize=9)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"focus_{name}.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    return dict(name=name, L=c.length, T=pr.time, Lb=base.length, Tb=pr_base.time, N=N,
                err={k: v[:2] for k, v in res_err.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--scenes", nargs="*", default=list(SCENES))
    a = ap.parse_args()
    rows = [render(k, *SCENES[k], seeds=a.seeds) for k in a.scenes]
    lines = ["| map | length cost: L / T | time cost: L / T | scans | clearance error at slow samples [cm]: "
             "uniform distance / uniform time / importance |", "|---|---|---|---|---|"]
    for r in rows:
        e = r["err"]
        lines.append(f"| {r['name']} | {r['Lb']:.1f} m / {r['Tb']:.1f} s | {r['L']:.1f} m / {r['T']:.1f} s | "
                     f"{r['N']} | " + " / ".join(f"{e[k][0] * 100:.1f}" for k in
                                                ("uniform distance", "uniform time", "importance")) + " |")
    s = "\n".join(lines)
    print(s)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
