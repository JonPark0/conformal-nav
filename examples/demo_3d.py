"""3D prototype: streamline planner vs voxel A* (26-connected + line of sight).

    python -m examples.demo_3d     # -> out/3d/*.png, summary.md
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from conformal_nav.space3d import (Box, Planner3D, Scene, Sphere, path_length, resample, turning,
                                   voxel_astar)

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "3d")
ROOM = Box(np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 4.0]), room=True)
CLR = 0.2          # robot radius (drone)


def random_scene(rng, n_spheres=7, n_pillars=4):
    obs = []
    while len(obs) < n_spheres:
        c = rng.uniform([1.5, 1.5, 0.8], [8.5, 8.5, 3.2])
        r = rng.uniform(0.4, 0.9)
        if all(np.linalg.norm(c - o.c) > r + o.r + 0.6 for o in obs if isinstance(o, Sphere)):
            obs.append(Sphere(c, r))
    for _ in range(n_pillars):
        xy = rng.uniform(1.5, 8.0, 2)
        w = rng.uniform(0.4, 1.0, 2)
        obs.append(Box(np.array([xy[0], xy[1], 0.0]), np.array([xy[0] + w[0], xy[1] + w[1], 3.2])))
    return Scene(obs, ROOM)


def sample_queries(scene, rng, k):
    out = []
    while len(out) < k:
        A = rng.uniform([0.5, 0.5, 0.5], [9.5, 9.5, 3.5])
        B = rng.uniform([0.5, 0.5, 0.5], [9.5, 9.5, 3.5])
        if np.linalg.norm(A - B) > 6 and scene.sdf(A) > CLR + 0.1 and scene.sdf(B) > CLR + 0.1:
            n = int(np.linalg.norm(B - A) / 0.02)
            if scene.sdf(A + (B - A) * np.linspace(0, 1, n)[:, None]).min() < CLR:
                out.append((A, B))           # only queries where the straight line is blocked
    return out


def metrics(p, scene):
    r = resample(p, 0.05)
    k = turning(r) / 0.05
    return dict(length=path_length(p), clear=float(scene.sdf(r).min()),
                kmax=float(k.max()) if len(k) else 0.0)


def draw_scene(ax, scene):
    u, v = np.mgrid[0:2 * np.pi:16j, 0:np.pi:9j]
    for o in scene.obstacles:
        if isinstance(o, Sphere):
            ax.plot_surface(o.c[0] + o.r * np.cos(u) * np.sin(v), o.c[1] + o.r * np.sin(u) * np.sin(v),
                            o.c[2] + o.r * np.cos(v), color="0.6", alpha=0.35, linewidth=0)
        else:
            lo, hi = o.lo, o.hi
            for z in (lo[2], hi[2]):
                ax.plot([lo[0], hi[0], hi[0], lo[0], lo[0]], [lo[1], lo[1], hi[1], hi[1], lo[1]],
                        [z] * 5, color="0.4", lw=0.8)
            for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])):
                ax.plot([x, x], [y, y], [lo[2], hi[2]], color="0.4", lw=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=4)
    ap.add_argument("--queries", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows, example = [], None
    for si in range(args.scenes):
        scene = random_scene(rng)
        planner = Planner3D(scene, clearance=CLR, shorten=CLR + 0.1, sphere_subdiv=2, panel_size=0.4)
        for A, B in sample_queries(scene, rng, args.queries):
            t = time.perf_counter()
            cands, fld = planner.plan(A, B)
            t_s = time.perf_counter() - t
            best = cands[0]
            t = time.perf_counter()
            vp = voxel_astar(scene, A, B, res=0.1, clearance=CLR)
            t_v = time.perf_counter() - t
            straight = np.linalg.norm(B - A)
            row = dict(scene=si, straight=straight, s_ok=best.ok, v_ok=vp is not None, t_s=t_s, t_v=t_v,
                       n_valid=sum(c.ok for c in cands), n=len(cands))
            if best.ok:
                row.update({"short_" + k: v for k, v in metrics(best.path, scene).items()})
                row.update({"stream_" + k: v for k, v in metrics(
                    best.stream if best.stream is not None else best.path, scene).items()})
            if vp is not None:
                row.update({"vox_" + k: v for k, v in metrics(vp, scene).items()})
            rows.append(row)
            print(f"scene {si}: stream {best.ok} {t_s:.2f}s ({row['n_valid']}/{row['n']} exits valid)  "
                  f"voxel {vp is not None} {t_v:.2f}s", flush=True)
            if example is None and best.ok and vp is not None:
                example = (scene, A, B, cands, fld, vp)

    both = [r for r in rows if r["s_ok"] and r["v_ok"]]
    med = lambda k: np.median([r[k] for r in both])  # noqa: E731
    lines = [f"Queries: {len(rows)} (straight line blocked), solved by both: {len(both)}; "
             f"robot radius {CLR} m", "",
             "| method | success | length / straight | min clear [m] | max kappa [1/m] | time [s] |",
             "|---|---|---|---|---|---|"]
    for name, pre, ok, tk in [("voxel A* (0.1 m, 26-conn) + line of sight", "vox_", "v_ok", "t_v"),
                              ("streamline (exit direction search)", "stream_", "s_ok", "t_s"),
                              ("streamline + tightening (c = 0.3 m)", "short_", "s_ok", "t_s")]:
        ratio = np.median([r[pre + "length"] / r["straight"] for r in both])
        lines.append(f"| {name} | {np.mean([r[ok] for r in rows]) * 100:.0f}% | {ratio:.3f} | "
                     f"{med(pre + 'clear'):.3f} | {med(pre + 'kmax'):.1f} | "
                     f"{np.median([r[tk] for r in rows]):.2f} |")
    lines += ["", f"Valid exit directions per query (median): "
              f"{np.median([r['n_valid'] / r['n'] for r in rows]) * 100:.0f}% of those traced"]
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(summary + "\n")

    scene, A, B, cands, fld, vp = example
    best = cands[0]
    # 1. paths
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    draw_scene(ax, scene)
    for c in cands[1:40:3]:
        if c.ok:
            ax.plot(*c.path.T, color="C0", lw=0.6, alpha=0.4)
    ax.plot(*vp.T, color="C2", lw=2, label="voxel A* + LOS")
    if best.stream is not None:
        ax.plot(*best.stream.T, color="C0", lw=2.2, label="streamline (best exit)")
    ax.plot(*best.path.T, color="C3", lw=2.5, label="streamline + tightening")
    ax.plot(*[[A[k], B[k]] for k in range(3)], "k--", lw=1, label="A-B line")
    ax.scatter(*A, color="g", s=60); ax.scatter(*B, color="r", marker="*", s=120)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_zlim(0, 4); ax.set_box_aspect((10, 10, 4))
    ax.view_init(elev=28, azim=-60); ax.legend(loc="upper left", fontsize=8)
    ax.set_title("3D: streamlines from A (thin: other valid exit directions)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "paths_3d.png"), dpi=110); plt.close(fig)
    # 2. exit-direction map: the 3D counterpart of the complex warp kappa
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection="polar"))
    th = np.array([c.theta for c in cands]); ph = np.array([c.phi for c in cands])
    ok = np.array([c.ok for c in cands]); cost = np.array([c.cost for c in cands])
    ax.scatter(ph[~ok], np.degrees(th[~ok]), c="0.75", s=14, label="hits / no clearance")
    sc = ax.scatter(ph[ok], np.degrees(th[ok]), c=cost[ok] / np.linalg.norm(B - A), cmap="viridis_r", s=22)
    ax.scatter([best.phi], [np.degrees(best.theta)], marker="*", c="r", s=200, label="best")
    fig.colorbar(sc, ax=ax, shrink=0.7, label="cost / |AB|")
    ax.set_title("exit direction at A: azimuth phi (which way)\n"
                 "radius theta [deg] from the A-B axis (how much)")
    ax.legend(loc="lower left", fontsize=8, bbox_to_anchor=(-0.1, -0.12))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exit_map.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
