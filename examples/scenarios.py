"""Scenario ladder: one property per map, fixed start / goal, an optimal reference.

    python -m examples.scenarios             # -> out/scenarios/*.png, summary.md

| id | map | property shown |
|----|-----|----------------|
| S0 | empty room | free space gives the straight line A-B exactly |
| S1 | one disk on the line | Gamma sign = side (both classes), mirror symmetry |
| S2 | U-trap open toward A | harmonic field has no local minimum (APF gets stuck) |
| S3 | wall with a narrow gap and a wide opening | length vs clearance vs travel time |
| S4 | 12 pillars along the line | homotopy class without 2^k enumeration |
| S5 | hallway with offices and doors | realistic indoor layout |
| S6 | maze | many turns, narrow corridors |

(S7, moving obstacles: examples/live_demo.py, docs/live.md.)

Every path is measured the same way: length / optimal (Euclidean shortest path
on the inflated map, conformal_nav.reference.VisibilityGraph), minimum clearance
to the raw (not inflated) obstacles, maximum curvature, travel time under the
same speed limits (conformal_nav.speed), planning time.
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from conformal_nav.baselines import astar, metrics, smooth, theta_star
from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner
from conformal_nav.reference import VisibilityGraph, apf
from conformal_nav.speed import Limits, grid_clearance, speed_profile
from examples.benchmark import RES, ROBOT_R, corridor_map, maze_map
from examples.homotopy_scaling import forest

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "scenarios")
LIM = Limits()
W_M, H_M = 12.0, 8.0


# ------------------------------------------------------------------ maps
def room(W=W_M, H=H_M):
    h, w = int(round(H / RES)), int(round(W / RES))
    occ = np.zeros((h, w), bool)
    occ[:2, :] = occ[-2:, :] = occ[:, :2] = occ[:, -2:] = True
    yy, xx = (np.mgrid[0:h, 0:w] + 0.5) * RES
    return occ, xx, yy


def s0():
    occ, _, _ = room()
    return occ, 1 + 4j, 11 + 4j


def s1():
    occ, xx, yy = room()
    occ |= np.hypot(xx - 6, yy - 4) < 1.0
    return occ, 1 + 4j, 11 + 4j


def s2():
    occ, xx, yy = room()
    t = 0.1
    occ |= (abs(xx - 7.5) <= t) & (yy >= 2.4) & (yy <= 5.6)          # back of the U
    for y in (2.4, 5.6):                                              # arms, open toward A
        occ |= (abs(yy - y) <= t) & (xx >= 5.0) & (xx <= 7.5)
    return occ, 1 + 4j, 11 + 4j


def s3():
    occ, xx, yy = room()
    wall = abs(xx - 6) <= 0.1
    gap = abs(yy - 4) <= 0.2                                          # 0.4 m gap (0.1 m after inflation)
    wide = yy >= 6.4                                                  # 1.6 m opening at the top
    occ |= wall & ~gap & ~wide
    return occ, 1 + 4j, 11 + 4j


def s4():
    occ, A, B = forest(12, np.random.default_rng(1200))
    return occ, A, B


def s5():
    return corridor_map(), 1.2 + 1.5j, 10.8 + 6.5j


def s6():
    return maze_map(np.random.default_rng(3)), 0.5 + 0.5j, 11.5 + 7.5j


SCENARIOS = {
    "S0": ("empty room", "straight line exactly", s0),
    "S1": ("one disk on the A-B line", "Gamma sign = side; mirror symmetry", s1),
    "S2": ("U-trap open toward A", "no local minimum (APF stuck)", s2),
    "S3": ("0.4 m gap vs 1.6 m opening", "length vs clearance vs travel time", s3),
    "S4": ("12 pillars along the line", "homotopy class in O(k) candidates", s4),
    "S5": ("hallway, offices, doors", "realistic indoor layout", s5),
    "S6": ("maze", "many turns, narrow corridors", s6),
}

METHODS = ["optimal", "theta_star", "astar_smooth", "navfn_smooth", "apf",
           "panel", "panel_short", "panel_time"]
STYLE = {   # colour, width, style, label
    "optimal": ("k", 1.2, "--", "optimal (visibility graph)"),
    "theta_star": ("tab:purple", 1.0, "-", "Theta*"),
    "astar_smooth": ("tab:green", 1.0, "-", "A* + smoother"),
    "navfn_smooth": ("tab:olive", 1.0, "-", "NavFn-like + smoother"),
    "apf": ("tab:red", 1.2, "-", "potential field (APF)"),
    "panel": ("tab:blue", 2.6, "-", "conformal (streamline)"),
    "panel_short": ("tab:cyan", 1.6, "-", "conformal + tighten 0.2 m"),
    "panel_time": ("tab:orange", 1.6, "-", "conformal, time cost"),
}


def run(name, gm, vg, A, B):
    t = time.perf_counter()
    ok = True
    extra = {}
    if name == "optimal":
        p = vg.query(A, B)
    elif name == "theta_star":
        p = theta_star(gm, A, B)
    elif name == "astar_smooth":
        p = smooth(astar(gm, A, B), gm)
    elif name == "navfn_smooth":
        p = smooth(astar(gm, A, B, cost_weight=3.0, decay=4.0), gm)
    elif name == "apf":
        p, ok = apf(gm, A, B)
    else:
        kw = {"panel": {}, "panel_short": {"shorten": 0.2}, "panel_time": {"speed": LIM}}[name]
        pl = PanelPlanner(gmap=gm, **kw)
        cands, fld, rel = pl.plan(A, B)
        p = cands[0].path if cands[0].ok else None
        extra = dict(cands=cands, fld=fld, mode=getattr(pl, "last_mode", None),
                     n_cands=len(cands))
    dt = time.perf_counter() - t
    return p, (ok and p is not None), dt, extra


def evaluate(key):
    title, prop, make = SCENARIOS[key]
    occ, A, B = make()
    gm = GridMap(occ, RES, robot_radius=ROBOT_R)
    raw_dist = ndimage.distance_transform_edt(~occ) * RES
    gc = grid_clearance(gm)
    vg = VisibilityGraph(gm, A)
    res = {}
    for m in METHODS:
        p, ok, dt, extra = run(m, gm, vg, A, B)
        r = dict(path=p, ok=ok, time=dt, **extra)
        if p is not None and ok:
            r.update(metrics(p, raw_dist, gm))
            r["travel"] = speed_profile(p, gc, LIM).time if m != "optimal" else np.nan
        res[m] = r
    L_opt = res["optimal"]["length"]
    for r in res.values():
        if r["ok"]:
            r["ratio"] = r["length"] / L_opt
    return dict(key=key, title=title, prop=prop, occ=occ, A=A, B=B, gm=gm, res=res)


# ------------------------------------------------------------------ figures
def draw_map(ax, sc, methods=METHODS, legend=True, title=True):
    occ = sc["occ"]
    Wm, Hm = occ.shape[1] * RES, occ.shape[0] * RES
    ax.imshow(np.where(occ, 0.25, 1.0), cmap="gray", origin="lower", vmin=0, vmax=1,
              extent=(0, Wm, 0, Hm))
    infl = sc["gm"].occ & ~occ
    ax.imshow(np.ma.masked_where(~infl, infl), cmap="Greys", origin="lower", alpha=0.25,
              extent=(0, Wm, 0, Hm), vmin=0, vmax=2)
    for m in methods:
        r = sc["res"][m]
        if r["path"] is None:
            continue
        c, w, ls, lab = STYLE[m]
        if not r["ok"]:
            lab += " - stuck"
        ax.plot(r["path"].real, r["path"].imag, color=c, lw=w, ls=ls, label=lab, zorder=3 if m == "panel" else 2)
        if m == "apf" and not r["ok"]:
            ax.plot(r["path"][-1].real, r["path"][-1].imag, "x", color=c, ms=9, mew=2)
    A, B = sc["A"], sc["B"]
    ax.plot(A.real, A.imag, "o", color="tab:green", ms=8, zorder=4)
    ax.plot(B.real, B.imag, "*", color="tab:red", ms=13, zorder=4)
    ax.set_xlim(0, Wm); ax.set_ylim(0, Hm); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(f"{sc['key']}  {sc['title']}\n{sc['prop']}", fontsize=9)
    if legend:
        ax.legend(loc="upper left", fontsize=7, framealpha=0.9)


def figure_one(sc):
    fig, ax = plt.subplots(figsize=(8, 8 * sc["occ"].shape[0] / sc["occ"].shape[1] + 0.6))
    draw_map(ax, sc)
    if sc["key"] == "S1":                      # both homotopy classes
        cands = sc["res"]["panel"]["cands"]
        seen = set()
        for c in cands:
            if c.ok and c.signs not in seen:
                seen.add(c.signs)
                ax.plot(c.path.real, c.path.imag, color="tab:blue", lw=1.2, ls=":",
                        label=f"Gamma {'+' if c.signs[0] > 0 else '-'} class")
        ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{sc['key']}.png"), dpi=110)
    plt.close(fig)


def figure_ladder(scs):
    n = len(scs)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.0 * rows + 0.6))
    show = ["optimal", "apf", "panel"]
    for ax, sc in zip(axes.ravel(), scs):
        draw_map(ax, sc, methods=show, legend=False)
        r = sc["res"]["panel"]
        if r["ok"]:
            ax.text(0.99, 0.02, f"L/opt {r['ratio']:.3f}", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=8, bbox=dict(fc="w", ec="none", alpha=0.8))
    for ax in axes.ravel()[n:]:
        ax.axis("off")
        h = [plt.Line2D([], [], color=STYLE[m][0], lw=STYLE[m][1], ls=STYLE[m][2]) for m in show]
        ax.legend(h, [STYLE[m][3] for m in show], loc="center", fontsize=10, frameon=False)
    fig.suptitle("scenario ladder: one property per map (blue: this planner)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ladder.png"), dpi=110)
    plt.close(fig)


def summary(scs):
    lines = ["| scenario | method | ok | length / optimal | min clear [m] | max kappa [1/m] | "
             "travel [s] | plan [s] |", "|---|---|---|---|---|---|---|---|"]
    for sc in scs:
        for m in METHODS:
            r = sc["res"][m]
            lab = STYLE[m][3]
            if not r["ok"]:
                lines.append(f"| {sc['key']} | {lab} | no | - | - | - | - | {r['time']:.2f} |")
                continue
            k = "-" if m == "optimal" else f"{r['max_kappa']:.1f}"
            tr = "-" if m == "optimal" else f"{r['travel']:.1f}"
            lines.append(f"| {sc['key']} | {lab} | yes | {r['ratio']:.3f} | {r['min_clear']:.2f} | "
                         f"{k} | {tr} | {r['time']:.2f} |")
    # S1 symmetry and S4 search size
    extra = []
    for sc in scs:
        if sc["key"] == "S1":
            r = sc["res"]["panel"]
            g = r["cands"][0].gammas
            paths, done = r["fld"].trace(np.array([g, -g]))
            if all(done):
                p, q = _arc(paths[0], 400), _arc(paths[1], 400)
                y0 = sc["A"].imag
                mirror = q.real + 1j * (2 * y0 - q.imag)
                extra.append(f"S1: Gamma = {g[0]:+.2f} and {-g[0]:+.2f} pass on opposite sides; "
                             f"mirror asymmetry max {np.max(np.abs(p - mirror)) * 1000:.1f} mm "
                             f"(the map is symmetric up to its 5 cm cells)")
        if sc["key"] == "S4":
            r = sc["res"]["panel"]
            extra.append(f"S4: homotopy mode '{r['mode']}', {r['n_cands']} candidates traced "
                         f"(2^12 = 4096 sign patterns)")
    return "\n".join(lines + [""] + [f"- {e}" for e in extra])


def _arc(p, n):
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(p)))])
    u = np.linspace(0, s[-1], n)
    return np.interp(u, s, p.real) + 1j * np.interp(u, s, p.imag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(SCENARIOS))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    scs = []
    for k in a.only:
        t = time.time()
        sc = evaluate(k)
        scs.append(sc)
        figure_one(sc)
        print(f"{k} done in {time.time() - t:.1f} s", flush=True)
    figure_ladder(scs)
    s = summary(scs)
    print(s)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
