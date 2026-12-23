"""Loop-homotopy map of the office: holes, cuts, path classes and the cut field.

python3 -m examples.homotopy_map  ->  out/homotopy_map.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from conformal_nav.grid import GridMap
from conformal_nav.homotopy_map import HomotopyMap
from conformal_nav.panel import PanelPlanner
from examples import style
from examples.demo_grid import RES, office


def fmt(word):
    return "e" if not word else " ".join(f"{'+' if w > 0 else '-'}{abs(w)}" for w in word)


def main(out="out"):
    style.apply()
    gm = GridMap(office(), RES, robot_radius=0.15)
    A, B = 1.0 + 1.5j, 11.0 + 4.0j
    hm = HomotopyMap(gm, A)
    print(f"holes: {len(hm.holes)}  centers: {np.round(hm.c, 2)}")

    reps = hm.representatives(A, B, k=6)
    print(f"{len(reps)} shortest homology classes (lifted-grid Dijkstra):")
    for w, p, L in reps:
        print(f"  word {fmt(w):10s} homology {hm.homology(p)}  length {L:5.2f}")

    cands, _, _ = PanelPlanner(gmap=gm, homotopy="enumerate").plan(A, B, refine=False)
    ok = [c for c in cands if c.ok]
    groups = hm.classes([c.path for c in ok])
    print(f"sign enumeration: {len(ok)} valid sign patterns -> {len(groups)} class(es) "
          f"{[fmt(w) for w in groups]}")

    P = PanelPlanner(gmap=gm, homotopy="map", classes=6)
    P.homotopy_map(A)
    P.plan(A, B)
    streams = P.last_classes
    print(f'homotopy="map": {len(streams)} classes')
    for c in streams:
        print(f"  word {fmt(c.word):10s} length {c.length:5.2f}  clearance {c.clearance:.2f}")

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    ax = axs[0]
    style.occupancy(ax, gm.occ, gm.res)
    for (s, e), h in zip(hm.cut_segments(), hm.holes):
        ax.plot([s.real, e.real], [s.imag, e.imag], "--", color="0.45", lw=1)
        ax.plot(s.real, s.imag, "kx", ms=7)
        ax.annotate(str(h.label), (s.real, s.imag), xytext=(-12, 6),
                    textcoords="offset points", weight="bold")
    colors = [style.PATH] + list(plt.cm.tab10(np.arange(len(streams)) + 1))
    for c, col in zip(streams, colors):
        ax.plot(c.path.real, c.path.imag, color=col, lw=2.6 if c is streams[0] else 1.4,
                label=f"[{fmt(c.word)}]  {c.length:.1f} m")
    ax.set_xlim(0, gm.W * gm.res); ax.set_ylim(0, gm.H * gm.res)
    style.endpoints(ax, A, B)
    ax.set_title("holes (x), cuts (dashed), one streamline per homotopy class")
    ax.legend(loc="upper left", fontsize=8, title="crossing word", title_fontsize=8)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])

    ax = axs[1]
    F = hm.field_grid()
    arg = F.imag.sum(axis=-1) / (2 * np.pi)   # NaN outside the free component
    ext = (0, gm.W * gm.res, 0, gm.H * gm.res)
    im = ax.imshow(arg, origin="lower", extent=ext, cmap="viridis")
    ax.imshow(np.where(hm.free, np.nan, style.OBST), origin="lower", extent=ext,
              cmap="gray", vmin=0, vmax=1)
    for s_, e_ in hm.cut_segments():
        ax.plot([s_.real, e_.real], [s_.imag, e_.imag], "--", color="w", lw=0.8)
    ax.set_xlim(0, gm.W * gm.res); ax.set_ylim(0, gm.H * gm.res)
    ax.set_title("sum_k arg(z - c_k) / 2 pi on the cut region: jumps by 1 across each cut")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.03, label="turns")
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    fig.savefig(f"{out}/homotopy_map.png", dpi=110)
    print(f"saved {out}/homotopy_map.png")


if __name__ == "__main__":
    main()
