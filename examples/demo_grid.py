"""Grid planner demo on an indoor-like map (walls, U-trap, furniture)."""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from conformal_nav.grid import GridMap, Planner

OUT = os.path.join(os.path.dirname(__file__), "..", "out")
os.makedirs(OUT, exist_ok=True)
RES = 0.05


def office(H=160, W=240):
    occ = np.zeros((H, W), bool)
    occ[:2, :] = occ[-2:, :] = occ[:, :2] = occ[:, -2:] = True
    yy, xx = (np.mgrid[0:H, 0:W] + 0.5) * RES

    def rect(x0, y0, x1, y1):
        nonlocal occ
        occ |= (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)

    rect(4.0, 0, 4.2, 3.0)                 # wall from bottom (part of border)
    rect(8.0, 5.0, 8.2, 8.0)               # wall from top
    rect(5.4, 3.0, 5.6, 5.4)               # U-trap (opens toward A)
    rect(5.4, 3.0, 6.8, 3.2)
    rect(5.4, 5.2, 6.8, 5.4)
    occ |= (xx - 2.2) ** 2 + (yy - 4.6) ** 2 <= 0.5 ** 2   # round table
    rect(9.5, 2.0, 10.3, 2.6)              # desk
    occ |= ((xx - 10.0) ** 2 / 0.6 ** 2 + (yy - 5.0) ** 2 / 0.3 ** 2) <= 1  # sofa
    return occ


def main():
    m = GridMap(office(), RES, robot_radius=0.15)
    A, B = 1.0 + 1.5j, 11.0 + 4.0j
    p = Planner(m)
    t = time.time(); cands, fld, rel = p.plan(A, B); dt = time.time() - t
    ok = [c for c in cands if c.ok]
    best = ok[0]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ext = (m.origin.real, m.origin.real + m.W * RES, m.origin.imag, m.origin.imag + m.H * RES)
    a1.imshow(m.occ, origin="lower", extent=ext, cmap="Greys", alpha=0.85)
    V = fld.velocity_grid(best.gammas)
    yy, xx = (np.mgrid[0:m.H, 0:m.W] + 0.5) * RES
    a1.streamplot(xx, yy, V.real, V.imag, color="#bbbbbb", density=1.5, linewidth=0.5, arrowsize=0.5)
    seen = set()
    for c in ok:
        if c.signs in seen:
            continue
        seen.add(c.signs)
        a1.plot(c.path.real, c.path.imag, lw=1, alpha=0.6)
    a1.plot(best.path.real, best.path.imag, "b", lw=3, label="best")
    a1.plot([A.real, B.real], [A.imag, B.imag], "k--", lw=0.8, label="A-B line")
    a1.plot(A.real, A.imag, "go", ms=10); a1.plot(B.real, B.imag, "r*", ms=15)
    a1.set_title(f"grid planner: {len(seen)} homotopy classes feasible, "
                 f"best len {best.length:.2f} m, plan {dt:.2f}s")
    a1.legend(loc="upper left", fontsize=8); a1.set_aspect("equal")

    phi, psi = fld.w_plane(best.path[2:-2], best.gammas)
    a2.plot(phi, psi, "b", lw=3)
    a2.set_ylim(-np.ptp(phi) / 4, np.ptp(phi) / 4)
    a2.set_title("w-plane: same path, straight (Psi = const)")
    a2.set_xlabel("Phi"); a2.set_ylabel("Psi (flux across path)")
    fig.tight_layout()
    fn = os.path.join(OUT, "grid_office.png"); fig.savefig(fn, dpi=110)
    print(f"holes={len(m.holes)} relevant={len(rel)} feasible={len(ok)}/{len(cands)} "
          f"best signs={best.signs} gammas={np.round(best.gammas[rel], 2)} "
          f"len={best.length:.2f} (straight {abs(B - A):.2f}) clear={best.clearance:.2f} "
          f"psi drift={np.ptp(psi):.4f} / phi span={np.ptp(phi):.3f} time={dt:.2f}s -> {fn}")


if __name__ == "__main__":
    main()
