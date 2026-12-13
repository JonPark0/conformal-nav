"""Visual demo: physical plane (warped) vs w-plane (straight)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from conformal_nav.analytic import Field, Obstacle, Warp, plan

OUT = os.path.join(os.path.dirname(__file__), "..", "out")
os.makedirs(OUT, exist_ok=True)


def draw_field(ax, fld, xlim, ylim):
    x = np.linspace(*xlim, 160); y = np.linspace(*ylim, 120)
    X, Y = np.meshgrid(x, y); Z = X + 1j * Y
    V = fld.velocity(Z)
    for o in fld.obstacles:
        V[np.abs(Z - o.center) < o.radius] = np.nan
    for w in fld.warps:
        vb = w.virtual_body(); V[np.abs(Z - vb.center) < vb.radius] = np.nan
    ax.streamplot(X, Y, V.real, V.imag, color="#c8c8c8", density=1.4, linewidth=0.6, arrowsize=0.6)
    for o in fld.obstacles:
        ax.add_patch(plt.Circle((o.center.real, o.center.imag), o.radius, color="#555"))
    for w in fld.warps:
        vb = w.virtual_body()
        ax.add_patch(plt.Circle((vb.center.real, vb.center.imag), vb.radius,
                                fill=False, ls=":", color="purple"))
        ax.annotate("", (w.point.real + w.kappa.real * 2, w.point.imag + w.kappa.imag * 2),
                    (w.point.real, w.point.imag),
                    arrowprops=dict(color="purple", width=1.5, headwidth=7))
    ax.plot([fld.A.real, fld.B.real], [fld.A.imag, fld.B.imag], "k--", lw=0.8, label="A-B line")
    ax.plot(fld.A.real, fld.A.imag, "go", ms=9); ax.plot(fld.B.real, fld.B.imag, "r*", ms=13)
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")


def scenario(name, A, B, obstacles, warps=(), xlim=(-1, 9), ylim=(-3, 3)):
    cands, rel = plan(A, B, obstacles, warps)
    ok = [c for c in cands if c.ok]
    best = ok[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.2))
    draw_field(a1, best.field, xlim, ylim)
    seen = set()
    for c in ok:
        if c.signs in seen:
            continue
        seen.add(c.signs)
        a1.plot(c.path.real, c.path.imag, lw=1, alpha=0.5)
    a1.plot(best.path.real, best.path.imag, "b", lw=3, label=f"best {best.signs} g={best.gamma}")
    a1.set_title(f"[{name}] physical plane: {len(seen)} homotopy classes feasible / "
                 f"{2 ** len(rel)}")
    a1.legend(loc="lower right", fontsize=8)

    w = best.field.to_w_plane(best.path[1:-1])
    a2.plot(w.real, w.imag, "b", lw=3)
    a2.set_title("w-plane (Phi, Psi): the same path is a straight line")
    a2.set_xlabel("Phi (potential)"); a2.set_ylabel("Psi (stream function)")
    span = np.ptp(w.real)
    a2.set_ylim(-span / 4, span / 4)
    fig.tight_layout()
    fn = os.path.join(OUT, f"{name}.png")
    fig.savefig(fn, dpi=110); plt.close(fig)
    print(f"{name}: best={best.signs} gamma={best.gamma} len={best.length:.2f} "
          f"(straight={abs(B - A):.2f}) clearance={best.clearance:.3f} "
          f"feasible={len(ok)}/{len(cands)} -> {fn}")


def control_demo():
    """How the complex controls bend the same A-B line."""
    A, B = 0j, 8 + 0j
    obs = [Obstacle(4 + 0j, 0.9)]
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.6))
    # 1) circulation sign / strength
    ax = axs[0]
    for g, col in [(-1.5, "C0"), (-0.6, "C1"), (0.6, "C2"), (1.5, "C3")]:
        f = Field(A, B, [Obstacle(4 + 0j, 0.9, g)])
        p, _ = f.trace(); ax.plot(p.real, p.imag, col, lw=2, label=f"gamma={g}")
    draw_field(ax, Field(A, B, obs), (-1, 9), (-3.5, 3.5)); ax.legend(fontsize=8, loc="upper right")
    ax.set_title("circulation gamma: side + strength")
    # 2) warp direction arg(kappa)
    ax = axs[1]
    for ang, col in zip([45, 90, 135, 270], ["C0", "C1", "C2", "C3"]):
        k = 0.5 * np.exp(1j * np.deg2rad(ang))
        p, _ = Field(A, B, [], [Warp(4 + 0j, k)]).trace()
        ax.plot(p.real, p.imag, col, lw=2, label=f"arg(kappa)={ang} deg")
    draw_field(ax, Field(A, B, [], [Warp(4 + 0j, k)]), (-1, 9), (-3.5, 3.5)); ax.legend(fontsize=8)
    ax.set_title("warp kappa: direction = arg, |kappa|=0.5")
    # 3) warp strength |kappa|
    ax = axs[2]
    for s, col in zip([0.1, 0.3, 0.6, 1.0], ["C0", "C1", "C2", "C3"]):
        p, _ = Field(A, B, [], [Warp(4 + 0j, s * 1j)]).trace()
        ax.plot(p.real, p.imag, col, lw=2, label=f"|kappa|={s}")
    draw_field(ax, Field(A, B, [], [Warp(4 + 0j, s * 1j)]), (-1, 9), (-3.5, 3.5)); ax.legend(fontsize=8)
    ax.set_title("warp kappa: strength = |kappa|, arg=90 deg")
    fig.tight_layout()
    fn = os.path.join(OUT, "controls.png"); fig.savefig(fn, dpi=110); plt.close(fig)
    print("controls ->", fn)


if __name__ == "__main__":
    scenario("single", 0j, 8 + 0j, [Obstacle(4 + 0.1j, 1.0)])
    scenario("three", 0j, 8 + 0j,
             [Obstacle(2 + 0.2j, 0.6), Obstacle(4.2 - 0.3j, 0.7), Obstacle(6 + 0.4j, 0.5)])
    scenario("cluttered", 0j, 8 + 1j,
             [Obstacle(1.8 + 0.3j, 0.5), Obstacle(3.2 + 1.2j, 0.6), Obstacle(3.6 - 0.4j, 0.5),
              Obstacle(5.2 + 0.6j, 0.7), Obstacle(6.6 + 1.6j, 0.45), Obstacle(6.8 - 0.5j, 0.5)],
             ylim=(-3, 4))
    scenario("user_warp", 0j, 8 + 0j, [Obstacle(4 + 0j, 0.8)],
             warps=[Warp(6.5 + 0j, 0.4j)])
    control_demo()
