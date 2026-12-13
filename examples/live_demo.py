"""Live replanning among moving people (office map).

Every 0.2 s the robot replans from its current pose with LivePlanner
(cached static factorisation + block update for movers + warm start), then
drives 0.2 s along the new path. For comparison the same state is also planned
cold (PanelPlanner on a grid with the movers rasterised in).

    python -m examples.live_demo      # -> out/live/live_office.gif, live_times.png, summary.md
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon

from conformal_nav.grid import GridMap
from conformal_nav.live import LivePlanner, Mover, capsule
from conformal_nav.panel import PanelPlanner
from examples.demo_grid import office

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "live")
RES, ROBOT_R, SPEED, DT = 0.05, 0.15, 0.6, 0.2
A0, GOAL = 1.0 + 1.5j, 11.0 + 4.0j


class Walker:
    """Person walking back and forth between two points."""

    def __init__(self, id, a, b, speed, radius=0.25, phase=0.0):
        self.id, self.a, self.b, self.speed, self.radius = id, a, b, speed, radius
        self.s = phase * abs(b - a)

    def state(self):
        L = abs(self.b - self.a)
        u = (self.b - self.a) / L
        k = (self.s // L) % 2
        d = self.s % L
        pos = self.a + u * d if k == 0 else self.b - u * d
        return Mover(self.id, pos, (u if k == 0 else -u) * self.speed, self.radius)

    def step(self, dt):
        self.s += self.speed * dt


def advance(path, dist):
    """Point and unit tangent at arclength `dist` along path."""
    seg = np.abs(np.diff(path))
    s = np.concatenate([[0], np.cumsum(seg)])
    if dist >= s[-1]:
        return path[-1], (path[-1] - path[-2]) / max(seg[-1], 1e-9)
    k = np.searchsorted(s, dist) - 1
    t = (dist - s[k]) / max(seg[k], 1e-9)
    return path[k] + t * (path[k + 1] - path[k]), (path[k + 1] - path[k]) / max(seg[k], 1e-9)


def rasterise(occ, movers, horizon):
    yy, xx = (np.mgrid[0:occ.shape[0], 0:occ.shape[1]] + 0.5) * RES
    z = xx + 1j * yy
    out = occ.copy()
    for m in movers:                  # swept capsule, same footprint as LivePlanner
        a, b = m.pos, m.pos + m.vel * horizon
        d = b - a
        t = np.clip(((z - a) * np.conj(d)).real / max(abs(d) ** 2, 1e-12), 0, 1)
        out |= np.abs(z - (a + t * d)) <= m.radius
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = office()
    gm = GridMap(raw, RES, robot_radius=ROBOT_R)
    walkers = [Walker(1, 3.0 + 0.5j, 3.0 + 3.6j, 0.5),
               Walker(2, 9.0 + 0.6j, 9.0 + 4.4j, 0.4, phase=0.3),
               Walker(3, 6.9 + 6.6j, 11.3 + 6.6j, 0.6),
               Walker(4, 11.2 + 3.4j, 7.0 + 4.2j, 0.35, phase=0.5)]
    live = LivePlanner(gm, robot_radius=ROBOT_R, horizon=1.0, shorten=0.2)
    pos, heading = A0, (GOAL - A0) / abs(GOAL - A0)
    frames, rows = [], []
    for step in range(400):
        if abs(pos - GOAL) < 0.05:
            break
        movers = [w.state() for w in walkers]
        t = time.perf_counter()
        best, _ = live.update(pos, GOAL, movers, heading)
        t_live = time.perf_counter() - t
        # cold: rebuild everything for the same state (no cache, no warm start)
        occ = rasterise(raw, movers, live.horizon)
        t = time.perf_counter()
        cold, _, _ = PanelPlanner(gmap=GridMap(occ, RES, robot_radius=ROBOT_R), shorten=0.2).plan(pos, GOAL)
        t_cold = time.perf_counter() - t
        dmin = min(abs(pos - m.pos) - m.radius - ROBOT_R for m in movers)
        rows.append(dict(step=step, t_live=t_live, t_cold=t_cold, ok=best.ok, warm=live.stats["warm"],
                         n_dyn=live.stats["n_dyn"], clear=dmin, cold_ok=cold[0].ok))
        frames.append((pos, best.path if best.ok else None, movers, list(live._dyn)))
        if best.ok:
            pos, heading = advance(best.path, SPEED * DT)
        for w in walkers:
            w.step(DT)
    tl = np.array([r["t_live"] for r in rows])
    tc = np.array([r["t_cold"] for r in rows])
    arrived = abs(pos - GOAL) < 0.05
    lines = [
        f"steps: {len(rows)} ({len(rows) * DT:.1f} s), arrived: {arrived}",
        f"replans ok: {np.mean([r['ok'] for r in rows]) * 100:.0f}%, warm start used: "
        f"{np.mean([r['warm'] for r in rows]) * 100:.0f}%",
        f"min distance robot - person (surface to surface): {min(r['clear'] for r in rows):.2f} m",
        "",
        "| planner | median [s] | p90 [s] | max [s] |",
        "|---|---|---|---|",
        f"| live (cache + warm start) | {np.median(tl):.3f} | {np.percentile(tl, 90):.3f} | {tl.max():.3f} |",
        f"| cold (full plan per step) | {np.median(tc):.3f} | {np.percentile(tc, 90):.3f} | {tc.max():.3f} |",
    ]
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(summary + "\n")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(np.arange(len(rows)) * DT, tc * 1e3, label="cold: full plan per step", color="0.5")
    ax.plot(np.arange(len(rows)) * DT, tl * 1e3, label="live: cache + warm start", color="C3")
    ax.set_xlabel("time [s]"); ax.set_ylabel("replan [ms]"); ax.set_yscale("log"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "live_times.png"), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5))
    ext = (0, gm.W * RES, 0, gm.H * RES)
    trail = [f[0] for f in frames]

    def draw(k):
        ax.clear()
        ax.imshow(raw, origin="lower", extent=ext, cmap="Greys", alpha=0.9)
        ax.imshow(gm.occ & ~raw, origin="lower", extent=ext, cmap="Greys", alpha=0.25)
        p, path, movers, dyn = frames[k]
        for b in dyn:
            ax.add_patch(Polygon(np.c_[b.vertices.real, b.vertices.imag], closed=True,
                                 fc="C1", alpha=0.25, ec="C1"))
        for m in movers:
            ax.add_patch(Circle((m.pos.real, m.pos.imag), m.radius, color="C1"))
        if path is not None:
            ax.plot(path.real, path.imag, color="C3", lw=2)
        tr = np.array(trail[:k + 1])
        ax.plot(tr.real, tr.imag, color="C0", lw=1.2)
        ax.add_patch(Circle((p.real, p.imag), ROBOT_R, color="C0"))
        ax.plot(GOAL.real, GOAL.imag, "r*", ms=14)
        ax.set_xlim(0, ext[1]); ax.set_ylim(0, ext[3]); ax.set_aspect("equal")
        ax.set_title(f"t = {k * DT:4.1f} s   replan {rows[k]['t_live'] * 1e3:5.1f} ms"
                     f"{'  (warm)' if rows[k]['warm'] else ''}")

    anim = FuncAnimation(fig, draw, frames=range(0, len(frames), 2))
    anim.save(os.path.join(OUT, "live_office.gif"), writer=PillowWriter(fps=5), dpi=72)
    draw(len(frames) // 3)
    fig.savefig(os.path.join(OUT, "live_office.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
