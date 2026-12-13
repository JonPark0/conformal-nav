import numpy as np

from conformal_nav.grid import GridMap
from conformal_nav.live import LivePlanner, Mover, capsule
from conformal_nav.panel import (DynamicSystem, LineFrameField, PanelSystem, bodies_from_grid,
                                 circle_body)
from examples.demo_grid import office

RES = 0.05


def _office():
    return GridMap(office(), RES, robot_radius=0.15)


def test_global_factorisation_is_exact():
    gm = _office()
    A, B = 1.0 + 1.0j, 10.5 + 6.0j
    bs = bodies_from_grid(gm, A)
    ref = LineFrameField(bs, A, B)
    sys = PanelSystem(bs)
    for A2, B2 in [(A, B), (2.0 + 1.2j, 11.0 + 4.0j)]:          # same factorisation, new query
        r = LineFrameField(bs, A2, B2)
        f = LineFrameField(bs, A2, B2, system=sys)
        assert np.abs(r.g0 - f.g0).max() < 1e-8 * np.abs(r.g0).max()
        assert np.abs(r.gk - f.gk).max() < 1e-8 * np.abs(r.gk).max()
    dyn = [circle_body(5 + 3.5j, 0.3, 16), circle_body(7 + 2j, 0.25, 16)]
    r = LineFrameField(bs + dyn, A, B)
    f = LineFrameField(bs + dyn, A, B, system=DynamicSystem(sys, dyn))
    assert np.abs(r.g0 - f.g0).max() < 1e-8 * np.abs(r.g0).max()
    assert np.abs(r.gk - f.gk).max() < 1e-8 * np.abs(r.gk).max()


def test_capsule_is_ccw_and_covers_segment():
    loop = capsule(0j, 2 + 0j, 0.5)
    x, y = loop.real, loop.imag
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    assert x.min() < -0.45 and x.max() > 2.45 and abs(y).max() <= 0.5 + 1e-9


def test_live_replans_warm_and_avoids_movers():
    gm = _office()
    lp = LivePlanner(gm, shorten=0.2)
    A, B = 1.0 + 1.5j, 11.0 + 4.0j
    m = Mover(1, 3.0 + 1.0j, 0.5j, 0.25)
    best, _ = lp.update(A, B, [m])
    assert best.ok and not lp.stats["warm"]
    m2 = Mover(1, 3.0 + 1.2j, 0.5j, 0.25)
    best2, _ = lp.update(A + 0.1, B, [m2], heading=1.0)
    assert best2.ok and lp.stats["warm"]
    # the path keeps out of the mover's swept capsule (inflated by the robot radius)
    seg_a, seg_b = m2.pos, m2.pos + m2.vel * lp.horizon
    d = seg_b - seg_a
    t = np.clip(((best2.path - seg_a) * np.conj(d)).real / abs(d) ** 2, 0, 1)
    assert np.min(np.abs(best2.path - (seg_a + t * d))) > m2.radius + 0.15 - 0.03


def test_live_drive_no_collision():
    from examples.live_demo import Walker, advance
    gm = _office()
    lp = LivePlanner(gm, shorten=0.2)
    pos, goal, heading = 1.0 + 1.5j, 6.0 + 1.5j, 1.0
    w = Walker(1, 3.0 + 0.4j, 3.0 + 2.8j, 0.5)
    for _ in range(60):
        if abs(pos - goal) < 0.05:
            break
        m = w.state()
        assert abs(pos - m.pos) > m.radius + 0.15
        best, _ = lp.update(pos, goal, [m], heading)
        if best.ok:
            pos, heading = advance(best.path, 0.12)
        w.step(0.2)
    assert abs(pos - goal) < 0.05
