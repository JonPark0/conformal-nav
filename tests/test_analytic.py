import numpy as np

from conformal_nav.analytic import Field, Obstacle, Warp, plan, min_clearance


def test_free_space_is_straight_line():
    f = Field(0 + 0j, 5 + 0j, [])
    p, ok = f.trace()
    assert ok
    assert np.max(np.abs(p.imag)) < 1e-6


def test_path_is_straight_in_w_plane():
    obs = [Obstacle(2.5 + 0.1j, 0.8, 1.0)]
    f = Field(0 + 0j, 5 + 0j, obs)
    p, ok = f.trace()
    assert ok
    w = f.to_w_plane(p[1:-1])           # skip singular endpoints
    assert np.ptp(w.imag) < 1e-2 * np.ptp(w.real)


def test_circulation_sign_selects_side():
    above = Field(0j, 5 + 0j, [Obstacle(2.5 + 0j, 0.8, +1.0)]).trace()[0]
    below = Field(0j, 5 + 0j, [Obstacle(2.5 + 0j, 0.8, -1.0)]).trace()[0]
    assert np.mean(above.imag) * np.mean(below.imag) < 0


def test_warp_kappa_bends_path():
    p0 = Field(0j, 5 + 0j, []).trace()[0]
    p1 = Field(0j, 5 + 0j, [], [Warp(2.5 + 0.5j, 0.3 + 0j)]).trace()[0]
    assert np.max(np.abs(p1.imag)) > np.max(np.abs(p0.imag)) + 0.05


def test_plan_multi_obstacle_feasible():
    obs = [Obstacle(2 + 0.2j, 0.6), Obstacle(4 - 0.3j, 0.7), Obstacle(6 + 0.1j, 0.5)]
    cands, rel = plan(0j, 8 + 0j, obs)
    best = cands[0]
    assert best.ok
    assert min_clearance(best.path, best.field.obstacles) >= 0
    assert len({c.signs for c in cands if c.ok}) >= 2   # multiple homotopy classes
