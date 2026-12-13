import os

import numpy as np
import pytest

from conformal_nav.grid import GridMap, GridSolver, Planner, clearance, load_ros_map

RES = 0.05


def room(shapes, H=80, W=160):
    """Room with border walls; shapes: list of (kind, params) in world units."""
    occ = np.zeros((H, W), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    yy, xx = (np.mgrid[0:H, 0:W] + 0.5) * RES
    for kind, p in shapes:
        if kind == "rect":
            x0, y0, x1, y1 = p
            occ |= (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        elif kind == "circle":
            cx, cy, r = p
            occ |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    return occ


A, B = 0.5 + 2.0j, 7.5 + 2.0j


def test_free_room_goes_straight():
    m = GridMap(room([]), RES)
    c, fld, _ = Planner(m).plan(A, B)
    best = c[0]
    assert best.ok
    assert np.max(np.abs(best.path.imag - 2.0)) < 0.05


def test_rectangle_obstacle_avoided_and_reached():
    m = GridMap(room([("rect", (3.5, 1.4, 4.5, 2.6))]), RES)
    c, fld, rel = Planner(m).plan(A, B)
    best = c[0]
    assert rel == [0]
    assert best.ok and best.path[-1] == B
    assert clearance(best.path, m) >= RES


def test_gamma_sign_selects_side():
    m = GridMap(room([("circle", (4.0, 2.0, 0.6))]), RES)
    s = GridSolver(m, seed=A)
    f = s.field(A, B)
    up, ok1 = f.trace([-1.0])
    dn, ok2 = f.trace([+1.0])
    assert ok1 and ok2
    i_up = np.argmin(np.abs(up.real - 4.0))
    i_dn = np.argmin(np.abs(dn.real - 4.0))
    assert up[i_up].imag > 2.6 and dn[i_dn].imag < 1.4   # +gamma: right side (below)


def test_l_shape_nonconvex():
    shapes = [("rect", (3.0, 0.8, 3.4, 3.0)), ("rect", (3.0, 2.6, 5.0, 3.0))]
    m = GridMap(room(shapes), RES)
    c, _, rel = Planner(m).plan(A, B)
    assert len(rel) == 1                       # one connected hole
    assert c[0].ok


def test_streamline_is_straight_in_w_plane():
    m = GridMap(room([("circle", (4.0, 2.1, 0.6)), ("rect", (5.5, 1.0, 6.0, 1.8))]), RES)
    c, fld, _ = Planner(m).plan(A, B, refine=False)
    best = c[0]
    phi, psi = fld.w_plane(best.path[2:-2], best.gammas)
    assert np.ptp(psi) < 0.05 * np.ptp(phi)


def test_robot_radius_inflation():
    m0 = GridMap(room([("circle", (4.0, 2.0, 0.5))]), RES)
    m1 = GridMap(room([("circle", (4.0, 2.0, 0.5))]), RES, robot_radius=0.3)
    assert m1.occ.sum() > m0.occ.sum()
    c, _, _ = Planner(m1).plan(A, B)
    assert c[0].ok and clearance(c[0].path, m0) >= 0.3


def test_occupied_goal_raises():
    m = GridMap(room([("circle", (7.5, 2.0, 0.3))]), RES)
    with pytest.raises(ValueError):
        Planner(m).plan(A, B)


def test_multiple_homotopy_classes():
    shapes = [("circle", (2.5, 2.1, 0.4)), ("rect", (4.0, 1.5, 4.6, 2.4)),
              ("circle", (6.0, 1.9, 0.4))]
    m = GridMap(room(shapes), RES)
    c, _, rel = Planner(m).plan(A, B, refine=False)
    assert len(rel) == 3
    assert len({x.signs for x in c if x.ok}) >= 4


def test_refine_does_not_worsen():
    m = GridMap(room([("circle", (4.0, 2.1, 0.6))]), RES)
    p = Planner(m)
    c0, _, _ = p.plan(A, B, refine=False)
    c1, _, _ = p.plan(A, B, refine=True)
    assert c1[0].cost <= c0[0].cost + 1e-9


def test_load_ros_map(tmp_path):
    occ = room([("rect", (3.5, 1.4, 4.5, 2.6))])
    img = np.where(occ, 0, 254).astype(np.uint8)[::-1]   # top row first
    H, W = img.shape
    (tmp_path / "m.pgm").write_bytes(b"P5\n# c\n%d %d\n255\n" % (W, H) + img.tobytes())
    (tmp_path / "m.yaml").write_text(
        "image: m.pgm\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    m = load_ros_map(str(tmp_path / "m.yaml"))
    assert np.array_equal(m.occ, occ)


def test_baselines_run_and_metrics():
    from conformal_nav.baselines import astar, metrics, smooth, theta_star
    from scipy import ndimage
    raw = room([("rect", (3.5, 1.4, 4.5, 2.6))])
    m = GridMap(raw, RES)
    rd = ndimage.distance_transform_edt(~raw) * RES
    pa, pt = astar(m, A, B), theta_star(m, A, B)
    ps = smooth(pa, m)
    for p in (pa, ps, pt):
        assert p is not None and p[0] == A and p[-1] == B
        assert metrics(p, rd, m)["min_clear"] > 0
    assert metrics(pt, rd, m)["length"] <= metrics(pa, rd, m)["length"] + 1e-9
