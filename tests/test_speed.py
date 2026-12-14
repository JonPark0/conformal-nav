import numpy as np

from conformal_nav.focus import (importance, keyframe_spacing, path_importance,
                                 place_keyframes, steering)
from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner, circle_body
from conformal_nav.speed import Limits, grid_clearance, polygon_clearance, profile_from, speed_profile


def test_free_straight_is_trapezoid():
    lim = Limits()
    pr = speed_profile(np.array([0, 10 + 0j]), lambda z: np.full(len(z), 100.0), lim)
    # accelerate 1 m (2 s), cruise 8.375 m, brake 0.625 m (1.25 s)
    assert abs(pr.time - (2 + 8.375 + 1.25)) < 0.05
    assert pr.v[0] == 0 and pr.v[-1] == 0
    assert abs(pr.v.max() - lim.v_max) < 1e-9


def test_clearance_and_bend_limits():
    lim = Limits()
    s = np.linspace(0, 10, 201)
    d = np.where((s > 4) & (s < 6), 0.1, 2.0)
    v, t, vc, vk = profile_from(s, d, np.zeros_like(s), lim)
    assert abs(v[100] - np.sqrt(2 * lim.a_brake * (0.1 - lim.margin))) < 1e-9
    arc = 0.5 * np.exp(1j * np.linspace(0, 2 * np.pi, 401))
    pr = speed_profile(arc, lambda z: np.full(len(z), 100.0), lim)
    mid = len(pr.v) // 2
    assert abs(pr.v[mid] - np.sqrt(lim.a_lat * 0.5)) < 0.02
    assert pr.binding(lim)[mid] == 2


def _occ_room():
    H, W, res = 80, 160, 0.05
    yy, xx = (np.mgrid[0:H, 0:W] + 0.5) * res
    occ = np.zeros((H, W), bool)
    occ[:2, :] = occ[-2:, :] = occ[:, :2] = occ[:, -2:] = True
    occ |= np.hypot(xx - 4, yy - 2) < 0.6
    occ |= (xx > 5.5) & (xx < 6.0) & (yy > 1.0) & (yy < 1.8)
    return occ


def test_time_cost_is_not_slower():
    gm = GridMap(_occ_room(), 0.05, robot_radius=0.1)
    A, B = 0.5 + 2j, 7.5 + 2j
    a = PanelPlanner(gmap=gm).plan(A, B)[0][0]
    b = PanelPlanner(gmap=gm, speed=Limits()).plan(A, B)[0][0]
    assert a.ok and b.ok
    f = grid_clearance(gm)
    ta, tb = speed_profile(a.path, f).time, speed_profile(b.path, f).time
    assert tb <= 1.02 * ta
    assert np.isfinite(b.time) and b.profile is not None


def test_polygon_clearance():
    f = polygon_clearance([circle_body(0j, 1.0, n=256)])
    assert abs(f(np.array([3 + 0j]))[0] - 2.0) < 1e-3


def test_importance_and_keyframes():
    occ = _occ_room()
    gm = GridMap(occ, 0.05, robot_radius=0.1)
    lim = Limits()
    pl = PanelPlanner(gmap=gm, speed=lim)
    cands, fld, rel = pl.plan(0.5 + 2j, 7.5 + 2j)
    c = cands[0]
    st = steering(fld, c)
    assert st.max() > 0
    imp = importance(occ, 0.05, 0j, c.profile, lim, bodies=fld.bodies, hole_idx=fld.hole_idx, steer=st)
    assert imp.max() <= 1 and imp.min() >= 0
    assert imp[~occ].max() == 0                         # only on obstacle cells
    i, j = int(2.0 / 0.05), int(4.0 / 0.05)
    assert imp[i - 16:i + 17, j - 16:j + 17].max() > 0.3   # the disk the path goes round
    assert imp[:6, :6].max() < 0.05                     # a far corner
    w = path_importance(imp, 0.05, 0j, c.profile.points)
    sp = keyframe_spacing(w)
    sk = place_keyframes(c.profile.s, sp, count=30)
    assert len(sk) == 30 and sk[0] == 0 and abs(sk[-1] - c.profile.s[-1]) < 1e-9
    assert np.all(np.diff(sk) > 0)
