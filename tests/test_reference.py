import numpy as np

from conformal_nav.baselines import theta_star
from conformal_nav.grid import GridMap
from conformal_nav.reference import VisibilityGraph, apf, shortest_path
from examples.scenarios import s0, s1, s2


def _len(p):
    return float(np.sum(np.abs(np.diff(p))))


def test_free_space_is_straight():
    occ, A, B = s0()
    p = shortest_path(GridMap(occ, 0.05, robot_radius=0.15), A, B)
    assert len(p) == 2 and abs(_len(p) - abs(B - A)) < 1e-9


def test_disk_tangent_length_and_not_longer_than_theta_star():
    occ, A, B = s1()                     # disk r 1 at (6, 4), A (1, 4), B (11, 4)
    gm = GridMap(occ, 0.05, robot_radius=0.15)
    p = shortest_path(gm, A, B)
    R, d = 1.15, 5.0                     # inflated radius, centre distance
    t = np.sqrt(d * d - R * R)
    exact = 2 * t + 2 * R * (np.pi / 2 - np.arccos(R / d))   # tangent + arc + tangent
    assert abs(_len(p) - exact) / exact < 0.01
    assert _len(p) <= _len(theta_star(gm, A, B)) + 1e-6


def test_graph_reused_for_queries():
    occ, A, B = s1()
    gm = GridMap(occ, 0.05, robot_radius=0.15)
    vg = VisibilityGraph(gm, A)
    p1, p2 = vg.query(A, B), vg.query(B, A)
    assert abs(_len(p1) - _len(p2)) < 1e-9


def test_apf_stuck_in_u_trap():
    occ, A, B = s2()
    gm = GridMap(occ, 0.05, robot_radius=0.15)
    p, ok = apf(gm, A, B)
    assert not ok
    assert abs(p[-1] - B) > 2.0            # stopped inside / in front of the U
    occ, A, B = s0()                       # free space: reaches the goal
    p, ok = apf(GridMap(occ, 0.05, robot_radius=0.15), A, B)
    assert ok
