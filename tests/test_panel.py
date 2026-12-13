import numpy as np

from conformal_nav.analytic import Field, Obstacle
from conformal_nav.frames import Frame
from conformal_nav.grid import GridMap
from conformal_nav.panel import (LineFrameField, PanelPlanner, bodies_from_grid,
                                 circle_body, rect_body)
from tests.test_grid import A, B, RES, room


def test_frame_chain_roundtrip():
    g = Frame.line(1 + 2j, 5 + 5j)
    loc = Frame.segment(0.2 + 0.1j, 0.4 + 0.3j, parent=g)
    z = np.array([3 + 1j, -2 + 0.5j])
    assert np.allclose(loc.to_global(loc.from_global(z)), z)
    assert np.allclose(loc.flatten().to_parent(loc.from_global(z)), z)
    assert np.isclose(g.to_local(1 + 2j), 0) and np.isclose(g.to_local(5 + 5j), 1)
    assert np.isclose(Frame.segment(2, 4).to_local(4), 1)


def test_matches_analytic_circle():
    f = LineFrameField([circle_body(4 + 0j, 0.8, 64)], 0j, 8 + 0j)
    for g in (1.0, -1.0, 0.5):
        (p,), done = f.trace(np.array([[g]]))
        pa, _ = Field(0j, 8 + 0j, [Obstacle(4 + 0j, 0.8, g)]).trace()
        assert done[0]
        y = p[np.argmin(abs(p.real - 4))].imag
        ya = pa[np.argmin(abs(pa.real - 4))].imag
        assert abs(y - ya) < 0.02


def test_free_space_straight():
    f = LineFrameField([circle_body(4 + 5j, 0.5)], 0j, 8 + 0j)
    (p,), done = f.trace(np.zeros((1, 1)))
    assert done[0] and np.max(np.abs(p.imag)) < 0.1


def test_level_set_exact():
    m = GridMap(room([("circle", (4.0, 2.0, 0.6)), ("rect", (5.5, 1.0, 6.0, 1.8))]), RES)
    c, fld, _ = PanelPlanner(gmap=m).plan(A, B)
    phi, psi = fld.w_plane(c[0].raw[2:-2], c[0].gammas)
    assert c[0].ok
    assert np.ptp(psi) < 1e-6 * np.ptp(phi)          # continuation points: exact
    phi, psi = fld.w_plane(c[0].path[4:-4], c[0].gammas)
    assert np.ptp(psi) < 1e-2 * np.ptp(phi)          # spline-densified path: close


def test_room_outer_boundary_and_sides():
    m = GridMap(room([("circle", (4.0, 2.0, 0.6))]), RES)
    bodies = bodies_from_grid(m, A)
    assert bodies[0].outer and len(bodies) == 2
    fld = LineFrameField(bodies, A, B)
    (up, dn), done = fld.trace(np.array([[-1.0], [1.0]]))
    assert done.all()
    assert up[np.argmin(abs(up.real - 4))].imag > 2.6
    assert dn[np.argmin(abs(dn.real - 4))].imag < 1.4


def test_polygons_without_grid():
    bodies = [rect_body(3, -0.5, 4, 0.6), circle_body(6 + 0.2j, 0.5)]
    c, _, rel = PanelPlanner(bodies=bodies).plan(0j, 9 + 0j)
    assert rel == [0, 1] and c[0].ok and c[0].clearance > 0


def test_offset_view_is_1d():
    f = LineFrameField([circle_body(4 + 0j, 0.8)], 0j, 8 + 0j)
    (p,), _ = f.trace(np.array([[1.0]]))
    s, d = f.to_offset(p)
    assert np.all(np.diff(s) > 0)            # graph over the line: d(s)
    assert np.isclose(s[0], 0) and np.isclose(s[-1], 8)


def test_off_line_obstacle_in_flow_is_added():
    """Obstacle far from the A-B line that the flow still runs into (stagnation)."""
    from examples.benchmark import ROBOT_R, corridor_map
    m = GridMap(corridor_map(), RES, robot_radius=ROBOT_R)
    c, _, rel = PanelPlanner(gmap=m).plan(0.875 + 5.275j, 5.325 + 1.525j)
    assert c[0].ok and len(rel) >= 1
