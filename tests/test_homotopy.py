import numpy as np

from conformal_nav.grid import GridMap
from conformal_nav.panel import LineFrameField, PanelPlanner, circle_body, homotopy_signs


def test_signs_match_side_and_field():
    fld = LineFrameField([circle_body(5 + 0j, 0.8)], 1 + 0j, 9 + 0j)
    above = np.array([1, 5 + 1.5j, 9])
    below = np.array([1, 5 - 1.5j, 9])
    assert homotopy_signs(fld, above)[0][0] == -1
    assert homotopy_signs(fld, below)[0][0] == 1
    paths, done = fld.trace(np.array([[-1.0]]), np.zeros(1))
    p = paths[0]
    assert done[0] and p[np.argmin(abs(p.real - 5))].imag > 0.8


def test_enclosed_hole_far_from_line():
    # path makes a wide detour around a hole that is 2 m off the line
    fld = LineFrameField([circle_body(5 + 2j, 0.5)], 1 + 0j, 9 + 0j)
    loop_over = np.array([1, 3 + 3.5j, 7 + 3.5j, 9])
    g, rel = homotopy_signs(fld, loop_over, near=0.5)
    assert rel == [0] and g[0] == -1             # enclosed, path passes above it
    g, rel = homotopy_signs(fld, np.array([1, 9 + 0j]), near=0.5)
    assert rel == []                               # far from line and path: no circulation


def _forest(n, rng, W=14.0, H=6.0, res=0.05):
    h, w = int(H / res), int(W / res)
    occ = np.zeros((h, w), bool)
    occ[[0, -1], :] = True
    occ[:, [0, -1]] = True
    yy, xx = np.mgrid[0:h, 0:w] * res
    for x in np.linspace(1.5, W - 1.5, n):
        y = H / 2 + rng.uniform(-0.6, 0.6)
        occ |= (xx - x) ** 2 + (yy - y) ** 2 < 0.2 ** 2
    return GridMap(occ, res, robot_radius=0.1), 0.6 + H / 2 * 1j, W - 0.6 + H / 2 * 1j


def test_hybrid_many_pillars_without_enumeration():
    gm, A, B = _forest(16, np.random.default_rng(0))
    pl = PanelPlanner(gmap=gm)
    cands, _, rel = pl.plan(A, B)
    assert pl.last_mode == "hybrid" and cands[0].ok
    assert len(rel) >= 10 and len(cands) < 300          # 2^16 would be 65536
    assert cands[0].length < 1.15 * abs(B - A)


def test_polygons_hybrid():
    bodies = [circle_body(4 + 2j, 0.6), circle_body(6 + 2.3j, 0.5)]
    pl = PanelPlanner(bodies=bodies)
    cands, _, _ = pl.plan(1 + 2j, 9 + 2j)
    assert pl.last_mode == "hybrid" and cands[0].ok
