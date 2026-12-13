import numpy as np

from conformal_nav.grid import GridMap
from conformal_nav.panel import PanelPlanner, circle_body
from conformal_nav.shorten import SDF, envelope, path_length, resample, shorten
from tests.test_grid import A, B, RES, room


def test_sdf_sign_and_gradient():
    m = GridMap(room([("circle", (4.0, 2.0, 0.6))]), RES)
    sdf = SDF.from_gmap(m)
    v, g = sdf(np.array([4.0 + 2.0j, 4.0 + 3.0j, 4.0 + 1.0j]))
    assert v[0] < -0.4 and abs(v[1] - 0.4) < 0.06 and abs(v[2] - 0.4) < 0.06
    assert g[1].imag > 0.8 and g[2].imag < -0.8          # points away from the disk


def test_envelope_is_lipschitz_lower_bound():
    q = np.linspace(0, 10, 101) + 0j
    f = np.full(101, 1.0)
    f[50] = 0.0
    e = envelope(f, q, 0.5)
    assert e[50] == 0.0 and np.isclose(e[52], 0.1) and np.all(e <= f)


def test_shorten_room_keeps_side_and_clearance():
    m = GridMap(room([("circle", (4.0, 2.0, 0.6))]), RES)
    c, _, _ = PanelPlanner(gmap=m, shorten=0.2).plan(A, B)
    best = c[0]
    assert best.ok and best.stream is not None
    assert path_length(best.path) < path_length(best.stream)
    side = np.sign(best.stream[np.argmin(abs(best.stream.real - 4))].imag - 2)
    assert np.sign(best.path[np.argmin(abs(best.path.real - 4))].imag - 2) == side
    v, _ = SDF.from_gmap(m)(resample(best.path, 0.01))
    far = (abs(resample(best.path, 0.01) - A) > 0.5) & (abs(resample(best.path, 0.01) - B) > 0.5)
    assert v[far].min() > 0.2 - 2 * RES


def test_shorten_never_crosses_thin_wall():
    """A U-shaped detour around a thin wall must not be pulled through it."""
    occ = np.zeros((80, 160), bool)
    occ[:2] = occ[-2:] = True
    occ[:, :2] = occ[:, -2:] = True
    occ[10:80, 78:82] = True                               # thin wall, gap at the bottom
    m = GridMap(occ, RES)
    sdf = SDF.from_gmap(m)
    t = np.linspace(0, 1, 400)
    u = np.concatenate([2 + 1j * (3 - 2.6 * t), 2 + 0.25j + 3.9 * t, 5.9 + 1j * (0.25 + 2.75 * t)])
    p = shorten(u, sdf, 0.15)
    assert sdf(resample(p, 0.01))[0].min() > 0
    assert p.real.max() > 4.0 and p.imag.min() < 0.5         # still goes under the wall


def test_shorten_polygons():
    pl = PanelPlanner(bodies=[circle_body(4 + 0.1j, 0.8)], shorten=0.2)
    c, _, _ = pl.plan(0j, 8 + 0j)
    assert c[0].ok and c[0].stream is not None
    assert c[0].length < path_length(c[0].stream)
