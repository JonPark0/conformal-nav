import numpy as np

from conformal_nav.grid import GridMap
from conformal_nav.homotopy_map import HomotopyMap, reduce_word
from conformal_nav.panel import PanelPlanner


def room(holes=((3.0, 2.0, 0.5), (7.0, 2.0, 0.5)), W=10.0, H=4.0, res=0.05):
    """Walled room with disk islands (cx, cy, r)."""
    nx, ny = int(W / res), int(H / res)
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    x, y = (jj + 0.5) * res, (ii + 0.5) * res
    occ = (x < 0.2) | (x > W - 0.2) | (y < 0.2) | (y > H - 0.2)
    for cx, cy, r in holes:
        occ |= (x - cx) ** 2 + (y - cy) ** 2 < r * r
    return GridMap(occ, res)


def arc(a, b, bulge, n=200):
    """Polyline from a to b bowed sideways by `bulge` (m, + = left of a->b)."""
    t = np.linspace(0, 1, n)
    nrm = 1j * (b - a) / abs(b - a)
    return a + t * (b - a) + bulge * np.sin(np.pi * t) * nrm


def test_holes_found_and_wall_obstacle_ignored():
    gm = room()
    occ = gm.occ.copy()
    occ[:30, 95:105] = True               # obstacle touching the wall: no loop
    hm = HomotopyMap(GridMap(occ, gm.res), 1 + 1j)
    assert len(hm.holes) == 2
    assert all(abs(h.center - c) < 0.1 for h, c in zip(
        sorted(hm.holes, key=lambda h: h.center.real), (3 + 2j, 7 + 2j)))


def test_words_separate_sides_and_agree_with_homology():
    hm = HomotopyMap(room(), 1 + 2j)
    A, B = 1 + 2j, 9 + 2j
    above, below = arc(A, B, 1.2), arc(A, B, -1.2)
    mixed = np.concatenate([arc(A, 5 + 2j, 1.2), arc(5 + 2j, B, -1.2)[1:]])
    words = {hm.word(p) for p in (above, below, mixed)}
    assert len(words) == 3
    assert not hm.homotopic(above, below)
    # a wiggly path on the same side is homotopic to the smooth one
    wig = above + 0.15j * np.sin(np.linspace(0, 40, len(above)))
    assert hm.homotopic(above, wig)
    # closing above with below reversed loops once around both holes
    loop = np.concatenate([above, below[::-1]])
    assert not hm.contractible(loop)
    assert np.all(np.abs(hm.homology(loop)) == 1)
    assert np.allclose(np.abs(hm.winding(loop).imag) / (2 * np.pi), 1, atol=1e-6)


def test_small_loop_contractible_and_reduction():
    hm = HomotopyMap(room(), 1 + 2j)
    c = 5 + 2j + 0.4 * np.exp(1j * np.linspace(0, 2 * np.pi, 100))
    assert hm.contractible(c)            # circles no hole
    around = 3 + 2j + 1.0 * np.exp(1j * np.linspace(0, 2 * np.pi, 200))
    assert not hm.contractible(around)
    assert reduce_word([1, 2, -2, -1, 3]) == (3,)


def test_min_area_drops_islands_and_field_jump():
    gm = room(holes=((3.0, 2.0, 0.5), (7.0, 2.0, 0.08)))
    assert len(HomotopyMap(gm, 1 + 2j).holes) == 2
    hm = HomotopyMap(gm, 1 + 2j, min_area=0.1)
    assert len(hm.holes) == 1 and len(hm.ignored) == 1
    F = hm.field_grid()
    assert F.shape == gm.occ.shape + (1,)
    assert np.isnan(F[0, 0, 0])
    # arg jumps by ~2 pi across the cut, continuous elsewhere
    c, d = hm.c[0], hm.d
    p, q = c + 1.0 * d + 0.01j * d, c + 1.0 * d - 0.01j * d
    jump = (hm.field(q) - hm.field(p)).imag[0]
    assert abs(abs(jump) - 2 * np.pi) < 0.1


def test_representatives_find_side_classes():
    hm = HomotopyMap(room(), 1 + 2j)
    reps = hm.representatives(1 + 2j, 9 + 2j, k=8)
    words = [w for w, _, _ in reps]
    assert len(set(words)) == len(words) >= 4    # above/below each of 2 holes
    assert [L for _, _, L in reps] == sorted(L for _, _, L in reps)


def test_planner_map_mode_one_candidate_per_class():
    from conformal_nav.panel import PanelPlanner
    gm = room()
    P = PanelPlanner(gmap=gm, homotopy="map", classes=4)
    cands, _, _ = P.plan(1 + 2j, 9 + 2j)
    assert cands[0].ok and P.last_mode in ("map", "warm")
    words = [c.word for c in P.last_classes]
    assert len(words) == len(set(words)) >= 3
    hm = P.homotopy_map(1 + 2j)
    for c in P.last_classes:
        assert hm.word(c.path) == c.word
    assert P.last_classes[0].cost == min(c.cost for c in cands if c.ok)


def test_map_without_holes_has_one_class():
    gm = room(holes=())
    reps = HomotopyMap(gm, 1 + 2j).representatives(1 + 2j, 9 + 2j)
    assert len(reps) == 1 and reps[0][0] == ()
    cands, _, _ = PanelPlanner(gmap=gm, homotopy="map").plan(1 + 2j, 9 + 2j)
    assert cands[0].ok and abs(cands[0].length - 8) < 0.05
