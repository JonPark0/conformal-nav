import numpy as np
import pytest

from conformal_nav.coordination import verify
from conformal_nav.grid import GridMap
from conformal_nav.multi import MultiRobotPlanner
from examples.scenarios import room, s1

R = 0.15


def gmap(occ):
    return GridMap(occ, 0.05, robot_radius=R)


def open_room():
    return gmap(room()[0])


def hall(width):
    """Room with a hallway of the given width from x = 3 to 9."""
    occ, xx, yy = room()
    return gmap(occ | ((abs(yy - 4) > width / 2) & (xx > 3) & (xx < 9)))


def split_room():
    occ, xx, _ = room()
    return gmap(occ | (abs(xx - 6) < 0.1))


# ------------------------------------------------------------ options, inputs
def test_options_are_distinct_and_bounded():
    opts = MultiRobotPlanner(open_room()).options(1 + 4j, 11 + 4j)
    assert 3 <= len(opts) <= 6
    assert opts[0].time == min(o.time for o in opts)
    assert all(o.time <= 1.5 * opts[0].time for o in opts)
    mids = [o.path[np.argmin(abs(o.path.real - 6))].imag for o in opts]
    assert min(mids) < 3.8 and max(mids) > 4.2


def test_options_cover_both_sides_of_an_obstacle():
    occ, A, B = s1()
    assert len({o.word for o in MultiRobotPlanner(gmap(occ)).options(A, B)}) >= 2


def test_stationary_robot_has_one_option():
    o, = MultiRobotPlanner(open_room()).options(3 + 3j, 3 + 3j)
    assert o.time == 0 and np.all(o.path == 3 + 3j)


@pytest.mark.parametrize("d", [0.01, 0.06, 0.25])
def test_short_trips(d):
    opts = MultiRobotPlanner(open_room()).options(3 + 3j, 3 + d + 3j)
    assert opts and opts[0].path[0] == 3 + 3j and abs(opts[0].path[-1] - (3 + d + 3j)) < 1e-9


def test_bad_inputs_are_reported():
    p = MultiRobotPlanner(open_room())
    r = p.plan([(2 + 2j, 9 + 2j), (2.1 + 2j, 9 + 5j)])
    assert not r.ok and r.reason == "invalid_input" and r.blocking == (0, 1)
    r = p.plan([(2 + 2j, 9 + 2j), (2 + 5j, 9.1 + 2j)])
    assert r.reason == "invalid_input" and r.blocking == (0, 1)
    for bad in (0j, 50 + 2j, complex(np.nan, 1)):
        r = p.plan([(bad, 9 + 2j)])
        assert r.reason == "invalid_input" and r.blocking == (0,)


def test_unreachable_goal_is_reported():
    r = MultiRobotPlanner(split_room()).plan([(1 + 4j, 2 + 6j), (2 + 2j, 10 + 4j)])
    assert not r.ok and r.reason == "no_path" and r.blocking == (1,) and r.robots == []
