import numpy as np
import pytest

from conformal_nav.coordination import verify
from conformal_nav.grid import GridMap
from conformal_nav.multi import MultiRobotPlanner
from conformal_nav.speed import Limits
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


def lane(width):
    """Dead-end lane over the whole map: nowhere to let another robot pass."""
    occ, _, yy = room()
    return gmap(occ | (abs(yy - 4) > width / 2))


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


# ------------------------------------------------------------ whole plans
SWAP = [(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j)]
CROSS = [(1 + 4j, 11 + 4j), (6 + 1j, 6 + 7j)]


def check(p, plan, tasks):
    assert plan.ok, (plan.reason, plan.blocking)
    assert verify(plan.robots, 2 * p.radius + p.margin, p.limits, p.gmap) == []
    assert len(plan.robots) == len(tasks)
    for r, (a, b) in zip(plan.robots, tasks):
        assert abs(r.at(0) - a) < 1e-9 and abs(r.at(1e9) - b) < 1e-9


@pytest.mark.parametrize("tasks", [
    [],
    [(1 + 4j, 11 + 4j)],
    CROSS,
    SWAP,
    [(1 + 4j, 11 + 4j), (4 + 4j, 4 + 7j)],            # start on another path
    [(1 + 4j, 11 + 4j), (6 + 4j, 6 + 4j)],            # parked robot on the line
], ids=["none", "one", "cross", "swap", "start_on_path", "parked"])
def test_open_room(tasks):
    p = MultiRobotPlanner(open_room())
    check(p, p.plan(tasks), tasks)


@pytest.mark.parametrize("width", [1.6, 0.7])        # pass inside; wait in the room at the end
def test_swap_through_a_hall(width):
    p = MultiRobotPlanner(hall(width))
    check(p, p.plan(SWAP), SWAP)


def test_swap_in_a_one_robot_lane_fails_safely():
    r = MultiRobotPlanner(lane(0.7)).plan(SWAP)
    assert not r.ok and r.reason == "no_schedule" and r.blocking == (0, 1) and r.robots == []


def test_same_input_same_plan():
    tasks = SWAP + [(6 + 1j, 6 + 7j)]
    a, b = (MultiRobotPlanner(open_room()).plan(tasks) for _ in range(2))
    assert a.ok and all(np.array_equal(x.t, y.t) for x, y in zip(a.robots, b.robots))


def test_node_budget_is_reported():
    r = MultiRobotPlanner(open_room(), max_nodes=1).plan(SWAP)
    assert not r.ok and r.reason == "budget" and r.blocking == (0, 1)


def test_eight_robots_cross_one_point():
    a = np.exp(2j * np.pi * np.arange(8) / 8)
    tasks = [(6 + 4j + 3.3 * z, 6 + 4j - 3.3 * z) for z in a]
    p = MultiRobotPlanner(open_room())
    check(p, p.plan(tasks), tasks)


@pytest.mark.parametrize("tasks", [SWAP, CROSS, SWAP + [(6 + 1j, 6 + 7j)]], ids=["swap", "cross", "three"])
def test_speed_optimisation_is_never_worse(tasks):
    gm = open_room()
    plans = []
    for opt in (False, True):
        p = MultiRobotPlanner(gm, speed_opt=opt)
        plans.append(p.plan(tasks))
        check(p, plans[-1], tasks)
    assert plans[1].stats["objective"] <= plans[0].stats["objective"] + 1e-6


def test_speed_search_solves_what_start_delays_cannot():
    """Robot 1 starts and ends on the path of robot 0: it must leave first, yet
    arrive after robot 0 has passed. Waiting at the start does not do that."""
    for speed_opt in (False, True):
        p = MultiRobotPlanner(open_room(), speed_opt=speed_opt)
        clear = p._system(1 + 4j)[2]
        a = p._option(np.array([1 + 4j, 11 + 4j]), clear, [], 0.0)
        x = np.linspace(0, 1, 100)
        b = p._option(4 + 4 * x + 1j * (4 + np.sin(np.pi * x)), clear, [], 0.0)
        plan = p._search([[a], [b]])
        assert plan.ok == speed_opt
        if plan.ok:
            check(p, plan, [(1 + 4j, 11 + 4j), (4 + 4j, 8 + 4j)])
            assert plan.stats["speed_nodes"] > 0
        else:
            assert plan.reason == "no_schedule"


def test_joint_refinement_never_makes_the_plan_worse():
    tasks = SWAP + [(6 + 1j, 6 + 7j)]
    p = MultiRobotPlanner(open_room(), joint=True)
    plan = p.plan(tasks)
    check(p, plan, tasks)
    assert plan.stats["objective"] < plan.stats["objective_before_joint"]


def test_joint_refinement_keeps_the_homotopy_class():
    occ, A, B = s1()
    tasks = [(A, B), (B, A)]
    before = MultiRobotPlanner(gmap(occ)).plan(tasks)
    p = MultiRobotPlanner(gmap(occ), joint=True)
    after = p.plan(tasks)
    check(p, after, tasks)
    assert after.stats["objective_before_joint"] == before.stats["objective"]
    for x, y in zip(before.options, after.options):
        assert x.word == y.word and np.array_equal(np.sign(x.gammas), np.sign(y.gammas))


def test_joint_refinement_with_stationary_and_short_trips():
    tasks = [(1 + 4j, 11 + 4j), (6 + 4j, 6 + 4j), (3 + 2j, 3.1 + 2j)]
    p = MultiRobotPlanner(open_room(), joint=True)
    check(p, p.plan(tasks), tasks)


@pytest.mark.parametrize("name,n", [("C1", 2), ("C1", 4), ("C1", 8), ("C2", 2), ("C3", 4), ("C3", 12),
                                    ("C4", 2), ("C4", 20), ("C5", 2)])
def test_evaluation_scenarios_are_valid_and_repeatable(name, n):
    from examples.multi_robot import scenario
    gm, tasks = scenario(name, n, 0)
    assert len(tasks) == n and scenario(name, n, 0)[1] == tasks
    p = MultiRobotPlanner(gm)
    assert p._check_input(tasks) == ()
    assert all(p._planner._label(a) == p._planner._label(b) for a, b in tasks)


@pytest.mark.parametrize("kw", [dict(radius=np.nan), dict(margin=np.nan), dict(radius=-1), dict(ds=0),
                                dict(ds=-0.1), dict(limits=Limits(v_min=0)), dict(limits=Limits(a_brake=0)),
                                dict(limits=Limits(v_max=np.nan))], ids=str)
def test_invalid_parameters_are_rejected(kw):
    with pytest.raises(ValueError):
        MultiRobotPlanner(open_room(), **kw)


def test_robots_that_do_not_meet_are_not_widened():
    plan = MultiRobotPlanner(open_room()).plan([(1 + 1.5j, 11 + 1.5j), (1 + 6.5j, 11 + 6.5j)])
    assert plan.ok and plan.stats["widened"] == ()


def test_candidates_are_widened_when_the_first_ones_cannot_pass():
    """Head on in an open room: the single best paths coincide."""
    p = MultiRobotPlanner(open_room())
    tasks = [(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j)]
    assert not p._search([p._base(a, b)[0] for a, b in tasks]).ok
    plan = p.plan(tasks)
    assert plan.ok and plan.stats["widened"] == (0, 1)


def test_failure_is_reported_only_after_widening():
    p = MultiRobotPlanner(open_room(), max_nodes=1)
    plan = p.plan([(1 + 4j, 11 + 4j), (11 + 4j, 1 + 4j)])
    assert not plan.ok and plan.reason == "budget" and plan.stats["widened"] == (0, 1)


def test_workers_do_not_change_the_plan():
    tasks = CROSS + [(2 + 2j, 10 + 6j)]
    a = MultiRobotPlanner(open_room(), joint=True).plan(tasks)
    b = MultiRobotPlanner(open_room(), joint=True, workers=3).plan(tasks)
    assert a.ok and b.ok
    for x, y in zip(a.robots, b.robots):
        assert np.array_equal(x.path, y.path) and np.array_equal(x.t, y.t)


@pytest.mark.parametrize("n", [0, -1, 1.5])
def test_invalid_workers_are_rejected(n):
    with pytest.raises(ValueError):
        MultiRobotPlanner(open_room(), workers=n)


def test_more_candidates_for_late_robots_never_make_the_plan_worse(monkeypatch):
    tasks = [(2 + 2j, 10 + 6j), (2 + 6j, 10 + 2j), (6 + 1j, 6 + 7j)]
    p = MultiRobotPlanner(open_room())
    with_step = p.plan(tasks)
    check(p, with_step, tasks)
    monkeypatch.setattr("conformal_nav.multi.LATE", np.inf)
    without = p.plan(tasks)
    assert set(with_step.stats["widened"]) > set(without.stats["widened"])
    assert with_step.stats["objective"] <= without.stats["objective"] + 1e-9
