import numpy as np
import pytest

from conformal_nav.coordination import verify
from conformal_nav.multi import MultiRobotPlanner
from conformal_nav.multi_baselines import cbs, independent, orca, prioritized
from tests.test_multi import CROSS, SWAP, hall, open_room

D = 0.4


def kinds(plan, gm):
    return {v.kind for v in verify(plan.robots, D, MultiRobotPlanner(gm).limits, gm)}


def ends_match(plan, tasks):
    tol = plan.stats.get("snap", 0) + 1e-9              # CBS moves the ends to its grid
    return tol < 0.41 and all(abs(r.at(0) - a) < tol and abs(r.at(1e9) - b) < tol
               for r, (a, b) in zip(plan.robots, tasks))


def test_independent_plans_collide():
    gm = open_room()
    plan = independent(MultiRobotPlanner(gm), [(2 + 4j, 10 + 4j), (6 + 0.5j, 6 + 7.5j)])
    assert len(plan.robots) == 2
    both = independent(MultiRobotPlanner(gm), SWAP)
    assert not both.ok and "distance" in kinds(both, gm)


@pytest.mark.parametrize("tasks", [CROSS, SWAP], ids=["cross", "swap"])
def test_prioritized(tasks):
    gm = open_room()
    plan = prioritized(MultiRobotPlanner(gm), tasks)
    assert plan.ok and kinds(plan, gm) == set() and ends_match(plan, tasks)


@pytest.mark.parametrize("tasks", [CROSS, SWAP], ids=["cross", "swap"])
@pytest.mark.parametrize("method", [cbs, orca])
def test_cbs_and_orca(method, tasks):
    gm = open_room()
    plan = method(gm, tasks, D)
    assert plan.ok and ends_match(plan, tasks)
    assert kinds(plan, gm) <= {"acceleration"}


def test_cbs_budget_and_hall():
    gm = hall(1.6)
    assert cbs(gm, SWAP, D, max_nodes=1).reason == "budget"
    plan = cbs(gm, SWAP, D)
    assert plan.ok and kinds(plan, gm) <= {"acceleration"}


@pytest.mark.parametrize("method", [cbs, orca])
def test_cbs_and_orca_around_obstacles(method):
    from tests.test_multi import gmap
    from examples.demo_grid import office
    gm = gmap(office())
    tasks = [(1 + 1.5j, 11 + 4j), (11 + 7j, 1 + 7j)]
    plan = method(gm, tasks, D)
    assert plan.ok, (plan.reason, plan.blocking)
    assert ends_match(plan, tasks) and kinds(plan, gm) <= {"acceleration"}
