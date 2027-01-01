import numpy as np

from conformal_nav.coordination import (Precedence, Trajectory, find_conflicts, holds, make_track,
                                        optimise_speed, schedule_objective, start_delays, verify)
from conformal_nav.grid import GridMap
from conformal_nav.speed import Limits

LIM = Limits()


def open_space(z):
    return np.full(len(z), 10.0)


def line(a, b):
    return make_track(np.array([a, b], complex), open_space, LIM)


def traj(a, b, t0, t1):
    return Trajectory(np.array([a, b], complex), np.array([t0, t1], float), np.array([1.0]))


def kinds(violations):
    return {v.kind for v in violations}


# ------------------------------------------------------------ tracks, verification
def test_solo_track_obeys_limits():
    tr = line(0, 10)
    assert len(tr.u_solo) == 100 and np.all(tr.u_solo >= tr.u_min - 1e-9)
    assert verify([tr.trajectory()], 0.4, LIM) == []
    assert 11.6 < tr.times[-1] < 13.0


def test_curved_track_obeys_limits():
    a = np.linspace(0, np.pi, 300)
    tr = make_track(0.6 * np.exp(1j * a), open_space, LIM)
    assert verify([tr.trajectory()], 0.4, LIM) == []
    assert np.median(1 / tr.u_solo) < 0.65           # sqrt(a_lat / kappa) = 0.6 m/s


def test_short_and_zero_length_tracks():
    tr = line(0, 0.03)
    assert np.isfinite(tr.times[-1]) and tr.times[-1] > 0
    assert verify([tr.trajectory()], 0.4, LIM) == []
    still = line(1j, 1j)
    assert np.all(still.times == 0) and np.all(still.points == 1j)


def test_verify_finds_collision_between_nodes():
    bad = verify([traj(-5, 5, 0, 10), traj(-5j, 5j, 0, 10)], 0.4, LIM)
    hit = [v for v in bad if v.kind == "distance"]
    assert hit and hit[0].robots == (0, 1) and abs(hit[0].time - 5) < 1e-6 and hit[0].value < 1e-9


def test_verify_counts_waiting_and_parked_robots():
    parked = traj(0, 0, 0, 0)
    assert "distance" in kinds(verify([parked, traj(-5, 5, 20, 30)], 0.4, LIM))
    assert "distance" in kinds(verify([traj(-5, 0, 0, 10), traj(5j, -5j, 50, 60)], 0.4, LIM))
    assert "distance" in kinds(verify([traj(0, 5, 50, 60), traj(-5j, 5j, 0, 10)], 0.4, LIM))


def test_verify_map_speed_and_acceleration():
    occ = np.zeros((40, 80), bool)
    occ[:, 40] = True                                 # wall at x = 2
    gm = GridMap(occ, 0.05)
    assert "map" in kinds(verify([traj(1 + 1j, 3 + 1j, 0, 10)], 0.4, LIM, gm))
    assert "map" not in kinds(verify([traj(0.5 + 1j, 1.5 + 1j, 0, 10)], 0.4, LIM, gm))
    assert "speed" in kinds(verify([traj(0, 10, 0, 5)], 0.4, LIM))
    p = np.array([0, 0.1, 0.2, 0.3, 0.4], complex)
    jump = Trajectory(p, np.cumsum([0, 0.7, 0.5, 0.1, 0.5]), np.ones(4))
    assert "acceleration" in kinds(verify([jump], 0.4, LIM))


def test_trajectory_position_is_clamped():
    t = traj(0, 10, 2, 12)
    assert t.at(0) == 0 and abs(t.at(7) - 5) < 1e-12 and t.at(99) == 10


# ------------------------------------------------------------ conflicts, start delays
def test_crossing_is_one_conflict_and_delay_is_safe():
    a, b = line(-5, 5), line(-5j, 5j)
    c, = find_conflicts(a, b, 0.5)
    for precs, late in ((c.i_first, 1), (c.j_first, 0)):
        d = start_delays([a.times, b.times], precs)
        assert d[1 - late] == 0 and 0 < d[late] < 3
        T = [a.times + d[0], b.times + d[1]]
        assert holds(precs, T)
        assert verify([a.trajectory(T[0]), b.trajectory(T[1])], 0.4, LIM) == []
    assert not holds(c.i_first, [a.times, b.times])


def test_following_does_not_wait_for_the_whole_lane():
    a, b = line(0, 10), line(-1, 9)
    c, = find_conflicts(a, b, 0.5)
    assert c.j_first is None                          # a's start blocks b
    d = start_delays([a.times, b.times], c.i_first)
    assert d[1] < 2
    assert verify([a.trajectory(a.times + d[0]), b.trajectory(b.times + d[1])], 0.4, LIM) == []


def test_parked_goal_must_be_passed_first():
    c, = find_conflicts(line(0, 5), line(5 - 5j, 5 + 5j), 0.5)
    assert c.i_first is None and c.j_first is not None


def test_head_on_in_one_lane_has_no_order():
    c, = find_conflicts(line(0, 5), line(5, 0), 0.5)
    assert c.i_first is None and c.j_first is None


def test_disjoint_paths_and_positive_cycle():
    assert find_conflicts(line(0, 5), line(3j, 5 + 3j), 0.5) == []
    t = line(0, 10).times
    assert start_delays([t, t], [Precedence(1, 19, 0, 10), Precedence(0, 89, 1, 80)]) is None


def test_orders_are_safe_on_random_crossings():
    rng = np.random.default_rng(1)
    n = 0
    for _ in range(60):
        z = rng.uniform(0, 6, 8)
        a, b = line(z[0] + 1j * z[1], z[2] + 1j * z[3]), line(z[4] + 1j * z[5], z[6] + 1j * z[7])
        cs = find_conflicts(a, b, 0.5, 0, 1)
        if len(cs) != 1:
            continue
        for precs in (cs[0].i_first, cs[0].j_first):
            if precs is not None:
                d = start_delays([a.times, b.times], precs)
                T = [a.times + d[0], b.times + d[1]]
                assert verify([a.trajectory(T[0]), b.trajectory(T[1])], 0.4, LIM) == []
                n += 1
    assert n > 10


# ------------------------------------------------------------ speed optimisation
def safe(tracks, sched):
    return verify([t.trajectory(x) for t, x in zip(tracks, sched.times)], 0.4, LIM) == []


def test_speed_solves_what_start_delays_cannot():
    tr = [line(0, 10), line(3j, 10 + 3j)]
    precs = [Precedence(1, 19, 0, 10), Precedence(0, 89, 1, 80)]
    assert start_delays([t.times for t in tr], precs) is None
    s = optimise_speed(tr, precs, LIM)
    assert holds(precs, s.times, 1e-5)
    assert sum(t[-1] for t in s.times) < 28.5
    assert safe(tr, s)


def test_objective_is_not_worse_than_start_delays():
    a, b = line(-5, 5), line(-5j, 5j)
    precs = find_conflicts(a, b, 0.5)[0].i_first
    d = start_delays([a.times, b.times], precs)
    base = schedule_objective([a, b], [a.times + d[0], b.times + d[1]])
    s = optimise_speed([a, b], precs, LIM)
    assert s.objective <= base + 1e-6 and safe([a, b], s) and holds(precs, s.times, 1e-5)
    assert abs(s.objective - schedule_objective([a, b], s.times)) < 1e-9


def test_impossible_precedence_cycle_returns_none():
    tr = [line(0, 10), line(3j, 10 + 3j)]
    assert optimise_speed(tr, [Precedence(0, 99, 1, 0), Precedence(1, 99, 0, 0)], LIM) is None


def test_speed_handles_short_and_stationary_robots():
    tr = [line(0, 0), line(3j, 0.05 + 3j), line(5j, 0.15 + 5j)]
    s = optimise_speed(tr, [], LIM)
    assert safe(tr, s) and s.times[0][-1] == 0


def test_verify_fails_closed_on_undefined_distance():
    assert "distance" in kinds(verify([line(0, 5).trajectory(), line(5, 0).trajectory()], np.nan, LIM))
