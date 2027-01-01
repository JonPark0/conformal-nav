import numpy as np

from conformal_nav.coordination import Trajectory, make_track, verify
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
