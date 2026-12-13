import numpy as np

from conformal_nav.space3d import (Box, Field3D, Planner3D, Scene, Sphere, path_length, shorten3d,
                                   voxel_astar)

ROOM = Box(np.array([0.0, 0, 0]), np.array([8.0, 6, 4]), room=True)


def test_meshes_outward():
    for o in (Sphere(np.array([1.0, 2, 3]), 0.7), Box(np.array([0.0, 0, 0]), np.array([1.0, 2, 1]))):
        V, F = o.mesh(2) if isinstance(o, Sphere) else o.mesh(0.5)
        T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        c = T.mean(1)
        inside = c - 0.05 * n / np.linalg.norm(n, axis=1, keepdims=True)
        outside = c + 0.05 * n / np.linalg.norm(n, axis=1, keepdims=True)
        assert np.all(o.sdf(outside) > o.sdf(inside))


def test_sphere_is_impermeable():
    s = Sphere(np.array([4.0, 3, 2]), 1.0)
    f = Field3D(Scene([s], ROOM), np.array([1.0, 3, 2]), np.array([7.0, 3, 2]), sphere_subdiv=3)
    d = np.random.default_rng(0).normal(size=(200, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    x = s.c + 1.08 * d
    v = f.velocity(x)
    vn = np.abs((v * d).sum(1)) / np.linalg.norm(v, axis=1)
    assert np.median(vn) < 0.05


def test_plan_around_sphere():
    s = Sphere(np.array([4.0, 3, 2]), 1.0)
    sc = Scene([s], ROOM)
    A, B = np.array([1.0, 3, 2]), np.array([7.0, 3, 2])
    cands, _ = Planner3D(sc, clearance=0.15, n_dirs=48, sphere_subdiv=2).plan(A, B)
    best = cands[0]
    assert best.ok and best.clearance >= 0.15
    assert np.allclose(best.path[0], A) and np.linalg.norm(best.path[-1] - B) < 0.1
    assert path_length(best.path) < 1.3 * 6


def test_shorten3d_keeps_clearance_and_shortens():
    s = Sphere(np.array([4.0, 3, 2]), 1.0)
    sc = Scene([s], ROOM)
    A, B = np.array([1.0, 3, 2]), np.array([7.0, 3, 2])
    best = Planner3D(sc, clearance=0.15, n_dirs=48, sphere_subdiv=2).plan(A, B)[0][0]
    p = shorten3d(best.path, sc, 0.2)
    assert path_length(p) < path_length(best.path)
    from conformal_nav.space3d import resample
    assert sc.sdf(resample(p, 0.01)).min() > 0.19
    # a tighter path with c = 0.5 would be longer than the streamline: kept as is
    assert shorten3d(best.path, sc, 0.5) is best.path


def test_voxel_astar_baseline():
    sc = Scene([Box(np.array([3.5, 0.0, 0.0]), np.array([4.5, 4.5, 4.0]))], ROOM)
    A, B = np.array([1.0, 2, 2]), np.array([7.0, 2, 2])
    p = voxel_astar(sc, A, B, res=0.2, clearance=0.2)
    assert p is not None
    from conformal_nav.space3d import resample
    assert sc.sdf(resample(p, 0.02)).min() > 0.2 - 0.2 / 2      # clearance - res / 2
