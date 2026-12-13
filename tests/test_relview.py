import numpy as np

from conformal_nav.relview import coverage, unroll


def test_unroll_straight():
    path = np.linspace(0, 4, 50) + 1j
    s, n, X, overlap = unroll(path, 0.5, 0.05)
    assert abs(s[-1] - 4) < 1e-9 and not overlap.any()
    assert np.allclose(X[-1].imag, 1.5) and np.allclose(X[0].imag, 0.5)   # n > 0 is left


def test_unroll_arc_true_length_and_overlap():
    th = np.linspace(0, np.pi, 400)
    path = 2 * np.exp(1j * (np.pi - th))                 # half circle r = 2, clockwise
    s, n, X, overlap = unroll(path, 1.0, 0.02, smooth=0.05)
    assert abs(s[-1] - 2 * np.pi) < 1e-3
    mid = len(s) // 2
    # right side (n < 0) faces the centre of a clockwise arc: at n = -1 the point is 1 m from it
    assert abs(abs(X[0, mid]) - 1.0) < 0.02 and not overlap.any()
    s, n, X, overlap = unroll(path, 2.5, 0.02, smooth=0.05)
    assert overlap[0, mid] and not overlap[-1, mid]     # beyond the radius on the inner side


def test_coverage():
    X = np.array([[0.05 + 0.05j, 0.95 + 0.15j]])
    m = coverage((4, 10), 0.1, 0j, X)
    assert m.sum() == 2 and m[0, 0] and m[1, 9]
