import numpy as np

from conformal_nav.relview import folded_fraction, relative_warp, unroll


def test_straight_path_is_identity():
    A, B = 1 + 1j, 5 + 3j
    path = A + (B - A) * np.linspace(0, 1, 30)
    Z, Zw = relative_warp((60, 80), 0.1, 0j, path, A, B)
    assert np.abs(Zw - Z).max() < 1e-9


def test_bent_path_maps_onto_segment():
    A, B = 1 + 2j, 7 + 2j
    t = np.linspace(0, 1, 200)
    path = A + (B - A) * t + 1.0j * np.sin(np.pi * t)          # bump of 1 m
    Z, Zw = relative_warp((40, 80), 0.1, 0j, path, A, B)
    # the node under the top of the bump goes onto the A-B line
    i, j = int(round(3.0 / 0.1)), int(round(4.0 / 0.1))
    assert abs(Zw[i, j].imag - 2.0) < 0.1
    assert folded_fraction(Zw) == 0.0
    assert np.abs(Zw[0] - Z[0]).max() < 1e-12                    # border fixed


def test_unroll_straight():
    path = np.linspace(0, 4, 50) + 1j
    s, n, X, fold = unroll(path, 0.5, 0.05)
    assert abs(s[-1] - 4) < 1e-9 and not fold.any()
    assert np.allclose(X[-1].imag, 1.5) and np.allclose(X[0].imag, 0.5)
