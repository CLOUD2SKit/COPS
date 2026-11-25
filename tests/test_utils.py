# test_utils.py

"""
Unit tests for cops.utils functions.
"""

import numpy as np
import pytest
from cops.utils import (
    reconstruct_psd,
    combine_reconstructed_psd,
    calculate_effective_diameter
)


def test_reconstruct_psd_1d():
    # Constant distribution n(D) = 1.0 on bins [0, 10] and [10, 20]
    bin_edges_old = np.array([0.0, 10.0, 20.0])
    nD_old = np.array([1.0, 1.0])

    # Reconstruct onto a new bin [5, 15]
    bin_edges_new = np.array([5.0, 15.0])
    nD_new = reconstruct_psd(bin_edges_old, nD_old, bin_edges_new)

    # Overlaps [5, 10] (width 5, density 1.0) and [10, 15] (width 5, density 1.0)
    # Total particles in bin = 5*1.0 + 5*1.0 = 10.0. Bin width = 10.0.
    # Reconstructed n(D) = 10.0 / 10.0 = 1.0.
    assert nD_new.shape == (1,)
    assert pytest.approx(nD_new[0]) == 1.0


def test_reconstruct_psd_out_of_bounds_clamping():
    bin_edges_old = np.array([0.0, 10.0, 20.0])
    nD_old = np.array([1.0, 1.0])

    # Reconstruct onto bins that go outside the original domain
    bin_edges_new = np.array([-5.0, 0.0, 5.0, 20.0, 25.0])
    nD_new = reconstruct_psd(bin_edges_old, nD_old, bin_edges_new)

    # Bin [-5, 0] is outside (left): should have density 0.0
    assert pytest.approx(nD_new[0]) == 0.0
    # Bin [0, 5] is inside: should have density 1.0
    assert pytest.approx(nD_new[1]) == 1.0
    # Bin [20, 25] is outside (right): should have density 0.0
    assert pytest.approx(nD_new[3]) == 0.0


def test_reconstruct_psd_2d_shape_and_nan_propagation():
    bin_edges_old = np.array([0.0, 10.0, 20.0])
    # 2D time series of PSDs: Row 0 is valid, Row 1 has a NaN
    nD_old = np.array([
        [1.0, 2.0],
        [1.0, np.nan]
    ])
    bin_edges_new = np.array([0.0, 5.0, 15.0, 20.0])

    nD_new = reconstruct_psd(bin_edges_old, nD_old, bin_edges_new)

    # Shape check: (T, M) -> (2, 3)
    assert nD_new.shape == (2, 3)

    # Verify first row is successfully reconstructed (no NaNs)
    assert not np.isnan(nD_new[0]).any()

    # Verify second row (which had a NaN) has all NaNs in output
    assert np.isnan(nD_new[1]).all()


def test_combine_reconstructed_psd_1d():
    sd_1 = np.array([10.0, 20.0, 30.0, 40.0])
    sd_2 = np.array([1.0, 2.0, 3.0, 4.0])
    bin_mid = np.array([0.5, 1.5, 2.5, 3.5])

    # Overlap range [1.0, 3.0]
    sd_combined = combine_reconstructed_psd(sd_1, sd_2, bin_mid, 1.0, 3.0)

    # Expected:
    # 0.5 < 1.0 -> sd_1[0] = 10.0
    # 1.5 in [1, 3] -> mean(20, 2) = 11.0
    # 2.5 in [1, 3] -> mean(30, 3) = 16.5
    # 3.5 > 3.0 -> sd_2[3] = 4.0
    expected = np.array([10.0, 11.0, 16.5, 4.0])
    np.testing.assert_allclose(sd_combined, expected)


def test_combine_reconstructed_psd_2d():
    sd_1 = np.array([
        [10.0, 20.0, 30.0, 40.0],
        [100.0, 200.0, 300.0, 400.0]
    ])
    sd_2 = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [10.0, 20.0, 30.0, 40.0]
    ])
    bin_mid = np.array([0.5, 1.5, 2.5, 3.5])

    sd_combined = combine_reconstructed_psd(sd_1, sd_2, bin_mid, 1.0, 3.0)

    assert sd_combined.shape == (2, 4)

    # Row 0 check
    np.testing.assert_allclose(sd_combined[0], np.array([10.0, 11.0, 16.5, 4.0]))

    # Row 1 check
    # 0.5 < 1.0 -> sd_1[1, 0] = 100.0
    # 1.5 in [1, 3] -> mean(200, 20) = 110.0
    # 2.5 in [1, 3] -> mean(300, 30) = 165.0
    # 3.5 > 3.0 -> sd_2[1, 3] = 40.0
    np.testing.assert_allclose(sd_combined[1], np.array([100.0, 110.0, 165.0, 40.0]))


def test_calculate_effective_diameter_1d():
    bin_edges = np.array([0.0, 10.0, 20.0])
    nD = np.array([1.0, 1.0])

    # bin_mid = [5.0, 15.0]
    # dD = [10.0, 10.0]
    # N_per_bin = [10.0, 10.0]
    # moment_2 = 10.0 * 25.0 + 10.0 * 225.0 = 2500.0
    # moment_3 = 10.0 * 125.0 + 10.0 * 3375.0 = 35000.0
    # Deff = 35000.0 / 2500.0 = 14.0
    Deff = calculate_effective_diameter(bin_edges, nD)
    assert pytest.approx(Deff) == 14.0


def test_calculate_effective_diameter_2d():
    bin_edges = np.array([0.0, 10.0, 20.0])
    nD = np.array([
        [1.0, 1.0],
        [2.0, 2.0]
    ])

    Deff = calculate_effective_diameter(bin_edges, nD)
    assert Deff.shape == (2,)
    # Deff is a ratio of moments, so scaling the distribution uniformly
    # should yield the same effective diameter.
    assert pytest.approx(Deff[0]) == 14.0
    assert pytest.approx(Deff[1]) == 14.0


def test_calculate_effective_diameter_empty_distribution():
    bin_edges = np.array([0.0, 10.0, 20.0])
    nD = np.array([0.0, 0.0])

    # moment_2 is 0.0. Should return NaN instead of raising ZeroDivisionError.
    Deff = calculate_effective_diameter(bin_edges, nD)
    assert np.isnan(Deff)
