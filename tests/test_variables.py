"""Regression tests for scientific variable metadata."""

import numpy as np

from cops.variables import LEVEL_1_VARIABLES, LEVEL_2_VARIABLES


def test_level1_calculated_area_describes_habit_specific_relation():
    attrs = LEVEL_1_VARIABLES["calcd_area"]["attrs"]

    assert "habit-specific" in attrs["long_name"]
    assert "A = a*D^b" in attrs["description"]
    assert "circumscribing" not in attrs["description"].lower()
    assert "Mitchell (1996)" in attrs["references"]


def test_level1_angle_metadata_distinguishes_normalization():
    fit_comment = LEVEL_1_VARIABLES["fit_angle"]["attrs"]["comment"]
    ellipse_comment = LEVEL_1_VARIABLES["ellipse_angle"]["attrs"]["comment"]

    assert "[0, pi)" in fit_comment
    assert "not normalized" in ellipse_comment
    assert "-3*pi/4 to 3*pi/4" in ellipse_comment


def test_level2_sample_time_and_volume_are_unconditional_outputs():
    assert "conditional" not in LEVEL_2_VARIABLES["active_sample_time"]["attrs"]
    assert "conditional" not in LEVEL_2_VARIABLES["sample_vol"]["attrs"]


def test_level2_overload_correction_status_metadata():
    status = LEVEL_2_VARIABLES["overload_correction_status"]

    assert status["dtype"] == np.uint8
    np.testing.assert_array_equal(status["attrs"]["flag_values"], [0, 1, 2, 3])
    assert status["attrs"]["flag_meanings"] == (
        "native_flag inferred_flag "
        "unavailable_or_incomplete_nominal_assumed "
        "unavailable_or_incomplete_invalid"
    )
