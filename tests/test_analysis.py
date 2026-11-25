import unittest
from unittest.mock import patch
import re

import cv2
import numpy as np
import xarray as xr
from cops.analysis import (
    min_enclosing_circle,
    max_interior_circle,
    get_circle_diameters,
    min_enclosing_rotated_rectangle,
    fit_ellipse,
    min_volume_ellipse,
    min_enclosing_ellipse,
    particle_perimeter,
    calculate_particle_morphology,
    holroyd,
    scan_slice,
    mask_start_end,
    is_it_hollow,
    correct_spherical_poisson_spot,
    get_particle_parameters,
    calculate_particle_bulk_properties,
    apply_quality_control_InterArrivalTime,
    get_particle_masks,
    calculate_sample_area,
    calculate_sample_volume,
    normalize_and_calculate_concentrations,
    size_distribution_process_group,
    _allocate_overload_dead_time,
    _propagate_overload_flag,
)


SYNTHETIC_CONFIG_CONTENT = """[particle_image_processing]
particle_mask = 0
iRectEllipse = 0
iCalcAllDiodeStats = 0
tasMax = 150.0

[particle_size_distribution]
bin_edges = np.arange(0.005, 2.565, 0.01)
armdst = 70.0
SAmethod = 0
diameter_choice = 1
applyIntArrThresh = 0
defaultIntArrThresh = 1e-5
reaccptShatrs = 0
reaccptD = 50.0
reaccptMaxIAT = 1e-4
iCreateAspectRatio = 0
iCreateBad = 0
accepted_codes = ['0']
"""


def test_calculate_sample_area_dof_constant_defaults_and_override():
    bin_centers = np.array([0.1])
    common = dict(
        res=10.0,
        arm_distance=1000.0,
        num_diodes=128,
        sa_method=0,
        laser_wavelength=680.0,
    )
    radius = bin_centers / 2.0
    effective_width = common['num_diodes'] * common['res'] * 1e-3
    lambda_mm = common['laser_wavelength'] * 1e-6

    spec_default = calculate_sample_area(bin_centers, probe_type=2, **common)
    general_default = calculate_sample_area(bin_centers, probe_type=0, **common)
    custom = calculate_sample_area(bin_centers, probe_type=2, DoFConstant=5.5, **common)

    np.testing.assert_allclose(spec_default, 2 * 8.12 * radius**2 / lambda_mm * effective_width)
    np.testing.assert_allclose(general_default, 2 * 3.0 * radius**2 / lambda_mm * effective_width)
    np.testing.assert_allclose(custom, 2 * 5.5 * radius**2 / lambda_mm * effective_width)

    with np.testing.assert_raises_regex(ValueError, "DoFConstant must be a finite positive number"):
        calculate_sample_area(bin_centers, probe_type=2, DoFConstant=-1.0, **common)


def test_calculate_sample_volume_warns_for_all_missing_tas(cops_caplog):
    with cops_caplog.at_level("WARNING", logger="cops.analysis"):
        _, _, sample_volume, _, _ = calculate_sample_volume(
            np.array([0.0, 0.1]),
            xr.DataArray([0.0, 0.01], dims="particle"),
            xr.DataArray([np.nan, np.nan], dims="particle"),
            tasMax=150.0,
            res=25.0,
            arm_distance=100.0,
            num_diodes=64,
            sa_method=0,
            probe_type=2,
        )

    assert "All TAS values are missing for this segment" in cops_caplog.text
    assert np.isnan(sample_volume).all()


def test_invalid_sample_volume_propagates_to_normalized_science():
    def make_distribution():
        return {
            'count': np.array([2.0, 1.0]),
            'count_AreaR': np.array([2.0, 1.0]),
            'HabitSD': np.array([[2.0, 0.0], [1.0, 0.0]]),
            'HabitMSD': np.array([[4.0, 0.0], [1.0, 0.0]]),
            'area': np.array([3.0, 1.0]),
            'partarea': np.array([3.0, 1.0]),
            'iwc': np.array([4.0, 1.0]),
            'iwcbl': np.array([4.0, 1.0]),
            'vt': np.array([2.0, 1.0]),
            'pr': np.array([1.0, 0.5]),
            'area_dist2': np.array([[2.0, 0.0], [1.0, 0.0]]),
            'mean_ar1': np.array([0.5, 0.6]),
            'mean_aspect_rect': np.zeros(2),
            'mean_aspect_elli': np.zeros(2),
        }

    for invalid_volume in (np.nan, 0.0):
        result = normalize_and_calculate_concentrations(
            make_distribution(),
            np.full(2, invalid_volume),
            np.array([0.1, 0.1]),
            iCreateAspectRatio=0,
        )

        for key in (
            'n_D', 'n_Deq', 'area', 'conc_areaDist', 'partarea', 'iwc',
            'iwcbl', 'pr', 'HabitSD', 'HabitMSD',
        ):
            assert np.isnan(result[key]).all(), key
        assert np.isnan(result['conc'])
        assert np.isnan(result['re'])
        np.testing.assert_array_equal(result['particle_count'], [2.0, 1.0])


def test_normalization_integrates_only_bins_with_valid_sample_volume():
    dist = {
        'count': np.array([2.0, 100.0]),
        'count_AreaR': np.array([2.0, 100.0]),
        'HabitSD': np.zeros((2, 1)),
        'HabitMSD': np.zeros((2, 1)),
        'area': np.array([3.0, 100.0]),
        'partarea': np.array([3.0, 100.0]),
        'iwc': np.array([4.0, 100.0]),
        'iwcbl': np.array([4.0, 100.0]),
        'vt': np.array([2.0, 1.0]),
        'pr': np.array([1.0, 100.0]),
        'area_dist2': np.zeros((2, 1)),
        'mean_ar1': np.array([0.5, 0.6]),
        'mean_aspect_rect': np.zeros(2),
        'mean_aspect_elli': np.zeros(2),
    }

    result = normalize_and_calculate_concentrations(
        dist,
        np.array([10.0, 0.0]),
        np.array([0.1, 0.1]),
        iCreateAspectRatio=0,
    )

    assert result['n_D'][0] == 2.0
    assert np.isnan(result['n_D'][1])
    assert result['conc'] == 0.2
    assert result['re'] > 0.0


def test_size_distribution_worker_debug_includes_utc_timestamp(cops_caplog):
    with patch("cops.analysis.size_distribution_segment", return_value="processed"):
        with cops_caplog.at_level("DEBUG", logger="cops.analysis"):
            result = size_distribution_process_group((42, object()))

    messages = [
        record.getMessage()
        for record in cops_caplog.records
        if "processing group 42" in record.getMessage()
    ]
    assert len(messages) == 1
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6} "
        r"- Worker PID \d+ processing group 42",
        messages[0],
    )
    assert result == ("processed", 42)


def test_calculate_sample_volume_uses_mean_tas_and_active_time():
    _, sample_area, sample_volume, _, active_time = calculate_sample_volume(
        np.array([0.0, 0.1]),
        xr.DataArray([0.1, 0.2], dims="particle"),
        xr.DataArray([100.0, 200.0], dims="particle"),
        tasMax=150.0,
        res=25.0,
        arm_distance=100.0,
        num_diodes=64,
        sa_method=0,
        probe_type=2,
    )

    expected_air_path = np.mean([100.0, 200.0]) * 1.0
    assert active_time == 1.0
    np.testing.assert_allclose(sample_volume, sample_area * expected_air_path)


def test_calculate_sample_volume_subtracts_overload_dead_time():
    _, sample_area, sample_volume, _, active_time = calculate_sample_volume(
        np.array([0.0, 0.1]),
        xr.DataArray([0.1, 0.25], dims="particle"),
        xr.DataArray([100.0, 200.0], dims="particle"),
        tasMax=150.0,
        res=25.0,
        arm_distance=100.0,
        num_diodes=64,
        sa_method=0,
        probe_type=2,
        overload_flag=xr.DataArray([0, 1], dims="particle"),
        time_interval_sec=1.0,
    )

    assert active_time == 0.75
    np.testing.assert_allclose(
        sample_volume,
        sample_area * np.mean([100.0, 200.0]) * active_time,
    )


def test_allocate_overload_dead_time_across_output_intervals():
    ds = xr.Dataset(
        {
            'time_sec': ('particle', [0, 0, 1, 1]),
            'time_ns': (
                'particle',
                [200_000_000, 600_000_000, 200_000_000, 500_000_000],
            ),
            'InterArrivalTime': ('particle', [0.0, 0.4, 0.6, 0.3]),
            'overload_flag': ('particle', [0, 1, 1, 1]),
        }
    )

    prepared = _allocate_overload_dead_time(
        ds.groupby('time_sec'), time_interval_sec=1.0
    )
    dead_time = np.array([
        group['_overload_dead_time'].item() for _, group in prepared
    ])
    status = np.array([
        group['_overload_correction_status'].item() for _, group in prepared
    ])

    # Group 0 contains 0.4 s internally plus 0.4 s from the boundary interval
    # [0.6, 1.2]. Group 1 receives the remaining 0.2 s plus 0.3 s internally.
    np.testing.assert_allclose(dead_time, [0.8, 0.5])
    np.testing.assert_array_equal(status, [0, 0])


def test_allocate_overload_dead_time_matches_interval_overlap_oracle():
    rng = np.random.default_rng(20260723)
    particle_ticks = np.sort(
        rng.integers(0, 20_000_000_000, size=200, dtype=np.int64)
    )
    particle_time = particle_ticks * 1e-9
    iat = np.diff(particle_time, prepend=particle_time[0])
    flags = rng.integers(0, 2, size=particle_time.size, dtype=np.uint8)

    ds = xr.Dataset(
        {
            'time_sec': ('particle', particle_ticks // 1_000_000_000),
            'time_ns': ('particle', particle_ticks % 1_000_000_000),
            'InterArrivalTime': ('particle', iat),
            'overload_flag': ('particle', flags),
        }
    )
    time_interval_sec = 2.0
    group_key = (
        ds['time_sec'] // int(time_interval_sec)
    ) * int(time_interval_sec)
    prepared = _allocate_overload_dead_time(
        ds.groupby(group_key), time_interval_sec
    )
    actual = np.array([
        group['_overload_dead_time'].item() for _, group in prepared
    ])
    group_starts = np.unique(group_key.values.astype(np.float64))
    expected = np.zeros(group_starts.size, dtype=np.float64)
    for index in np.flatnonzero(flags == 1):
        interval_stop = particle_time[index]
        interval_start = interval_stop - iat[index]
        overlap = np.minimum(
            interval_stop,
            group_starts + time_interval_sec,
        )
        overlap -= np.maximum(interval_start, group_starts)
        expected += np.maximum(overlap, 0.0)

    np.testing.assert_allclose(
        actual,
        np.clip(expected, 0.0, time_interval_sec),
        atol=1e-12,
    )


def test_allocate_overload_dead_time_excludes_interval_ending_on_boundary():
    ds = xr.Dataset(
        {
            'time_sec': ('particle', [0, 1]),
            'time_ns': ('particle', [500_000_000, 0]),
            'InterArrivalTime': ('particle', [0.1, 0.5]),
            'overload_flag': ('particle', [0, 1]),
        }
    )

    prepared = _allocate_overload_dead_time(
        ds.groupby('time_sec'), time_interval_sec=1.0
    )

    np.testing.assert_allclose(
        [group['_overload_dead_time'].item() for _, group in prepared],
        [0.5, 0.0],
    )


def test_allocate_overload_dead_time_rejects_nonconsecutive_boundary_iat():
    ds = xr.Dataset(
        {
            'time_sec': ('particle', [0, 1]),
            'time_ns': ('particle', [600_000_000, 200_000_000]),
            'InterArrivalTime': ('particle', [0.0, 0.8]),
            'overload_flag': ('particle', [0, 1]),
        }
    )

    with np.testing.assert_raises_regex(
        ValueError, "must begin at the preceding particle timestamp"
    ):
        _allocate_overload_dead_time(
            ds.groupby('time_sec'), time_interval_sec=1.0
        )


def test_allocate_overload_dead_time_reports_inferred_source_status():
    ds = xr.Dataset(
        {
            'time_sec': ('particle', [0]),
            'time_ns': ('particle', [500_000_000]),
            'InterArrivalTime': ('particle', [0.0]),
            'overload_flag': ('particle', [0]),
        }
    )
    ds['overload_flag'].attrs['source'] = 'inferred_from_buffer_index'

    prepared = _allocate_overload_dead_time(
        ds.groupby('time_sec'), time_interval_sec=1.0
    )

    assert prepared[0][1]['_overload_correction_status'].item() == 1


def test_allocate_overload_dead_time_assumes_nominal_for_missing_status(cops_caplog):
    ds = xr.Dataset(
        {
            'time_sec': ('particle', [0, 1]),
            'time_ns': ('particle', [500_000_000, 200_000_000]),
            'InterArrivalTime': ('particle', [0.1, 0.7]),
            'overload_flag': ('particle', [0, 255]),
        }
    )

    with cops_caplog.at_level("WARNING", logger="cops.analysis"):
        prepared = _allocate_overload_dead_time(
            ds.groupby('time_sec'), time_interval_sec=1.0
        )

    np.testing.assert_allclose(
        [group['_overload_dead_time'].item() for _, group in prepared],
        [0.0, 0.0],
    )
    np.testing.assert_array_equal(
        [group['_overload_correction_status'].item() for _, group in prepared],
        [2, 2],
    )
    assert "nominal sample time is assumed for missing portions" in cops_caplog.text


def test_allocate_overload_dead_time_invalidates_missing_status(cops_caplog):
    ds = xr.Dataset(
        {
            'time_sec': ('particle', [0, 1]),
            'time_ns': ('particle', [500_000_000, 200_000_000]),
            'InterArrivalTime': ('particle', [0.1, 0.7]),
            'overload_flag': ('particle', [0, 255]),
        }
    )

    with cops_caplog.at_level("WARNING", logger="cops.analysis"):
        prepared = _allocate_overload_dead_time(
            ds.groupby('time_sec'),
            time_interval_sec=1.0,
            missing_overload_policy='invalidate',
        )

    assert all(
        np.isnan(group['_overload_dead_time'].item())
        for _, group in prepared
    )
    np.testing.assert_array_equal(
        [group['_overload_correction_status'].item() for _, group in prepared],
        [3, 3],
    )
    assert "active sample time and sample volume will be invalid" in cops_caplog.text


def test_allocate_overload_dead_time_errors_on_missing_status():
    ds = xr.Dataset(
        {
            'time_sec': ('particle', [0]),
            'time_ns': ('particle', [500_000_000]),
            'InterArrivalTime': ('particle', [0.1]),
            'overload_flag': ('particle', [255]),
        }
    )

    with np.testing.assert_raises_regex(
        ValueError, "missing_overload_policy='error'"
    ):
        _allocate_overload_dead_time(
            ds.groupby('time_sec'),
            time_interval_sec=1.0,
            missing_overload_policy='error',
        )


def test_calculate_sample_volume_uses_preallocated_overload_dead_time():
    _, sample_area, sample_volume, _, active_time = calculate_sample_volume(
        np.array([0.0, 0.1]),
        xr.DataArray([0.1, 0.7], dims='particle'),
        xr.DataArray([100.0, 200.0], dims='particle'),
        tasMax=150.0,
        res=25.0,
        arm_distance=100.0,
        num_diodes=64,
        sa_method=0,
        probe_type=2,
        overload_flag=xr.DataArray([0, 1], dims='particle'),
        time_interval_sec=1.0,
        overload_dead_time=0.2,
    )

    assert active_time == 0.8
    np.testing.assert_allclose(
        sample_volume,
        sample_area * np.mean([100.0, 200.0]) * active_time,
    )


def test_level1_infers_2dc_overload_from_buffer_transition(cops_caplog):
    ds_out = xr.Dataset(coords={'particle': np.arange(4)})
    ds_images = xr.Dataset(
        {'buffer_index': ('Images', [10, 10, 11, 11])}
    )

    with cops_caplog.at_level("INFO", logger="cops.analysis"):
        result = _propagate_overload_flag(ds_out, ds_images, probe_type=9)

    np.testing.assert_array_equal(result['overload_flag'], [0, 0, 1, 0])
    assert result['overload_flag'].attrs['source'] == 'inferred_from_buffer_index'
    assert result.attrs['overload_correction_source'] == 'inferred_from_buffer_index'
    assert (
        "Using overload dead-time source inferred_from_buffer_index for 2DC "
        "(probe_type=9)"
    ) in cops_caplog.text


def test_level1_warns_when_supported_probe_has_no_overload_source(cops_caplog):
    ds_out = xr.Dataset(coords={'particle': np.arange(2)})
    ds_images = xr.Dataset(coords={'Images': np.arange(2)})

    with cops_caplog.at_level("WARNING", logger="cops.analysis"):
        result = _propagate_overload_flag(ds_out, ds_images, probe_type=2)

    np.testing.assert_array_equal(result['overload_flag'], [255, 255])
    assert result['overload_flag'].attrs['source'] == 'unavailable'
    assert result.attrs['overload_correction_source'] == 'unavailable'
    assert result.attrs['missing_overload_policy'] == 'warn_nominal'
    assert "No recognized overload source ('overload_flag') found for 2DS" in cops_caplog.text
    assert "nominal sample time will be assumed for missing portions" in cops_caplog.text


def test_level1_missing_overload_source_honors_error_policy():
    ds_out = xr.Dataset(coords={'particle': np.arange(2)})
    ds_images = xr.Dataset(coords={'Images': np.arange(2)})

    with np.testing.assert_raises_regex(
        ValueError, "missing_overload_policy='error'"
    ):
        _propagate_overload_flag(
            ds_out,
            ds_images,
            probe_type=2,
            missing_overload_policy='error',
        )


def test_calculate_sample_volume_is_invalid_when_overload_status_is_missing():
    _, _, sample_volume, _, active_time = calculate_sample_volume(
        np.array([0.0, 0.1]),
        xr.DataArray([0.1, 0.2], dims="particle"),
        xr.DataArray([100.0, 200.0], dims="particle"),
        tasMax=150.0,
        res=25.0,
        arm_distance=100.0,
        num_diodes=64,
        sa_method=0,
        probe_type=2,
        overload_flag=xr.DataArray([0, 255], dims="particle"),
        time_interval_sec=1.0,
    )

    assert np.isnan(active_time)
    assert np.isnan(sample_volume).all()


def create_synthetic_spif(
    file_path,
    project="TESTPROJ",
    probe="2DS",
    nested=False,
    include_tas=True,
    include_overload=False,
    overload_flags=None,
):
    import netCDF4 as nc
    with nc.Dataset(file_path, 'w', format="NETCDF4") as root:
        root.project = project
        root.start_date = "2026-07-03 00:00:00"
        root.institution = "Test Institution"

        # Decide group structure
        if nested:
            grp_a = root.createGroup("A")
            parent = grp_a.createGroup("B")
        else:
            parent = root.createGroup(probe)

        parent.instrument_name = probe
        parent.createDimension("particle", 3)
        parent.createDimension("Images", 3)
        parent.createDimension("diode", 128)
        parent.createDimension("slice", 6)

        # Header variables
        time_var = parent.createVariable("time", "f8", ("particle",))
        time_var[:] = [0.0, 1.0, 2.0]

        image_len_var = parent.createVariable("image_len", "i4", ("particle",))
        image_len_var[:] = [2, 2, 2]

        pixels_var = parent.createVariable("pixels", "i4", ())
        pixels_var[:] = 128

        res_var = parent.createVariable("resolution", "f4", ())
        res_var[:] = 10.0

        arm_var = parent.createVariable("arm_separation", "f4", ())
        arm_var[:] = 70.0

        # core group
        core = parent.createGroup("core")
        core.createDimension("Images", 3)
        core.createDimension("diode", 128)
        core.createDimension("slice", 6)
        core.createDimension("imagelen", 6 * 128)

        sec_var = core.createVariable("image_sec", "i4", ("Images",))
        sec_var[:] = [1000, 1001, 1002]

        ns_var = core.createVariable("image_ns", "i4", ("Images",))
        ns_var[:] = [100000, 200000, 300000]

        len_var = core.createVariable("image_len", "i4", ("Images",))
        len_var[:] = [2, 2, 2]

        if include_tas:
            tas_var = core.createVariable("tas", "f4", ("Images",))
            tas_var[:] = [100.0, 100.0, 100.0]

        if include_overload or overload_flags is not None:
            overload_var = core.createVariable("overload_flag", "u1", ("Images",))
            overload_var[:] = (
                [0, 0, 0] if overload_flags is None else overload_flags
            )

        img_var = core.createVariable("image", "i1", ("Images", "slice", "diode"))
        img_var[:] = np.zeros((3, 6, 128), dtype=np.uint8)


class TestAnalysis(unittest.TestCase):

    def test_min_enclosing_circle_empty(self):
        # Test with an empty image buffer
        image_buffer_empty = xr.DataArray(np.ones((10, 10)), dims=("slice", "diode"))
        center_x, center_y, radius = min_enclosing_circle(
            image_buffer_empty, particle_mask=0
        )
        self.assertEqual(center_x, 0)
        self.assertEqual(center_y, 0)
        self.assertEqual(radius, 0)

    def test_min_enclosing_circle_simple_square(self):
        # Test with a simple square particle
        image_data = np.ones((10, 10))
        image_data[3:6, 3:6] = 0  # A 3x3 square of '0's
        image_buffer_square = xr.DataArray(image_data, dims=("slice", "diode"))

        # Expected values for a 3x3 square starting at (3,3)
        # Points are (3,3), (3,4), (3,5), (4,3), (4,4), (4,5), (5,3), (5,4), (5,5)
        # OpenCV's minEnclosingCircle will find the circle that encloses these points.
        # The center will be (4,4) and radius will be sqrt( (4-3)^2 + (4-3)^2 ) = sqrt(1+1) = sqrt(2) for the corners.
        # However, OpenCV's points are (row, col), so (y,x)
        # The points are:
        # (3,3), (3,4), (3,5)
        # (4,3), (4,4), (4,5)
        # (5,3), (5,4), (5,5)
        # Center should be (4,4). Radius should be sqrt(2) ~ 1.414
        # Let's re-verify with OpenCV behavior.
        # For points [(3,3), (3,4), (3,5), (4,3), (4,4), (4,5), (5,3), (5,4), (5,5)],
        # cv2.minEnclosingCircle will return center (4,4) and radius approximately 1.4142135...

        center_x, center_y, radius = min_enclosing_circle(
            image_buffer_square, particle_mask=0
        )

        # Note: OpenCV's coordinate system might be (y,x) for points.
        # If image_buffer has (slice, diode), then points are (slice_idx, diode_idx)
        # The output (center_x, center_y) from cv2.minEnclosingCircle is (col_center, row_center)
        # So, center_x corresponds to diode center, center_y corresponds to slice center.

        self.assertAlmostEqual(center_x, 4.0, places=1)  # Corresponds to diode center
        self.assertAlmostEqual(center_y, 4.0, places=1)  # Corresponds to slice center
        self.assertAlmostEqual(radius, np.sqrt(2), places=1)

    def test_min_enclosing_circle_tas_ratio(self):
        # Test with TAS ratio
        image_data = np.ones((10, 10))
        image_data[3:6, 3:6] = 0  # A 3x3 square
        image_buffer_square = xr.DataArray(image_data, dims=("slice", "diode"))
        tas_r = 2.0

        # With tas_ratio = 2, the x-coordinates (diode indices) are effectively halved.
        # Original points' x-range [3,5] becomes [1.5, 2.5]
        # Original points' y-range [3,5] remains [3,5]
        # Center x should be (1.5+2.5)/2 = 2.0
        # Center y should be (3+5)/2 = 4.0
        # Radius calculation is more complex.
        # Points for cv2.minEnclosingCircle after TAS adjustment:
        # (3/2,3), (3/2,4), (3/2,5) -> (1.5,3), (1.5,4), (1.5,5)
        # (4/2,3), (4/2,4), (4/2,5) -> (2.0,3), (2.0,4), (2.0,5)
        # (5/2,3), (5/2,4), (5/2,5) -> (2.5,3), (2.5,4), (2.5,5)
        # For these points, center is (2,4).
        # Furthest points are (1.5,3) and (2.5,5) or (1.5,5) and (2.5,3)
        # dist = sqrt((2-1.5)^2 + (4-3)^2) = sqrt(0.5^2 + 1^2) = sqrt(0.25 + 1) = sqrt(1.25) = 1.118
        # Or, consider the diagonal of the transformed bounding box:
        # width = (2.5-1.5) = 1, height = (5-3) = 2
        # radius = sqrt((1/2)^2 + (2/2)^2) = sqrt(0.25 + 1) = sqrt(1.25)

        center_x, center_y, radius = min_enclosing_circle(
            image_buffer_square, particle_mask=0, tas_ratio=tas_r
        )
        self.assertAlmostEqual(center_x, 2.0, places=1)
        self.assertAlmostEqual(center_y, 4.0, places=1)
        self.assertAlmostEqual(radius, np.sqrt(1.25), places=1)

    def test_min_enclosing_rotated_rectangle_empty(self):
        # Test with an empty image buffer (no particles)
        image_buffer_empty = xr.DataArray(np.ones((10, 10)), dims=("slice", "diode"))
        # cv2.minAreaRect returns ((center_x, center_y), (width, height), angle)
        # If no points are found, it might raise an error or return specific values
        # Based on typical OpenCV behavior with no contours, it might error or return zero/None.
        # Assuming the function handles empty points by returning a rect with all zeros or specific indicators.
        # For now, let's assume it should not raise an error and might return zero-like values.
        # This needs to be verified against the actual implementation detail if points.size == 0.
        # The current implementation of min_enclosing_rotated_rectangle does not explicitly handle empty points,
        # cv2.minAreaRect would error. Let's assume the function is modified or we test non-empty cases.
        # For now, skipping explicit empty test until behavior is clarified or handled in the function.
        pass  # Placeholder for now

    def test_min_enclosing_rotated_rectangle_simple_square(self):
        # Test with a simple square particle
        image_data = np.ones((10, 10), dtype=np.uint8)
        image_data[3:6, 3:6] = 0  # A 3x3 square of '0's
        image_buffer_square = xr.DataArray(image_data, dims=("slice", "diode"))

        # For a 3x3 square particle from (3,3) to (5,5)
        # Points are (row,col) or (y,x)
        # (3,3), (3,4), (3,5)
        # (4,3), (4,4), (4,5)
        # (5,3), (5,4), (5,5)
        # Expected center: (4,4)
        # Expected width/height: 3,3 (can be swapped by OpenCV)
        # Expected angle: 0 or -90 or 90 depending on OpenCV's orientation.
        # cv2.minAreaRect returns ((center_x_cv, center_y_cv), (width_cv, height_cv), angle_cv)
        # center_x_cv is column index, center_y_cv is row index.

        rect = min_enclosing_rotated_rectangle(image_buffer_square, particle_mask=0)
        (center_x, center_y), (width, height), angle = rect

        self.assertAlmostEqual(center_x, 4.0, places=1)
        self.assertAlmostEqual(center_y, 4.0, places=1)

        # Width and height should be around 2.0 for a 3x3 pixel center square (3 to 5 is length 2)
        # Note: Previous expectation was 3.0, but mathematical bounds of points (3,3) to (5,5) is 2.0.
        self.assertTrue(
            (abs(width - 2.0) < 0.2 and abs(height - 2.0) < 0.2)
            or (abs(width - 2.0) < 0.2 and abs(height - 2.0) < 0.2),
            f"Width/Height mismatch: {width}, {height}",
        )

        # Angle for an axis-aligned square can be 0, -90, 90.
        # Convert angle to be within [0, 90) for easier comparison if needed, but OpenCV's angle is in [-90, 0).
        # For a square, it's often -90 or 0.
        self.assertTrue(abs(angle % 90) < 1 or abs(angle % 90 - 90) < 1)

    def test_min_enclosing_rotated_rectangle_slanted(self):
        # Test with a slanted line particle
        image_data = np.ones((10, 10), dtype=np.uint8)
        image_data[2, 2] = 0
        image_data[3, 3] = 0
        image_data[4, 4] = 0
        image_data[5, 5] = 0
        image_buffer_slanted = xr.DataArray(image_data, dims=("slice", "diode"))

        # Points: (2,2), (3,3), (4,4), (5,5)
        # Expected center: (3.5, 3.5)
        # Expected width/height: A long thin rectangle. Length along diagonal. Width should be small.
        # Length approx sqrt((5-2)^2 + (5-2)^2) = sqrt(3^2+3^2) = sqrt(18) = 3*sqrt(2) ~ 4.24
        # Width should be 1 (pixel diagonal) if points are distinct, or 0 if it's a perfect line fit.
        # Angle should be around -45 degrees (OpenCV convention: angle between horizontal axis and first side (width))

        rect = min_enclosing_rotated_rectangle(image_buffer_slanted, particle_mask=0)
        (center_x, center_y), (width, height), angle = rect

        self.assertAlmostEqual(center_x, 3.5, places=1)
        self.assertAlmostEqual(center_y, 3.5, places=1)

        # The length of the diagonal is 3*sqrt(2). Width is effectively 0 for perfect line.
        # OpenCV might return width as 0 or a very small number, and length as approx 3*sqrt(2).
        # Or it might define width and height differently.
        # Let's check the area and angle.
        # Area = width * height. For a line of 4 points, this would be small.
        # The angle should be close to -45 or 45 degrees.
        # The order of width/height from cv2.minAreaRect is (smaller, larger) if angle is adjusted,
        # or (width_side_along_angle, other_side).
        # For a diagonal line like this, one dimension will be ~0, other ~3*sqrt(2)
        self.assertTrue(
            (abs(width - 0) < 0.1 and abs(height - 3 * np.sqrt(2)) < 0.2)
            or (abs(height - 0) < 0.1 and abs(width - 3 * np.sqrt(2)) < 0.2)
        )

        # Angle check
        # OpenCV 4.5+ returns angle in [0, 90].
        # But sometimes it returns negative values (e.g. -135) or other ranges depending on version.
        # We check if the angle corresponds to the line direction (45 degrees or -135 degrees).
        # We also check if width/height are swapped.

        # Case 1: Width is the long side (~4.24). Angle should correspond to the line.
        # Line (2,2) to (5,5) is at 45 degrees.
        # If angle is -135, it's equivalent to 45 (180 deg difference).
        # If angle is 45, it's 45.

        # Case 2: Height is the long side. Angle should be perpendicular (-45 or 135).

        long_side = max(width, height)
        short_side = min(width, height)

        self.assertTrue(
            abs(long_side - 3 * np.sqrt(2)) < 0.2,
            f"Long side length mismatch: {long_side}",
        )
        self.assertTrue(
            abs(short_side - 0) < 0.2, f"Short side length mismatch: {short_side}"
        )

        # Normalize angle to [0, 180) range
        norm_angle = angle % 180

        if width > height:
            # Angle should be 45 or 135?
            # If angle is -135 -> 45.
            # If angle is -45 -> 135.
            # If width is long side, and angle is -135 (45), then the width axis is at 45 degrees.
            # This matches the line direction.
            self.assertTrue(
                abs(norm_angle - 45.0) < 5.0,
                f"Angle mismatch for width-major: {angle} -> {norm_angle}",
            )
        else:
            # Height is long side. The width axis (angle) should be perpendicular to the line?
            # Or aligned?
            # If height is long side, width axis is perpendicular to line.
            # Line is at 45. Perpendicular is 135 (or -45).
            self.assertTrue(
                abs(norm_angle - 135.0) < 5.0,
                f"Angle mismatch for height-major: {angle} -> {norm_angle}",
            )

    def test_fit_ellipse_empty(self):
        # Test with an empty image buffer (no particles)
        image_buffer_empty = xr.DataArray(np.ones((10, 10)), dims=("slice", "diode"))
        # cv2.fitEllipse requires at least 5 points.
        # The function fit_ellipse has a check:
        # if points.shape[0] < 5:
        #     print("Warning: Insufficient points to fit an ellipse. At least five points are required. Return all 0s!")
        #     return (0,0), (0, 0), 0
        center, axes, angle = fit_ellipse(image_buffer_empty, particle_mask=0)
        self.assertEqual(center, (0, 0))
        self.assertEqual(axes, (0, 0))
        self.assertEqual(angle, 0)

    def test_fit_ellipse_simple_circle_points(self):
        # Test with points forming a circle
        image_data = np.ones((20, 20), dtype=np.uint8)
        # Approximate a circle centered at (10,10) with radius 5
        # For simplicity, using a square and expecting ellipse fit to be somewhat circular
        image_data[7:14, 7:14] = 0  # A 7x7 square, should fit a circle-like ellipse
        image_buffer_circle = xr.DataArray(image_data, dims=("slice", "diode"))

        # cv2.fitEllipse returns ((center_x, center_y), (MA, ma), angle)
        # MA = major axis, ma = minor axis
        ellipse = fit_ellipse(image_buffer_circle, particle_mask=0)
        (center_x, center_y), (major_axis, minor_axis), angle = ellipse

        # Center should be around the middle of the 7x7 square: (7+13)/2 = 10
        self.assertAlmostEqual(center_x, 10.0, delta=0.5)
        self.assertAlmostEqual(center_y, 10.0, delta=0.5)

        # Axes should be roughly equal for a square, and around the size of the square (7)
        self.assertAlmostEqual(
            major_axis, 7.0, delta=1.0
        )  # Looser delta due to square approx
        self.assertAlmostEqual(minor_axis, 7.0, delta=1.0)
        # Angle is somewhat arbitrary for a circle/square, can be anything.

    def test_fit_ellipse_elongated(self):
        # Test with an elongated shape
        image_data = np.ones((20, 20), dtype=np.uint8)
        image_data[8:13, 5:16] = 0  # A 5x11 rectangle (height=5, width=11)
        image_buffer_elongated = xr.DataArray(image_data, dims=("slice", "diode"))

        ellipse = fit_ellipse(image_buffer_elongated, particle_mask=0)
        (center_x, center_y), (major_axis, minor_axis), angle = ellipse

        # Center: x is (5+15)/2 = 10. y is (8+12)/2 = 10
        self.assertAlmostEqual(center_x, 10.0, delta=0.5)
        self.assertAlmostEqual(center_y, 10.0, delta=0.5)

        # Major axis should be close to 11, minor axis close to 5
        # Order of major/minor can vary based on angle.
        # fitEllipse returns (MA, ma) where MA >= ma if angle is adjusted,
        # or it's (width, height) corresponding to the rotated rect frame.
        # Let's check that one is ~11 and other is ~5
        self.assertTrue(
            (abs(major_axis - 11.0) < 1.0 and abs(minor_axis - 5.0) < 1.0)
            or (abs(major_axis - 5.0) < 1.0 and abs(minor_axis - 11.0) < 1.0)
        )

        # Angle should be close to 0 or 90 if it's axis aligned.
        # For a rectangle wider than tall, aligned with axes, angle should be near 0 or 180.
        # OpenCV's angle is in [0, 180).
        # If major_axis ~11 (width), angle should be ~0 or ~180.
        # If major_axis ~5 (height), angle should be ~90.
        if (
            major_axis > minor_axis
        ):  # Width is long side (11). But object is vertical (y-elongated).
            # So width axis must be vertical. Angle ~ 90.
            self.assertTrue(
                abs(angle - 90) < 5 or abs(angle - 270) < 5,
                f"Angle mismatch for w>h: {angle}",
            )
        else:  # Height is long side (11). Object is vertical. Height axis is vertical.
            # So width axis (short, 5) is horizontal. Angle ~ 0.
            self.assertTrue(
                abs(angle % 180) < 5 or abs(angle % 180 - 180) < 5,
                f"Angle mismatch for w<h: {angle}",
            )

    def test_particle_perimeter_empty(self):
        image_buffer_empty = xr.DataArray(np.ones((10, 10)), dims=("slice", "diode"))
        # particle_mask=0 means '0' is particle. Here, all are '1's (background).
        # So, particle_buffer_padded will be all 0s after `xr.where(image_buffer_padded == particle_mask, 1, 0)`
        # Loop method: perimeter = 0
        # Morphology method: eroded_image all 0s, boundaries all 0s, perimeter = 0
        # Skimage method: boundaries all 0s, perimeter = 0
        for method in ["loop", "morphology", "skimage"]:
            p = particle_perimeter(image_buffer_empty, particle_mask=0, method=method)
            self.assertEqual(p, 0, f"Failed for method {method}")

    def test_particle_perimeter_single_pixel(self):
        image_data = np.ones((10, 10))
        image_data[5, 5] = 0  # Single particle pixel
        image_buffer_single = xr.DataArray(image_data, dims=("slice", "diode"))
        # Expected perimeter for a single pixel:
        # Loop method: Checks 4 neighbors. All are different. Perimeter = 1. (Note: This logic for 'loop' might be different in actual code, which counts boundary pixels)
        # The 'loop' method as implemented counts pixels that are part of the particle and have at least one non-particle neighbor.
        # For a single particle pixel, it is indeed a boundary pixel. So perimeter = 1.
        # Morphology: Padded image has the particle at (6,6). Eroded image will make this 0. Boundaries = original_padded - eroded = 1. Sum = 1.
        # Skimage: `find_boundaries` with mode='inner' on a single pixel particle (after padding and conversion to 1s)
        # Padded image (particle=1, bg=0): (6,6) is 1. Neighbors are 0. It's a boundary pixel. Sum = 1.

        for method in ["loop", "morphology", "skimage"]:
            p = particle_perimeter(image_buffer_single, particle_mask=0, method=method)
            self.assertEqual(p, 1, f"Failed for method {method}")

    def test_particle_perimeter_square2x2(self):
        image_data = np.ones((10, 10))
        image_data[4:6, 4:6] = 0  # 2x2 square: (4,4), (4,5), (5,4), (5,5)
        image_buffer_square = xr.DataArray(image_data, dims=("slice", "diode"))
        # Expected perimeter for 2x2 square: All 4 pixels are boundary pixels.
        # (4,4) has neighbors (3,4)B and (4,3)B.
        # (4,5) has neighbors (3,5)B and (4,6)B.
        # (5,4) has neighbors (6,4)B and (5,3)B.
        # (5,5) has neighbors (6,5)B and (5,6)B.
        # All 4 pixels are on the boundary. Perimeter = 4.
        for method in ["loop", "morphology", "skimage"]:
            p = particle_perimeter(image_buffer_square, particle_mask=0, method=method)
            self.assertEqual(p, 4, f"Failed for method {method}")

    def test_particle_perimeter_hollow_square(self):
        image_data = np.ones((10, 10))
        # Outer square
        image_data[3:8, 3:8] = 0  # 5x5 particle area
        # Inner hole
        image_data[4:7, 4:7] = 1  # 3x3 hole of background (1s)
        image_buffer_hollow = xr.DataArray(image_data, dims=("slice", "diode"))
        # Particle pixels form a 1-pixel thick frame:
        # Total 5x5 area = 25 pixels. Hole 3x3 area = 9 pixels.
        # Particle pixels = 25 - 9 = 16 pixels.
        # All these 16 pixels are on a boundary (either outer or inner).
        # For `boundary='all'`, all 16 pixels should be counted.
        # For `boundary='outer'`, holes are filled. Particle becomes a solid 5x5 square.
        # Perimeter of a solid 5x5 square: 5 (top) + 5 (bottom) + 4 (left side) + 4 (right side) = 18? No, this is path length.
        # Number of boundary pixels for a solid 5x5 square:
        # Top row: 5 pixels
        # Bottom row: 5 pixels
        # Middle 3 rows: 2 pixels each (leftmost and rightmost) = 3 * 2 = 6 pixels
        # Total = 5 + 5 + 6 = 16 pixels.

        for method in ["loop", "morphology", "skimage"]:
            p_all = particle_perimeter(
                image_buffer_hollow, particle_mask=0, method=method, boundary="all"
            )
            self.assertEqual(
                p_all, 16, f"Failed for method {method} with boundary='all'"
            )

            p_outer = particle_perimeter(
                image_buffer_hollow, particle_mask=0, method=method, boundary="outer"
            )
            self.assertEqual(
                p_outer, 16, f"Failed for method {method} with boundary='outer'"
            )

    def test_particle_perimeter_touching_edge(self):
        image_data = np.ones((5, 5))
        image_data[0:2, 0:2] = (
            0  # 2x2 square at the top-left corner (0,0), (0,1), (1,0), (1,1)
        )
        image_buffer_edge = xr.DataArray(image_data, dims=("slice", "diode"))
        # After padding (by 1 on all sides), the particle is at:
        # (1,1), (1,2)
        # (2,1), (2,2)
        # All 4 pixels are boundary pixels.
        # (1,1) has neighbors (0,1)B, (1,0)B.
        # (1,2) has neighbors (0,2)B, (1,3)B.
        # (2,1) has neighbors (3,1)B, (2,0)B.
        # (2,2) has neighbors (3,2)B, (2,3)B.
        # Expected perimeter is 4.
        for method in ["loop", "morphology", "skimage"]:
            p = particle_perimeter(image_buffer_edge, particle_mask=0, method=method)
            self.assertEqual(p, 4, f"Failed for method {method}")

    def test_calculate_particle_bulk_properties(self):
        import warnings
        # Test to ensure constants like BAKER_LAWSON_COEFF are resolved
        d = np.array([1.0])  # mm
        area = np.array([0.5])  # mm^2
        habit = np.array(["s"])  # sphere

        props = calculate_particle_bulk_properties(d, area, habit)
        self.assertIn("particle_massbl", props)
        self.assertTrue(props["particle_massbl"][0] > 0)

        # Test xarray inputs contract
        d_xr = xr.DataArray(np.array([1.0, 2.0]), dims=("particle",), coords={"particle": [0, 1]})
        area_xr = xr.DataArray(np.array([0.5, 1.2]), dims=("particle",), coords={"particle": [0, 1]})
        habit_xr = xr.DataArray(np.array(["s", "d"]), dims=("particle",), coords={"particle": [0, 1]})
        props_xr = calculate_particle_bulk_properties(d_xr, area_xr, habit_xr)
        self.assertIsInstance(props_xr["particle_mass"], xr.DataArray)
        self.assertEqual(props_xr["particle_mass"].dims, ("particle",))
        np.testing.assert_array_equal(props_xr["particle_mass"].coords["particle"].values, [0, 1])

        # Test zero/negative diameters, unknown habit codes, and no-warning behavior
        d_neg = np.array([0.0, -1.5, 2.0])
        area_neg = np.array([0.0, 0.5, 1.5])
        habit_unk = np.array(["unknown_code", "s", "unknown_code"])

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            props_neg = calculate_particle_bulk_properties(d_neg, area_neg, habit_unk)
            self.assertEqual(len(w), 0, f"Expected no warnings, but got {w}")

        # Ensure zero/negative diameters result in 0 for properties
        self.assertEqual(props_neg["particle_mass"][0], 0.0)
        self.assertEqual(props_neg["particle_mass"][1], 0.0)
        self.assertEqual(props_neg["particle_massbl"][0], 0.0)
        self.assertEqual(props_neg["particle_massbl"][1], 0.0)
        self.assertEqual(props_neg["particle_mass"][2], 0.0)  # Unknown habit results in 0 mass from vectorized_single_mass
        self.assertTrue(props_neg["particle_massbl"][2] > 0)


if __name__ == "__main__":
    unittest.main()


class TestAnalysisExtended(unittest.TestCase):

    def test_scan_slice(self):
        # Test scan_slice with a simple array
        # Input: [1, 1, 0, 0, 1, 0, 1]
        # Zeros at indices 2, 3, 5
        # min_pos_lite should be 2, max_pos_lite should be 5, n_lite should be 3
        slice_data = np.array([1, 1, 0, 0, 1, 0, 1], dtype=np.uint8)
        min_pos, max_pos, n_lite = scan_slice(slice_data)
        self.assertEqual(min_pos, 2)
        self.assertEqual(max_pos, 5)
        self.assertEqual(n_lite, 3)

        # Test empty (no zeros)
        slice_data_no_zeros = np.array([1, 1, 1], dtype=np.uint8)
        min_pos, max_pos, n_lite = scan_slice(slice_data_no_zeros)
        self.assertEqual(n_lite, 0)
        self.assertEqual(min_pos, 0)
        self.assertEqual(max_pos, 0)

    def test_mask_start_end(self):
        # Test mask_start_end
        # Keep values between start and end (inclusive)
        to_mask = np.array([10, 20, 30, 40, 50], dtype=np.uint8)
        start = 1
        end = 3
        # indices 1, 2, 3 -> [20, 30, 40]
        # output should be [0, 20, 30, 40, 0]
        result = mask_start_end(end, start, to_mask)
        expected = np.array([0, 20, 30, 40, 0], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

        # Test 0,0 (no mask) assumption ?
        # Code: if not (start_mask == 0 and end_mask == 0): ... else: result = to_mask
        result_no_mask = mask_start_end(0, 0, to_mask)
        np.testing.assert_array_equal(result_no_mask, to_mask)

    def test_holroyd_sphere(self):
        # Create a spherical particle (circle)
        # 10x10 image, circle in center
        image_data = np.ones((10, 10), dtype=np.uint8)
        # Circle radius 2 centered at 5,5
        y, x = np.ogrid[:10, :10]
        dist_from_center = np.sqrt((x - 4.5)**2 + (y - 4.5)**2)
        image_data[dist_from_center <= 2.5] = 0 # particle is 0

        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        # holroyd(image_buffer, diode_size, diode_num)
        # diode_size: arbitrary, say 0.1mm
        # diode_num: 10
        result = holroyd(image_buffer, diode_size=0.1, diode_num=10)

        # Should be classified as 's' (sphere) or 't' (tiny) depending on area/resolution.
        # Area ~ pi*2.5^2 ~ 19 pixels.
        # Code: if area < 25: holroyd_habit = 't'
        # Let's make it bigger.

        image_data_big = np.ones((20, 20), dtype=np.uint8)
        y, x = np.ogrid[:20, :20]
        dist_from_center = np.sqrt((x - 10)**2 + (y - 10)**2)
        image_data_big[dist_from_center <= 6] = 0 # radius 6, area ~ 113 > 25
        image_buffer_big = xr.DataArray(image_data_big, dims=("slice", "diode"))

        result = holroyd(image_buffer_big, diode_size=0.1, diode_num=20)

        # Check habit. Sphere has high density, low aspect ratio.
        # F_fine_detail should be small.
        # S_ratio should be close to circle (pi/4 for sq?)

        self.assertIn('holroyd_habit', result)
        habit = result['holroyd_habit']
        # Accept 's' (sphere) or 'g' (graupel) -- geometric shapes often trigger 's' or 'g'
        self.assertIn(habit, ['s', 'g', 'h'])

#     def test_calculate_reject_unified_basic(self):
#         # Basic test to ensure it runs without error (especially the vertical_split fix)
#         image_data = np.ones((10, 10), dtype=np.uint8)
#         image_data[3:7, 3:7] = 0 # 4x4 square
#         image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))
#
#         # Arguments: image_buffer, habit, ihollow
#         # Returns long tuple
#         result = calculate_reject_unified(image_buffer, habit='s', ihollow=0)
#
#         # Check return type
#         self.assertIsInstance(result, tuple)
#         self.assertEqual(len(result), 16)
#
#         # Check reject_status (8th element, index 7)
#         reject_status = result[7]
#         # Should be '0' (not rejected) for a nice square
#         self.assertEqual(reject_status, '0')

    def test_is_it_hollow_hollow(self):
        # Test hollow detector (unified function, default bounding_box method)
        image_data = np.ones((10, 10), dtype=np.uint8)
        # Square 5x5
        image_data[2:7, 2:7] = 0
        # Hole 1x1 in middle
        image_data[4, 4] = 1
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        is_hollow, edge, hole_diam = is_it_hollow(image_buffer, particle_mask=0)

        self.assertEqual(is_hollow, 1)
        self.assertGreater(hole_diam, 0)

    def test_is_it_hollow_contour_max_dy(self):
        # Test hollow detector with contour_max_dy method
        image_data = np.ones((10, 10), dtype=np.uint8)
        # Square 5x5
        image_data[2:7, 2:7] = 0
        # Hole 1x1 in middle
        image_data[4, 4] = 1
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        is_hollow, edge, hole_diam = is_it_hollow(image_buffer, particle_mask=0, method='contour_max_dy')

        self.assertEqual(is_hollow, 1)
        self.assertGreater(hole_diam, 0)

    def test_contour_path_dtype_independence(self):
        # Regression: cv2.findContours only accepts CV_8UC1/CV_32SC1. The contour
        # paths in calculate_particle_morphology / is_it_hollow must not pass the image's own dtype
        # (e.g. int64/float64 would raise cv2.error -210). Results must also match
        # across dtypes since the binary mask is identical.
        def build(dt):
            img = np.ones((9, 9), dtype=dt)
            img[2:7, 2:7] = 0   # 5x5 block (mask=0)
            img[4, 4] = 1       # 1-px hole -> hollow
            return xr.DataArray(img, dims=("slice", "diode"))

        ref = None
        for dt in (np.uint8, np.int32, np.int64, np.float64):
            buf = build(dt)
            # Must not raise regardless of input dtype
            stat = calculate_particle_morphology(buf, 9, 9)
            hollow = is_it_hollow(buf, particle_mask=0, method='contour_max_dy')
            result = (stat[5], hollow)  # (area, (is_hollow, edge, hole_diam))
            if ref is None:
                ref = result
            else:
                self.assertEqual(result, ref, f"dtype {np.dtype(dt).name} differs")
        # Sanity: the hollow particle was actually detected
        self.assertEqual(ref[1][0], 1)


class TestCircleDiameters(unittest.TestCase):
    """Test cases for max_interior_circle and get_circle_diameters functions."""

    def test_max_interior_circle_empty(self):
        """Test with an empty image buffer (no particles)."""
        image_buffer_empty = xr.DataArray(np.ones((10, 10)), dims=("slice", "diode"))
        center_x, center_y, radius = max_interior_circle(
            image_buffer_empty, particle_mask=0
        )
        self.assertEqual(center_x, 0.0)
        self.assertEqual(center_y, 0.0)
        self.assertEqual(radius, 0.0)

    def test_max_interior_circle_solid_square(self):
        """Test with a solid square particle - should have no interior."""
        image_data = np.ones((20, 20))
        image_data[5:15, 5:15] = 0  # 10x10 solid square
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        center_x, center_y, radius = max_interior_circle(
            image_buffer, particle_mask=0
        )

        # Solid shape should have no interior, radius = 0
        self.assertEqual(radius, 0.0)

    def test_max_interior_circle_hollow_ring(self):
        """Test with a hollow ring (donut) shape - should find large interior circle."""
        image_data = np.ones((30, 30))
        y, x = np.ogrid[:30, :30]
        dist_from_center = np.sqrt((x - 15)**2 + (y - 15)**2)
        image_data[dist_from_center <= 12] = 0  # Outer radius 12
        image_data[dist_from_center <= 8] = 1   # Inner radius 8 (hollow center)
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        center_x, center_y, radius = max_interior_circle(
            image_buffer, particle_mask=0
        )

        # Interior circle should be close to inner radius (~8)
        self.assertGreater(radius, 5.0)
        self.assertLess(radius, 10.0)
        # Center should be near middle
        self.assertAlmostEqual(center_x, 15.0, delta=2.0)
        self.assertAlmostEqual(center_y, 15.0, delta=2.0)

    def test_max_interior_circle_crescent(self):
        """Test with a crescent/arc shape (non-closed particle)."""
        image_data = np.ones((40, 40))
        y, x = np.ogrid[:40, :40]
        dist_from_center = np.sqrt((x - 20)**2 + (y - 20)**2)
        # Create a ring
        image_data[(dist_from_center <= 15) & (dist_from_center >= 10)] = 0
        # Cut off part to make it non-closed (crescent shape)
        image_data[:20, :] = 1  # Remove top half
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        center_x, center_y, radius = max_interior_circle(
            image_buffer, particle_mask=0
        )

        # Interior circle should be substantial since there's a hollow opening
        self.assertGreater(radius, 3.0)

    def test_get_circle_diameters_ring(self):
        """Test get_circle_diameters with a ring shape."""
        image_data = np.ones((30, 30))
        y, x = np.ogrid[:30, :30]
        dist_from_center = np.sqrt((x - 15)**2 + (y - 15)**2)
        image_data[dist_from_center <= 12] = 0  # Outer radius 12
        image_data[dist_from_center <= 9] = 1   # Inner radius 9 (hollow)
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        result = get_circle_diameters(image_buffer, particle_mask=0)

        # Check all expected keys are present
        self.assertIn('inner_diameter', result)
        self.assertIn('outer_diameter', result)
        self.assertIn('inner_center', result)
        self.assertIn('outer_center', result)
        self.assertIn('diameter_ratio', result)

        # Inner diameter should be close to 18 (2 * 9)
        self.assertGreater(result['inner_diameter'], 14.0)

        # Outer diameter should be close to 24 (2 * 12)
        self.assertGreater(result['outer_diameter'], 20.0)

        # Diameter ratio should be significant for ring
        self.assertGreater(result['diameter_ratio'], 0.5)


class TestQualityControlInterArrivalTime(unittest.TestCase):
    """Tests for apply_quality_control_InterArrivalTime shattering reacceptance."""

    THR = 1e-6  # default inter-arrival threshold / reaccptMaxIAT

    def _run(self, iat, diam=0.1):
        """Run QC on a 1-D series; all particles start accepted ('0')."""
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(np.array(iat, dtype=float), dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, diam), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})
        out_rej, _ = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=self.THR,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=self.THR, probe_type=2,
        )
        return list(out_rej.values)

    def test_reaccept_regardless_of_burst_position(self):
        # Large particles with short incoming edges are reaccepted regardless
        # of burst position. Index 0 remains accepted because it has no incoming edge.
        T, S = 1e-3, 1e-7  # large / small inter-arrival time
        self.assertEqual(self._run([T, T, S, S, S, T, T]),
                         ["0", "0", "R", "R", "R", "0", "0"])  # middle
        self.assertEqual(self._run([S, S, S, T, T, T]),
                         ["0", "R", "R", "0", "0", "0"])        # start
        self.assertEqual(self._run([T, T, T, S, S, S]),
                         ["0", "0", "0", "R", "R", "R"])        # end
        self.assertEqual(self._run([T, S, S, T, T, S, S, T]),
                         ["0", "R", "R", "0", "0", "R", "R", "0"])  # two bursts
        self.assertEqual(self._run([S, S, S, S]),
                         ["0", "R", "R", "R"])                  # entire segment

    def test_first_particle_synthetic_zero_iat_is_not_a_shattering_edge(self):
        T, S = 1e-3, 1e-7

        # The first particle has no incoming edge, so its synthetic zero IAT
        # must remain accepted and cannot be reaccepted as a large particle.
        self.assertEqual(self._run([0.0]), ["0"])
        self.assertEqual(self._run([0.0, T, S]), ["0", "0", "R"])
        self.assertEqual(self._run([0.0, T, S], diam=0.01), ["0", "0", "S"])

    def test_small_particles_not_reaccepted(self):
        # Particles below reaccptD stay flagged as shattering even in a burst.
        T, S = 1e-3, 1e-7
        self.assertEqual(self._run([T, S, S, T], diam=0.01),
                         ["0", "S", "S", "0"])

    def test_no_reacceptance_when_disabled(self):
        # With reaccptShatrs=0, shattering particles remain rejected.
        n = 5
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(np.array([1e-3, 1e-7, 1e-7, 1e-7, 1e-3]), dims="particle",
                           coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.1), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})
        out_rej, _ = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=self.THR,
            reaccptShatrs=0, reaccptD=0.05, reaccptMaxIAT=self.THR, probe_type=2,
        )
        self.assertEqual(list(out_rej.values), ["0", "S", "S", "S", "0"])


class TestCorrectSphericalPoissonSpot(unittest.TestCase):
    """Test cases for correct_spherical_poisson_spot function."""

    def test_dedge_zero(self):
        factor, corrected_d = correct_spherical_poisson_spot(0.0, 0.0)
        self.assertEqual(factor, 1.0)
        self.assertEqual(corrected_d, 0.0)

    def test_x_below_min_table_value(self):
        # x = 0.001 < 0.003 (Dspot_Dedge[0]). Expect factor = 1 / Dedge_D0[0] = 1.0
        factor, corrected_d = correct_spherical_poisson_spot(0.01, 10.0)
        self.assertEqual(factor, 1.0)
        self.assertEqual(corrected_d, 10.0)

    def test_x_above_max_table_value(self):
        # x = 0.98 > 0.95 (Dspot_Dedge[-1]). Expect factor = 1 / Dedge_D0[-1] (1/1.845)
        factor, corrected_d = correct_spherical_poisson_spot(9.8, 10.0)
        self.assertAlmostEqual(factor, 1 / 1.845, places=5)
        self.assertAlmostEqual(corrected_d, 10.0 / 1.845, places=5)

    def test_x_linear_interpolation(self):
        # Interpolate between idx=6 (0.047, 1.148) and idx=7 (0.054, 1.162)
        # For x = 0.05, y = 1.148 + (1.162 - 1.148) * (0.05 - 0.047) / (0.054 - 0.047) = 1.154
        factor, corrected_d = correct_spherical_poisson_spot(0.5, 10.0)
        expected_y = 1.148 + (1.162 - 1.148) * (0.05 - 0.047) / (0.054 - 0.047)
        self.assertAlmostEqual(factor, 1 / expected_y, places=5)
        self.assertAlmostEqual(corrected_d, 10.0 / expected_y, places=5)


class TestGetParticleParameters(unittest.TestCase):
    """Test cases for get_particle_parameters function."""

    def test_get_particle_parameters_solid_particle(self):
        # Create a 10x10 image buffer with a solid 4x4 particle in the middle
        image_data = np.ones((10, 10), dtype=np.uint8)
        image_data[3:7, 3:7] = 0
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        res = get_particle_parameters(image_buffer, diode_size=0.025, particle_mask=0)
        self.assertIsInstance(res, dict)
        self.assertEqual(res['slice_length'], 4)
        self.assertEqual(res['diode_length'], 4)
        self.assertEqual(res['shadowed_area'], 16)
        self.assertEqual(res['touching_image_edge'], 0)
        self.assertEqual(res['all_in'], 1)
        self.assertEqual(res['center_in'], 1)
        self.assertEqual(res['hollow_status'], 0)
        self.assertEqual(res['reject_status'], '0')

    def test_get_particle_parameters_reuses_contours(self):
        image_data = np.ones((10, 10), dtype=np.uint8)
        image_data[2:8, 2:8] = 0
        image_data[4:6, 4:6] = 1
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))
        original_find_contours = cv2.findContours

        with patch(
            "cops.analysis.cv2.findContours", wraps=original_find_contours
        ) as find_contours:
            result = get_particle_parameters(
                image_buffer, diode_size=0.025, particle_mask=0
            )

        self.assertEqual(result["hollow_status"], 1)
        self.assertEqual(find_contours.call_count, 1)

    def test_get_particle_parameters_zero_area(self):
        # Create a 10x10 image buffer with no particle pixels
        image_data = np.ones((10, 10), dtype=np.uint8)
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        res = get_particle_parameters(image_buffer, diode_size=0.025, particle_mask=0)
        self.assertEqual(res['shadowed_area'], 0)
        self.assertEqual(res['reject_status'], 'z')
        self.assertEqual(res['slice_length'], 0)
        self.assertEqual(res['diode_length'], 0)

    def test_get_particle_parameters_custom_mask(self):
        # Create a 20x20 image buffer with particle_mask = 2
        image_data = np.zeros((20, 20), dtype=np.uint8)
        image_data[5:15, 5:15] = 2 # particle
        image_buffer = xr.DataArray(image_data, dims=("slice", "diode"))

        res = get_particle_parameters(image_buffer, diode_size=0.025, particle_mask=2)
        self.assertEqual(res['shadowed_area'], 100)
        self.assertEqual(res['slice_length'], 10)
        self.assertEqual(res['diode_length'], 10)
        self.assertNotEqual(res['holroyd_habit'], 'M')

    def test_get_particle_parameters_aspect_ratio_rejects(self):
        # Case 1: Touching edge with aspect ratio > 5 (e.g. 7.0) -> expect 't'
        image_data_t = np.ones((10, 10), dtype=np.uint8)
        # slice_length = 7, diode_length = 1 (touching bottom edge diode 0)
        image_data_t[1:8, 0] = 0
        image_buffer_t = xr.DataArray(image_data_t, dims=("slice", "diode"))
        res_t = get_particle_parameters(image_buffer_t, diode_size=0.025, particle_mask=0)
        self.assertEqual(res_t['reject_status'], 't')

        # Case 2: Not touching edge with aspect ratio > 6 (e.g. 7.0) -> expect 'a'
        image_data_a = np.ones((10, 10), dtype=np.uint8)
        # slice_length = 7, diode_length = 1 (in the middle, diode 4)
        image_data_a[1:8, 4] = 0
        image_buffer_a = xr.DataArray(image_data_a, dims=("slice", "diode"))
        res_a = get_particle_parameters(image_buffer_a, diode_size=0.025, particle_mask=0)
        self.assertEqual(res_a['reject_status'], 'a')

    def test_get_good_bad_particles_hollow_codes(self):
        # Verify ACCEPTED_CODES includes '0', 'H', 'R' but rejects 'h', 'u'
        ParticleAutoReject = xr.DataArray(["0", "H", "R", "h", "u", "a"])
        CenterIn = xr.DataArray([1, 1, 1, 1, 1, 1])
        EntireIn = xr.DataArray([1, 1, 1, 1, 1, 1])

        good, bad = get_particle_masks(ParticleAutoReject, SAmethod=0, CenterIn=CenterIn, EntireIn=EntireIn)
        self.assertEqual(list(good.values), [True, True, True, False, False, False])
        self.assertEqual(list(bad.values), [False, False, False, True, True, True])

    def test_get_particle_masks_accepted_codes_all(self):
        # Verify accepted_codes=['all'] accepts all particles
        ParticleAutoReject = xr.DataArray(["0", "H", "R", "h", "u", "a"])
        CenterIn = xr.DataArray([1, 0, 1, 0, 1, 0])
        EntireIn = xr.DataArray([0, 1, 0, 1, 0, 1])

        good, bad = get_particle_masks(ParticleAutoReject, SAmethod=0, CenterIn=CenterIn, EntireIn=EntireIn, accepted_codes=['all'])
        self.assertEqual(list(good.values), [True, False, True, False, True, False])
        self.assertEqual(list(bad.values), [False, False, False, False, False, False])

        # Verify custom accepted_codes list e.g. ['0', 'H']
        CenterIn_all = xr.DataArray([1, 1, 1, 1, 1, 1])
        EntireIn_all = xr.DataArray([1, 1, 1, 1, 1, 1])
        good2, bad2 = get_particle_masks(ParticleAutoReject, SAmethod=0, CenterIn=CenterIn_all, EntireIn=EntireIn_all, accepted_codes=['0', 'H'])
        self.assertEqual(list(good2.values), [True, True, False, False, False, False])
        self.assertEqual(list(bad2.values), [False, False, True, True, True, True])

    def test_apply_quality_control_rejection_precedence(self):
        # Verify that a particle failing DMT DoF + low area + IAT retains its earliest rejection code ('D')
        ParticleAutoReject = xr.DataArray(["0"])
        InterArrivalTime = xr.DataArray([-1e-7]) # Matches negative IAT and shattering (<= defaultIntArrThresh)
        particle_diameter = xr.DataArray([0.1])
        area_ratio = xr.DataArray([0.1]) # Matches low area ratio (< 0.2)
        ds = xr.Dataset({"dof_flag": xr.DataArray([0])}) # Active-high flag: zero fails DoF

        res_code, res_iat = apply_quality_control_InterArrivalTime(
            ParticleAutoReject, InterArrivalTime, particle_diameter, area_ratio, ds,
            applyIntArrThresh=1, defaultIntArrThresh=1e-6, reaccptShatrs=0, reaccptD=0.05, reaccptMaxIAT=1e-6, probe_type=5, accepted_codes=['0', 'H', 'R']
        )
        self.assertEqual(res_code.values[0], 'D')
        self.assertEqual(res_iat.values[0], 0)

        # Also verify with accepted_codes=['all'] (should bypass QC entirely and keep original code '0')
        res_code_all, res_iat_all = apply_quality_control_InterArrivalTime(
            ParticleAutoReject, InterArrivalTime, particle_diameter, area_ratio, ds,
            applyIntArrThresh=1, defaultIntArrThresh=1e-6, reaccptShatrs=0, reaccptD=0.05, reaccptMaxIAT=1e-6, probe_type=5, accepted_codes=['all']
        )
        self.assertEqual(res_code_all.values[0], '0')
        self.assertEqual(res_iat_all.values[0], -1e-7)

    def test_apply_quality_control_dmt_dof_flag_is_active_high(self):
        reject = xr.DataArray(["0", "0", "H"], dims="particle")
        iat = xr.DataArray(np.ones(3), dims="particle")
        diameter = xr.DataArray(np.full(3, 0.1), dims="particle")
        area_ratio = xr.DataArray(np.full(3, 0.5), dims="particle")
        ds = xr.Dataset({"dof_flag": xr.DataArray([1, 0, 1], dims="particle")})

        dmt_codes, _ = apply_quality_control_InterArrivalTime(
            reject.copy(deep=True), iat.copy(deep=True), diameter, area_ratio, ds,
            applyIntArrThresh=0, defaultIntArrThresh=1e-6, reaccptShatrs=0,
            reaccptD=0.05, reaccptMaxIAT=1e-6, probe_type=5,
        )
        self.assertEqual(list(dmt_codes.values), ["0", "D", "H"])

        spec_codes, _ = apply_quality_control_InterArrivalTime(
            reject.copy(deep=True), iat.copy(deep=True), diameter, area_ratio, ds,
            applyIntArrThresh=0, defaultIntArrThresh=1e-6, reaccptShatrs=0,
            reaccptD=0.05, reaccptMaxIAT=1e-6, probe_type=2,
        )
        self.assertEqual(list(spec_codes.values), ["0", "0", "H"])


class TestAdaptiveQualityControlInterArrivalTime(unittest.TestCase):
    """Tests for compute_adaptive_iat_threshold and apply_quality_control_InterArrivalTime in adaptive mode."""

    def test_burst_density_vectorization_matches_reference_loop(self):
        from cops.analysis import _compute_burst_density_score

        valid = np.array([False, True, True, False, True, True])
        suspicious = np.array([False, True, False, False, True, False])
        max_seconds = 1.2e-3

        def reference(times, half_win):
            result = np.zeros(len(times), dtype=np.float32)
            for i in range(1, len(times)):
                start = max(1, i - half_win)
                end = min(len(times), i + half_win + 1)
                time_mask = np.abs(times[start:end] - times[i]) <= max_seconds
                count = np.sum(valid[start:end] & time_mask)
                if count > 0:
                    result[i] = np.sum(suspicious[start:end] & time_mask) / count
            return result

        cases = (
            np.array([0.0, 0.0010, 0.0015, 0.0020, 0.0030, 0.0040]),
            np.array([0.0, 0.0020, 0.0010, 0.0025, 0.0030, 0.0040]),
        )
        for times in cases:
            for half_win in (2, 10):
                with self.subTest(times=times, half_win=half_win):
                    actual = _compute_burst_density_score(
                        times, valid, suspicious, half_win, max_seconds
                    )
                    np.testing.assert_allclose(
                        actual, reference(times, half_win)
                    )

    def test_compute_adaptive_iat_threshold_insufficient(self):
        from cops.analysis import compute_adaptive_iat_threshold
        iat = np.array([1e-5, 1e-4])
        res = compute_adaptive_iat_threshold(iat, tas_values=100.0, diode_size_mm=0.025, intArrBins=35, intArrMinCount=10, intArrMaxSeconds=1.0, defaultIntArrThresh=1e-5)
        self.assertEqual(res['source'], 'insufficient_count')
        self.assertEqual(res['tau_star'], 1e-5)

    def test_compute_adaptive_iat_threshold_unimodal(self):
        from cops.analysis import compute_adaptive_iat_threshold
        # Create 200 values clustered around 1e-2
        iat = np.full(200, 1e-2)
        res = compute_adaptive_iat_threshold(iat, tas_values=100.0, diode_size_mm=0.025, intArrBins=35, intArrMinCount=100, intArrMaxSeconds=1.0, defaultIntArrThresh=1e-5)
        self.assertEqual(res['source'], 'unimodal')
        self.assertEqual(res['tau_star'], 1e-5)

    def test_compute_adaptive_iat_threshold_bimodal(self):
        from cops.analysis import compute_adaptive_iat_threshold
        # Create bimodal IAT distribution: 200 short IATs (shattering at 1e-6) and 200 long IATs (natural at 1e-2)
        iat = np.concatenate([np.full(200, 1e-6), np.full(200, 1e-2)])
        res = compute_adaptive_iat_threshold(iat, tas_values=100.0, diode_size_mm=0.025, intArrBins=35, intArrMinCount=100, intArrMaxSeconds=1.0, defaultIntArrThresh=1e-5)
        self.assertEqual(res['source'], 'adaptive')
        self.assertGreater(res['tau_star'], 1e-6)
        self.assertLess(res['tau_star'], 1e-2)

    def test_apply_quality_control_adaptive_clusters(self):
        from types import SimpleNamespace
        # Create an adaptive config
        cfg = SimpleNamespace(
            intArrThreshMode='adaptive',
            intArrAdaptiveWindowSec=1,
            intArrBins=35,
            intArrMinCount=5,
            intArrMaxSeconds=1.0
        )
        # Bimodal data to trigger adaptive mode, plus specific cluster arrangement
        # 10 short edges (< tau_star) forming a cluster, followed by long edges
        iat = np.concatenate([np.full(10, 1e-6), np.full(10, 1e-2)])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.1), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-5, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        self.assertIn('tau_star', diag)
        self.assertIn('window_diagnostics', diag)
        self.assertEqual(out_rej.values[1], 'R')
        self.assertEqual(out_rej.values[-1], '0')

    def test_adaptive_fallback_and_negative_iat_handling(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            intArrThreshMode='adaptive',
            intArrAdaptiveWindowSec=1,
            intArrBins=35,
            intArrMinCount=200,  # Forces fallback since n=4 < 200
            intArrMaxSeconds=1.0
        )
        # Test P1 & P2: [long, negative, long, long]
        # Fixed fallback mode should give '0', 'I', '0', '0' (no cluster expansion for negative IAT or fallback)
        iat = np.array([1e-2, -1e-5, 1e-2, 1e-2])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.1), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-5, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        self.assertEqual(list(out_rej.values), ['0', 'I', '0', '0'])

    def test_adaptive_fallback_excludes_first_particle_synthetic_zero_iat(self):
        from types import SimpleNamespace

        cfg = SimpleNamespace(
            intArrThreshMode='adaptive',
            intArrAdaptiveWindowSec=1,
            intArrBins=35,
            intArrMinCount=200,
            intArrMaxSeconds=1.0,
        )
        iat = np.array([0.0, 1e-3, 1e-7])
        n = len(iat)
        particle = np.arange(n)
        reject = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": particle})
        iat_da = xr.DataArray(iat, dims="particle", coords={"particle": particle})
        diameter = xr.DataArray(np.full(n, 0.1), dims="particle", coords={"particle": particle})
        area_ratio = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": particle})

        out_reject, _, diagnostics = apply_quality_control_InterArrivalTime(
            reject,
            iat_da,
            diameter,
            area_ratio,
            xr.Dataset(),
            applyIntArrThresh=1,
            defaultIntArrThresh=1e-6,
            reaccptShatrs=1,
            reaccptD=0.05,
            reaccptMaxIAT=1e-6,
            probe_type=2,
            size_config=cfg,
            return_diagnostics=True,
        )

        self.assertEqual(list(out_reject.values), ['0', '0', 'R'])
        self.assertEqual(diagnostics['window_diagnostics'][0.0]['source'], 'insufficient_count')

    def test_edge_aware_leading_particle_reacceptance(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            intArrThreshMode='adaptive',
            intArrAdaptiveWindowSec=1,
            intArrBins=35,
            intArrMinCount=5,
            intArrMaxSeconds=1.0
        )
        # Bimodal data to trigger adaptive mode
        # Leading particle has incoming long IAT (1e-2), but outgoing short IAT (1e-6).
        # It is large (> reaccptD), so it should be reaccepted ('R') rather than rejected ('S').
        iat = np.array([1e-2, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.1), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-5, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        # Particle 0 is the leading particle of the cluster starting at edge 1.
        self.assertEqual(out_rej.values[0], 'R')

    def test_adaptive_reacceptance_ignores_edges_outside_cluster(self):
        from types import SimpleNamespace
        import cops.analysis as analysis_mod

        original_compute = analysis_mod.compute_adaptive_iat_threshold

        def fake_compute_adaptive_iat_threshold(iat_values, *args, **kwargs):
            iat_arr = np.asarray(iat_values)
            if np.any(np.isclose(iat_arr, 0.0035)):
                return {
                    'tau_star': 0.004,
                    'source': 'adaptive',
                    'bin_edges': np.array([], dtype=float),
                    'hist_counts': np.array([], dtype=int),
                }
            return {
                'tau_star': 1e-6,
                'source': 'insufficient_count',
                'bin_edges': np.array([], dtype=float),
                'hist_counts': np.array([], dtype=int),
            }

        analysis_mod.compute_adaptive_iat_threshold = fake_compute_adaptive_iat_threshold
        try:
            cfg = SimpleNamespace(
                intArrThreshMode='adaptive',
                intArrAdaptiveWindowSec=1,
                intArrBins=35,
                intArrMinCount=1,
                intArrMaxSeconds=1.0
            )
            iat = np.array([0.1, 0.002, 0.0035, 0.1])
            n = len(iat)
            p = np.arange(n)
            rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
            IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
            diameter = xr.DataArray(np.array([0.01, 0.2, 0.01, 0.01]), dims="particle", coords={"particle": p})
            ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})
            time_sec = xr.DataArray(np.array([0, 0, 1, 1]), dims="particle", coords={"particle": p})

            out_rej, out_iat, diag = analysis_mod.apply_quality_control_InterArrivalTime(
                rej, IAT, diameter, ar, xr.Dataset(),
                applyIntArrThresh=1, defaultIntArrThresh=1e-6,
                reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=0.003, probe_type=2,
                time_sec=time_sec, size_config=cfg, return_diagnostics=True
            )
        finally:
            analysis_mod.compute_adaptive_iat_threshold = original_compute

        self.assertEqual(list(diag['tau_star_source']), [2, 2, 1, 1])
        self.assertEqual(list(out_rej.values), ['0', 'S', 'S', '0'])

    def test_adaptive_cluster_excludes_fallback_rejected_boundary_particle(self):
        from types import SimpleNamespace

        def fake_compute_adaptive_iat_threshold(iat_values, *args, **kwargs):
            source = 'adaptive' if np.min(iat_values) < 1e-6 else 'insufficient_count'
            return {'tau_star': 1e-6, 'source': source}

        cfg = SimpleNamespace(
            intArrThreshMode='adaptive',
            intArrAdaptiveWindowSec=1,
            intArrBins=35,
            intArrMinCount=1,
            intArrMaxSeconds=1.0,
        )
        particle = np.arange(4)
        reject = xr.DataArray(np.array(['0'] * 4), dims='particle', coords={'particle': particle})
        iat = xr.DataArray([0.1, 5e-6, 5e-7, 0.1], dims='particle', coords={'particle': particle})
        diameter = xr.DataArray([0.01, 0.2, 0.01, 0.01], dims='particle', coords={'particle': particle})
        area_ratio = xr.DataArray(np.full(4, 0.5), dims='particle', coords={'particle': particle})
        time_sec = xr.DataArray([0, 0, 1, 1], dims='particle', coords={'particle': particle})

        with patch(
            'cops.analysis.compute_adaptive_iat_threshold',
            side_effect=fake_compute_adaptive_iat_threshold,
        ):
            out_reject, _, diagnostics = apply_quality_control_InterArrivalTime(
                reject,
                iat,
                diameter,
                area_ratio,
                xr.Dataset(),
                applyIntArrThresh=1,
                defaultIntArrThresh=1e-5,
                reaccptShatrs=1,
                reaccptD=0.05,
                reaccptMaxIAT=1e-6,
                probe_type=2,
                time_sec=time_sec,
                size_config=cfg,
                return_diagnostics=True,
            )

        self.assertEqual(list(diagnostics['tau_star_source']), [2, 2, 1, 1])
        self.assertEqual(list(out_reject.values), ['0', 'S', 'S', '0'])

    def test_probabilistic_shattering_detector_nominal(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            intArrThreshMode='probabilistic',
            intArrProbAlphaStart=0.01,
            intArrProbAlphaExtend=0.05,
            intArrProbRollingWindowSec=5,
            intArrProbMinLambda=10.0
        )
        # Sequence of IATs: edge 0 (ignored), edge 1 (short, p_i < 0.01), edge 2 (short, p_i < 0.05), edge 3 (long)
        # With min_lambda=10.0, dt=1e-5 => p_i = 1 - exp(-1e-4) ~ 1e-4 < 0.01.
        iat = np.array([1e-2, 1e-5, 1e-5, 1e-2])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        # All small particles to avoid reacceptance
        diameter = xr.DataArray(np.full(n, 0.01), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        self.assertIn('iat_p_natural', diag)
        self.assertIn('shatter_cluster_id', diag)
        self.assertIn('shatter_confidence', diag)
        self.assertEqual(diag['iat_qc_source'], 2)
        self.assertTrue(np.isnan(diag['iat_p_natural'][0]))
        # Edges 1 and 2 start/extend cluster 1. Particles 0, 1, 2 are in cluster 1.
        self.assertEqual(list(diag['shatter_cluster_id']), [1, 1, 1, 0])
        self.assertEqual(list(out_rej.values), ['S', 'S', 'S', '0'])

    def test_probabilistic_modes_use_time_sec_time_ns_for_elapsed_seconds(self):
        from types import SimpleNamespace

        n = 24
        p = np.arange(n)
        raw_ns = p.astype(np.int64) * 50_000_000
        time_sec = raw_ns // 1_000_000_000
        time_ns = raw_ns % 1_000_000_000
        bad_datetime_time = (
            np.datetime64('2020-01-01T00:00:00', 'ns')
            + raw_ns.astype('timedelta64[ns]')
        )
        ds = xr.Dataset(
            {
                "time_sec": ("particle", time_sec),
                "time_ns": ("particle", time_ns),
            },
            coords={"particle": p, "time": ("particle", bad_datetime_time)}
        )
        iat = np.full(n, 0.05)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.01), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.8), dims="particle", coords={"particle": p})

        for mode in ('probabilistic', 'probabilistic_multifeature'):
            cfg = SimpleNamespace(
                intArrThreshMode=mode,
                intArrProbAlphaStart=0.01,
                intArrProbAlphaExtend=0.05,
                intArrProbRollingWindowSec=1,
                intArrProbMinLambda=1.0
            )
            with self.subTest(mode=mode):
                _, _, diag = apply_quality_control_InterArrivalTime(
                    rej, IAT, diameter, ar, ds,
                    applyIntArrThresh=1, defaultIntArrThresh=1e-5,
                    reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
                    time_sec=ds["time_sec"], size_config=cfg, return_diagnostics=True
                )
                self.assertGreater(float(diag['poisson_lambda'][10]), 10.0)

    def test_probabilistic_negative_iat_handling(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            intArrThreshMode='probabilistic',
            intArrProbAlphaStart=0.01,
            intArrProbAlphaExtend=0.05,
            intArrProbRollingWindowSec=5,
            intArrProbMinLambda=10.0
        )
        iat = np.array([1e-2, -1e-5, 1e-5, 1e-2])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.01), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        self.assertTrue(np.isnan(diag['iat_p_natural'][1]))
        self.assertEqual(out_rej.values[1], 'I')
        self.assertGreater(diag['shatter_cluster_id'][1], 0)
        self.assertEqual(diag['shatter_cluster_id'][1], diag['shatter_cluster_id'][2])

    def test_probabilistic_edge_aware_reacceptance(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            intArrThreshMode='probabilistic',
            intArrProbAlphaStart=0.01,
            intArrProbAlphaExtend=0.05,
            intArrProbRollingWindowSec=5,
            intArrProbMinLambda=10.0
        )
        # Cluster formed by edges 1 and 2 (particles 0, 1, 2)
        # Particle 0 has diameter 0.2 (> reaccptD=0.05). Other particles have diameter 0.05.
        # Median of other particles is 0.05. 0.2 >= 2 * 0.05 (0.1), so particle 0 should be reaccepted ('R').
        iat = np.array([1e-2, 1e-5, 1e-5, 1e-2])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.array([0.2, 0.05, 0.05, 0.05]), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        self.assertEqual(list(out_rej.values), ['R', 'S', 'S', '0'])

    def test_probabilistic_all_codes_early_return(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            intArrThreshMode='probabilistic',
            intArrProbAlphaStart=0.01,
            intArrProbAlphaExtend=0.05,
            intArrProbRollingWindowSec=5,
            intArrProbMinLambda=10.0
        )
        iat = np.array([1e-2, 1e-5, 1e-5, 1e-2])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.01), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
            accepted_codes=['all'], size_config=cfg, return_diagnostics=True
        )
        self.assertIn('iat_p_natural', diag)
        self.assertIn('shatter_cluster_id', diag)
        self.assertIn('shatter_confidence', diag)
        self.assertTrue(np.all(np.isnan(diag['iat_p_natural'])))
        self.assertTrue(np.all(diag['shatter_cluster_id'] == 0))
        self.assertTrue(np.all(diag['shatter_confidence'] == 0.0))

    def test_probabilistic_high_concentration_natural_preservation(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            intArrThreshMode='probabilistic',
            intArrProbAlphaStart=0.01,
            intArrProbAlphaExtend=0.05,
            intArrProbRollingWindowSec=5,
            intArrProbMinLambda=10.0
        )
        iat = np.full(100, 1e-4)
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.01), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(coords={'time': xr.DataArray(np.cumsum(iat))}),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        self.assertTrue(np.all(out_rej.values == '0'))

    def test_probabilistic_sparse_fallback(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            intArrThreshMode='probabilistic',
            intArrProbAlphaStart=0.01,
            intArrProbAlphaExtend=0.05,
            intArrProbRollingWindowSec=5,
            intArrProbMinLambda=10.0
        )
        iat = np.array([1.0, 1e-5, 1e-5])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.01), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(coords={'time': xr.DataArray(np.cumsum(iat))}),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        self.assertEqual(list(out_rej.values), ['S', 'S', 'S'])

    def test_probabilistic_hysteresis_start_extend_boundaries(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            intArrThreshMode='probabilistic',
            intArrProbAlphaStart=0.01,
            intArrProbAlphaExtend=0.05,
            intArrProbRollingWindowSec=5,
            intArrProbMinLambda=10.0
        )
        dt_1 = -np.log(1 - 0.02) / 10.0
        dt_2 = -np.log(1 - 0.001) / 10.0
        dt_3 = -np.log(1 - 0.02) / 10.0

        iat = np.array([1.0, dt_1, dt_2, dt_3, 1.0])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.01), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(coords={'time': xr.DataArray(np.cumsum(iat))}),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        self.assertEqual(list(diag['shatter_cluster_id']), [0, 1, 1, 1, 0])

    def test_applyIntArrThresh_zero(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace()
        iat = np.array([1e-6, 1e-6, 1e-6])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["R", "H", "D"]), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.01), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=0, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )
        self.assertEqual(list(out_rej.values), ["R", "H", "D"])
        self.assertIn('tau_star', diag)

    def test_level1_netcdf_diagnostic_writing(self):
        from cops.config import SizeDistributionConfig
        from cops.analysis import apply_level1_bulk_properties_and_qc

        cfg = SizeDistributionConfig(
            intArrThreshMode='probabilistic',
            applyIntArrThresh=1,
            reaccptShatrs=1,
            intArrProbMinLambda=10.0
        )
        iat = np.array([1.0, 1e-5, 1e-5, 1.0])
        n = len(iat)
        ds = xr.Dataset(
            {
                'InterArrivalTime': xr.DataArray(iat, dims="particle"),
                'D_s': xr.DataArray(np.full(n, 10.0), dims="particle"),
                'HolroydHabit': xr.DataArray(np.full(n, 1), dims="particle"),
                'AreaRatio': xr.DataArray(np.full(n, 0.5), dims="particle"),
                'ParticleArea': xr.DataArray(np.full(n, 0.05), dims="particle"),
                'ParticleAutoReject': xr.DataArray(np.array(["0"] * n), dims="particle"),
                'time_sec': xr.DataArray(np.cumsum(iat), dims="particle"),
            },
            attrs={'Project': 'test', 'Probe_Type': '2DS'}
        )

        from configparser import ConfigParser

        cfg = ConfigParser()
        cfg.add_section('particle_size_distribution')
        cfg.set('particle_size_distribution', 'intArrThreshMode', 'probabilistic')
        cfg.set('particle_size_distribution', 'applyIntArrThresh', '1')
        cfg.set('particle_size_distribution', 'reaccptShatrs', '1')
        cfg.set('particle_size_distribution', 'intArrProbMinLambda', '10.0')
        cfg.add_section('particle_image_processing')
        cfg.set('particle_image_processing', 'tasMax', '100.0')

        ds_images = xr.Dataset({
            'tas': xr.DataArray(np.full(n, 100.0), dims="Images"),
            'overload_flag': xr.DataArray([0, 1, 0, 0], dims="Images"),
        })

        ds_out = apply_level1_bulk_properties_and_qc(ds, ds_images, cfg)
        self.assertIn('iat_p_natural', ds_out)
        self.assertIn('poisson_lambda', ds_out)
        self.assertIn('shatter_cluster_id', ds_out)
        self.assertIn('shatter_confidence', ds_out)
        np.testing.assert_array_equal(ds_out['overload_flag'].values, [0, 1, 0, 0])
        self.assertEqual(ds_out['overload_flag'].attrs['source'], 'probe_overload_flag')

        self.assertEqual(ds_out.attrs.get('iat_qc_source'), 'probabilistic')
        self.assertEqual(ds_out['poisson_lambda'].attrs.get('units'), 's-1')
        self.assertTrue(np.all(np.isfinite(ds_out['poisson_lambda'].values)))
        self.assertEqual(ds_out['shatter_cluster_id'].attrs.get('units'), '1')
        self.assertEqual(ds_out['shatter_cluster_id'].attrs.get('flag_meanings'), 'no_cluster_or_unclassified')

    def test_level1_propagates_and_uses_active_high_dmt_dof_flag(self):
        from configparser import ConfigParser
        from cops.analysis import apply_level1_bulk_properties_and_qc

        n = 3
        ds = xr.Dataset(
            {
                'InterArrivalTime': xr.DataArray(np.ones(n), dims="particle"),
                'D_s': xr.DataArray(np.full(n, 10.0), dims="particle"),
                'HolroydHabit': xr.DataArray(np.full(n, 1), dims="particle"),
                'ParticleArea': xr.DataArray(np.full(n, 0.05), dims="particle"),
                'ParticleAutoReject': xr.DataArray(np.array(["0"] * n), dims="particle"),
                'time_sec': xr.DataArray(np.arange(n, dtype=float), dims="particle"),
            },
            attrs={'Project': 'test', 'Probe_Type': 'PIP'},
        )
        ds_images = xr.Dataset(
            {
                'tas': xr.DataArray(np.full(n, 100.0), dims="Images"),
                'dof_flag': xr.DataArray([1, 0, 1], dims="Images"),
                'image_count': xr.DataArray([65535, 0, 2], dims="Images"),
            }
        )

        parser = ConfigParser()
        parser.add_section('particle_size_distribution')
        parser.set('particle_size_distribution', 'probe_type', '6')
        parser.set('particle_size_distribution', 'applyIntArrThresh', '0')
        parser.add_section('particle_image_processing')
        parser.set('particle_image_processing', 'tasMax', '100.0')

        ds_out = apply_level1_bulk_properties_and_qc(ds.copy(deep=True), ds_images, parser)

        np.testing.assert_array_equal(ds_out['dof_flag'].values, [1, 0, 1])
        self.assertEqual(ds_out['dof_flag'].dtype, np.dtype(np.uint8))
        self.assertEqual(
            ds_out['dof_flag'].attrs['flag_meanings'],
            'out_of_focus meets_depth_of_field_requirement',
        )
        np.testing.assert_array_equal(ds_out['overload_flag'].values, [0, 0, 1])
        self.assertEqual(ds_out['overload_flag'].attrs['source'], 'inferred_from_image_count')
        self.assertEqual(list(ds_out['ParticleAutoReject'].values), ["0", "D", "0"])

        with self.assertRaisesRegex(ValueError, "expected 3 values, got shape \\(2,\\)"):
            apply_level1_bulk_properties_and_qc(
                ds.copy(deep=True), ds_images.isel(Images=slice(0, 2)), parser
            )

    def test_level1_preserves_missing_dmt_dof_flag_without_rejecting(self):
        from configparser import ConfigParser
        from cops.analysis import apply_level1_bulk_properties_and_qc

        n = 3
        ds = xr.Dataset(
            {
                'InterArrivalTime': xr.DataArray(np.ones(n), dims="particle"),
                'D_s': xr.DataArray(np.full(n, 10.0), dims="particle"),
                'HolroydHabit': xr.DataArray(np.full(n, 1), dims="particle"),
                'ParticleArea': xr.DataArray(np.full(n, 0.05), dims="particle"),
                'ParticleAutoReject': xr.DataArray(np.array(["0"] * n), dims="particle"),
                'time_sec': xr.DataArray(np.arange(n, dtype=float), dims="particle"),
            },
            attrs={'Project': 'test', 'Probe_Type': 'PIP'},
        )
        ds_images = xr.Dataset(
            {
                'tas': xr.DataArray(np.full(n, 100.0), dims="Images"),
                'dof_flag': xr.DataArray([1.0, np.nan, 0.0], dims="Images"),
            }
        )

        parser = ConfigParser()
        parser.add_section('particle_size_distribution')
        parser.set('particle_size_distribution', 'probe_type', '6')
        parser.set('particle_size_distribution', 'applyIntArrThresh', '0')
        parser.add_section('particle_image_processing')
        parser.set('particle_image_processing', 'tasMax', '100.0')

        with patch("cops.analysis.logger.warning") as warning:
            ds_out = apply_level1_bulk_properties_and_qc(
                ds.copy(deep=True), ds_images, parser
            )

        np.testing.assert_array_equal(ds_out['dof_flag'].values, [1, 255, 0])
        self.assertEqual(ds_out['dof_flag'].dtype, np.dtype(np.uint8))
        self.assertEqual(ds_out['dof_flag'].attrs['_FillValue'], np.uint8(255))
        self.assertEqual(list(ds_out['ParticleAutoReject'].values), ["0", "0", "D"])
        warning.assert_any_call(
            "The core-group 'dof_flag' contains %d missing value(s); preserving "
            "them as fill values and excluding them from depth-of-field rejection.",
            1,
        )

        invalid_images = ds_images.copy(deep=True)
        invalid_images['dof_flag'] = xr.DataArray([1, 2, 0], dims="Images")
        with self.assertRaisesRegex(ValueError, "0 or 1, or be missing"):
            apply_level1_bulk_properties_and_qc(
                ds.copy(deep=True), invalid_images, parser
            )

    def test_level1_uses_user_tas_when_core_tas_is_missing(self):
        from configparser import ConfigParser
        from cops.analysis import apply_level1_bulk_properties_and_qc

        n = 3
        ds = xr.Dataset(
            {
                'InterArrivalTime': xr.DataArray(np.ones(n), dims="particle"),
                'D_s': xr.DataArray(np.full(n, 10.0), dims="particle"),
                'HolroydHabit': xr.DataArray(np.full(n, 1), dims="particle"),
                'ParticleArea': xr.DataArray(np.full(n, 0.05), dims="particle"),
                'ParticleAutoReject': xr.DataArray(np.array(["0"] * n), dims="particle"),
                'time_sec': xr.DataArray(np.arange(n, dtype=float), dims="particle"),
            },
            attrs={'Project': 'test', 'Probe_Type': 'PIP'}
        )

        parser = ConfigParser()
        parser.add_section('particle_size_distribution')
        parser.set('particle_size_distribution', 'applyIntArrThresh', '0')
        parser.add_section('particle_image_processing')
        parser.set('particle_image_processing', 'tasMax', '170.0')

        ds_out = apply_level1_bulk_properties_and_qc(
            ds.copy(deep=True), xr.Dataset(), parser, tas=100.0
        )

        np.testing.assert_allclose(ds_out['tas'].values, 100.0)
        self.assertEqual(ds_out['tas'].dims, ('particle',))
        self.assertEqual(ds_out['tas'].attrs['units'], 'm s-1')
        self.assertEqual(ds_out.attrs['tas_source'], 'user_input_constant')
        self.assertEqual(ds_out.attrs['tas_user_input'], 100.0)

        with self.assertRaisesRegex(ValueError, "does not contain 'tas'"):
            apply_level1_bulk_properties_and_qc(
                ds.copy(deep=True), xr.Dataset(), parser
            )

        with self.assertRaisesRegex(ValueError, "finite, positive number"):
            apply_level1_bulk_properties_and_qc(
                ds.copy(deep=True), xr.Dataset(), parser, tas=0.0
            )

        aligned_tas = np.array([90.0, 100.0, 110.0])
        with self.assertWarnsRegex(UserWarning, "already aligned"):
            ds_aligned = apply_level1_bulk_properties_and_qc(
                ds.copy(deep=True), xr.Dataset(), parser, tas=aligned_tas
            )
        np.testing.assert_allclose(ds_aligned['tas'].values, aligned_tas)
        self.assertEqual(ds_aligned.attrs['tas_source'], 'user_input_aligned_array')
        self.assertEqual(ds_aligned.attrs['tas_alignment'], 'assumed_particle_order')

        with self.assertRaisesRegex(ValueError, "expected 3, got 2"):
            apply_level1_bulk_properties_and_qc(
                ds.copy(deep=True), xr.Dataset(), parser, tas=np.array([90.0, 100.0])
            )

        time_aware_tas = xr.DataArray(
            [90.0, 110.0],
            dims=('tas_sample',),
            coords={'time_sec': ('tas_sample', [0.0, 1.0])},
        )
        with self.assertWarnsRegex(UserWarning, "outside the supplied tas time range"):
            ds_interpolated = apply_level1_bulk_properties_and_qc(
                ds.copy(deep=True), xr.Dataset(), parser, tas=time_aware_tas
            )
        # The first two particles are within the supplied time range; the final
        # particle retains the nearest endpoint TAS rather than being discarded.
        np.testing.assert_allclose(ds_interpolated['tas'].values, [90.0, 110.0, 110.0])
        self.assertEqual(ds_interpolated.attrs['tas_source'], 'user_input_time_series')
        self.assertEqual(ds_interpolated.attrs['tas_interpolation_method'], 'linear')
        self.assertEqual(ds_interpolated.attrs['tas_extrapolation_method'], 'nearest_endpoint')
        self.assertEqual(ds_interpolated.attrs['tas_extrapolated_particle_count'], 1)

    def test_level1_bulk_and_qc_can_be_disabled(self):
        from configparser import ConfigParser
        from cops.analysis import apply_level1_bulk_properties_and_qc

        particle_area = np.array([0.05, 0.10, 0.15])
        particle_reject = np.array(["0", "H", "0"])
        inter_arrival_time = np.array([0.0, 1e-6, 2e-6])
        ds = xr.Dataset(
            {
                'ParticleArea': xr.DataArray(particle_area, dims='particle'),
                'ParticleAutoReject': xr.DataArray(particle_reject, dims='particle'),
                'InterArrivalTime': xr.DataArray(inter_arrival_time, dims='particle'),
                'time_sec': xr.DataArray(np.arange(3, dtype=float), dims='particle'),
            }
        )

        parser = ConfigParser()
        parser.add_section('particle_image_processing')
        parser.set('particle_image_processing', 'applyLevel1BulkAndQC', '0')

        geometry_only = apply_level1_bulk_properties_and_qc(
            ds.copy(deep=True), xr.Dataset(), parser
        )
        self.assertEqual(geometry_only.attrs['level1_bulk_qc_status'], 'disabled')
        self.assertNotIn('tas', geometry_only)
        self.assertNotIn('particle_mass', geometry_only)
        self.assertNotIn('particle_phase', geometry_only)
        self.assertNotIn('iat_qc_source', geometry_only.attrs)
        np.testing.assert_array_equal(geometry_only['ParticleArea'].values, particle_area)
        np.testing.assert_array_equal(geometry_only['ParticleAutoReject'].values, particle_reject)
        np.testing.assert_array_equal(geometry_only['InterArrivalTime'].values, inter_arrival_time)

        geometry_with_tas = apply_level1_bulk_properties_and_qc(
            ds.copy(deep=True), xr.Dataset(), parser, tas=100.0
        )
        self.assertEqual(geometry_with_tas.attrs['level1_bulk_qc_status'], 'disabled')
        self.assertEqual(geometry_with_tas.attrs['tas_source'], 'user_input_constant')
        np.testing.assert_allclose(geometry_with_tas['tas'].values, 100.0)
        self.assertNotIn('particle_mass', geometry_with_tas)

    def test_level1_iat_qc_source_all_modes(self):
        from configparser import ConfigParser
        from cops.analysis import apply_level1_bulk_properties_and_qc

        iat = np.array([1.0, 1e-6, 1e-6, 1.0])
        n = len(iat)
        ds_template = xr.Dataset(
            {
                'InterArrivalTime': xr.DataArray(iat, dims="particle"),
                'D_s': xr.DataArray(np.full(n, 10.0), dims="particle"),
                'HolroydHabit': xr.DataArray(np.full(n, 1), dims="particle"),
                'AreaRatio': xr.DataArray(np.full(n, 0.5), dims="particle"),
                'ParticleArea': xr.DataArray(np.full(n, 0.05), dims="particle"),
                'ParticleAutoReject': xr.DataArray(np.array(["0"] * n), dims="particle"),
                'time_sec': xr.DataArray(np.cumsum(iat), dims="particle"),
            },
            attrs={'Project': 'test', 'Probe_Type': '2DS'}
        )
        ds_images = xr.Dataset(
            {'tas': xr.DataArray(np.full(n, 100.0), dims="Images")}
        )

        for mode in ('fixed', 'adaptive', 'probabilistic', 'probabilistic_multifeature'):
            with self.subTest(mode=mode):
                parser = ConfigParser()
                parser.add_section('particle_size_distribution')
                parser.set('particle_size_distribution', 'intArrThreshMode', mode)
                parser.set('particle_size_distribution', 'applyIntArrThresh', '1')
                parser.set('particle_size_distribution', 'reaccptShatrs', '1')
                parser.set('particle_size_distribution', 'intArrProbMinLambda', '10.0')
                parser.add_section('particle_image_processing')
                parser.set('particle_image_processing', 'tasMax', '100.0')

                ds_out = apply_level1_bulk_properties_and_qc(
                    ds_template.copy(deep=True),
                    ds_images,
                    parser
                )
                self.assertEqual(ds_out.attrs.get('iat_qc_source'), mode)

    def test_accepted_codes_tuple(self):
        from cops.config import SizeDistributionConfig
        cfg_tuple = SizeDistributionConfig(
            intArrThreshMode='probabilistic_multifeature',
            accepted_codes=('all',)
        )
        iat = np.array([1.0, 1e-5, 1e-5, 1.0])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0"] * n), dims="particle", coords={"particle": p})
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.full(n, 0.01), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.5), dims="particle", coords={"particle": p})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, xr.Dataset(),
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1e-3, probe_type=2,
            size_config=cfg_tuple, return_diagnostics=True,
            accepted_codes=cfg_tuple.accepted_codes
        )
        self.assertEqual(list(out_rej.values), ["0"] * n)
        self.assertIn('shatter_cluster_id', diag)

    def test_probabilistic_multifeature_scoring_and_clustering(self):
        from cops.config import SizeDistributionConfig
        cfg = SizeDistributionConfig(
            intArrThreshMode='probabilistic_multifeature',
            intArrMFScoreStart=0.6,
            intArrMFScoreExtend=0.4,
            intArrMFIatWeight=0.5,
            intArrMFDensityWeight=0.2,
            intArrMFSizeWeight=0.2,
            intArrMFFragmentWeight=0.1,
            intArrMFMorphWeight=0.0,
            intArrMFSmallDiameterMm=0.2,
            intArrMFParentRatio=2.0,
            intArrMFDensityEdgeHalfWindow=2,
            intArrMFDensityMaxSeconds=1.0,
            reaccptShatrs=1,
            reaccptD=0.05,
            reaccptMaxIAT=1.0
        )

        iat = np.array([1.0, 1e-6, 1e-6, 1e-6, 1.0])
        n = len(iat)
        p = np.arange(n)
        rej = xr.DataArray(np.array(["0", "0", "0", "0", "0"]), dims="particle", coords={"particle": p})
        rej[1] = "O"  # pre-existing QC flag
        IAT = xr.DataArray(iat, dims="particle", coords={"particle": p})
        diameter = xr.DataArray(np.array([0.1, 0.1, 0.5, 0.1, 0.1]), dims="particle", coords={"particle": p})
        ar = xr.DataArray(np.full(n, 0.8), dims="particle", coords={"particle": p})
        ds = xr.Dataset({'time': xr.DataArray(np.cumsum(iat), dims="particle")})

        out_rej, out_iat, diag = apply_quality_control_InterArrivalTime(
            rej, IAT, diameter, ar, ds,
            applyIntArrThresh=1, defaultIntArrThresh=1e-5,
            reaccptShatrs=1, reaccptD=0.05, reaccptMaxIAT=1.0, probe_type=2,
            size_config=cfg, return_diagnostics=True
        )

        self.assertEqual(diag['shatter_score'][0], 0.0)
        self.assertEqual(diag['iat_score'][0], 0.0)
        self.assertEqual(diag['burst_density_score'][0], 0.0)
        self.assertEqual(diag['size_contrast_score'][0], 0.0)
        self.assertEqual(diag['small_fragment_score'][0], 0.0)
        self.assertEqual(diag['morphology_score'][0], 0.0)
        self.assertGreater(diag['shatter_cluster_id'][0], 0)

        self.assertGreater(diag['shatter_cluster_id'][2], 0)

        roles = diag['shatter_role']
        self.assertEqual(roles[0], 1)
        self.assertEqual(roles[1], 3)
        self.assertEqual(roles[2], 2)
        self.assertEqual(roles[3], 1)

        self.assertEqual(out_rej[0], "S")
        self.assertEqual(out_rej[1], "O")
        self.assertEqual(out_rej[2], "R")
        self.assertEqual(out_rej[3], "S")

    def test_multifeature_negative_incoming_edge_preserves_valid_cluster(self):
        from cops.analysis import compute_multifeature_shattering_clusters

        shatter_score = np.array([0.0, 0.0, 0.9, 0.0], dtype=np.float32)
        particle_diameter = np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float64)
        is_accepted = np.array([True, False, True, True])
        reject_codes = np.array(["0", "I", "0", "0"])
        iat = np.array([1.0, 0.0, 1e-6, 1.0], dtype=np.float64)
        orig_negative_iat = np.array([False, True, False, False])

        cluster_id, confidence, role, out_rej = compute_multifeature_shattering_clusters(
            shatter_score,
            particle_diameter,
            is_accepted,
            reject_codes,
            reaccptShatrs=0,
            reaccptD=0.05,
            reaccptMaxIAT=1e-5,
            parent_ratio=2.0,
            mf_score_start=0.75,
            mf_score_extend=0.55,
            iat_arr=iat,
            orig_negative_iat=orig_negative_iat,
        )

        self.assertGreater(cluster_id[1], 0)
        self.assertEqual(cluster_id[1], cluster_id[2])
        self.assertEqual(confidence[1], shatter_score[2])
        self.assertEqual(role[1], 3)
        self.assertEqual(role[2], 1)
        self.assertEqual(out_rej[1], "I")
        self.assertEqual(out_rej[2], "S")

    def test_probabilistic_negative_incoming_edge_preserves_valid_cluster(self):
        from cops.analysis import compute_probabilistic_shattering_clusters

        iat = np.array([1.0, 0.0, 1e-6, 1.0], dtype=np.float64)
        orig_negative_iat = np.array([False, True, False, False])
        particle_diameter = np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float64)
        is_accepted = np.array([True, False, True, True])
        reject_codes = np.array(["0", "I", "0", "0"])

        p_i, cluster_id, confidence, out_rej, lambda_t = compute_probabilistic_shattering_clusters(
            np.cumsum(iat),
            iat,
            orig_negative_iat,
            particle_diameter,
            is_accepted,
            reject_codes,
            alpha_start=0.01,
            alpha_extend=0.05,
            window_sec=5,
            min_lambda=10.0,
            reaccptShatrs=0,
            reaccptD=0.05,
            reaccptMaxIAT=1e-5,
        )

        self.assertGreater(cluster_id[1], 0)
        self.assertEqual(cluster_id[1], cluster_id[2])
        self.assertGreater(confidence[2], 0.0)
        self.assertEqual(out_rej[1], "I")
        self.assertEqual(out_rej[2], "S")

    def test_probabilistic_multifeature_level1_netcdf(self):
        from cops.config import SizeDistributionConfig
        from cops.analysis import apply_level1_bulk_properties_and_qc

        iat = np.array([1.0, 1e-6, 1e-6, 1.0])
        n = len(iat)
        ds = xr.Dataset(
            {
                'InterArrivalTime': xr.DataArray(iat, dims="particle"),
                'D_s': xr.DataArray(np.full(n, 10.0), dims="particle"),
                'HolroydHabit': xr.DataArray(np.full(n, 1), dims="particle"),
                'AreaRatio': xr.DataArray(np.full(n, 0.5), dims="particle"),
                'ParticleArea': xr.DataArray(np.full(n, 0.05), dims="particle"),
                'ParticleAutoReject': xr.DataArray(np.array(["0"] * n), dims="particle"),
                'time_sec': xr.DataArray(np.cumsum(iat), dims="particle"),
            },
            attrs={'Project': 'test', 'Probe_Type': '2DS'}
        )

        from configparser import ConfigParser
        parser = ConfigParser()
        parser.add_section('particle_size_distribution')
        parser.set('particle_size_distribution', 'intArrThreshMode', 'probabilistic_multifeature')
        parser.set('particle_size_distribution', 'applyIntArrThresh', '1')
        parser.set('particle_size_distribution', 'reaccptShatrs', '1')
        parser.set('particle_size_distribution', 'intArrMFWriteComponentDiagnostics', '1')
        parser.add_section('particle_image_processing')
        parser.set('particle_image_processing', 'tasMax', '100.0')

        ds_images = xr.Dataset(
            {'tas': xr.DataArray(np.full(n, 100.0), dims="Images")}
        )

        ds_out = apply_level1_bulk_properties_and_qc(ds.copy(deep=True), ds_images, parser)
        self.assertIn('shatter_score', ds_out)
        self.assertIn('shatter_role', ds_out)
        self.assertIn('iat_score', ds_out)

        parser.set('particle_size_distribution', 'intArrMFWriteComponentDiagnostics', '0')
        ds_out_default = apply_level1_bulk_properties_and_qc(ds.copy(deep=True), ds_images, parser)
        self.assertIn('shatter_score', ds_out_default)
        self.assertNotIn('iat_score', ds_out_default)

    def test_level1_qc_outputs_follow_variable_registry(self):
        from configparser import ConfigParser
        from cops.analysis import apply_level1_bulk_properties_and_qc
        from cops.variables import LEVEL_1_VARIABLES

        iat = np.array([1.0, 1e-6, 1e-6, 1.0])
        n = len(iat)
        ds = xr.Dataset(
            {
                'InterArrivalTime': xr.DataArray(iat, dims="particle"),
                'D_s': xr.DataArray(np.full(n, 10.0), dims="particle"),
                'HolroydHabit': xr.DataArray(np.full(n, 1), dims="particle"),
                'AreaRatio': xr.DataArray(np.full(n, 0.5), dims="particle"),
                'ParticleArea': xr.DataArray(np.full(n, 0.05), dims="particle"),
                'ParticleAutoReject': xr.DataArray(np.array(["0"] * n), dims="particle"),
                'time_sec': xr.DataArray(np.cumsum(iat), dims="particle"),
            },
            attrs={'Project': 'test', 'Probe_Type': '2DS'}
        )
        ds_images = xr.Dataset({'tas': xr.DataArray(np.full(n, 100.0), dims="Images")})
        modes = {
            'adaptive': {},
            'probabilistic': {'intArrProbMinLambda': '10.0'},
            'probabilistic_multifeature': {'intArrMFWriteComponentDiagnostics': '1'},
        }
        for mode, extra in modes.items():
            parser = ConfigParser()
            parser.add_section('particle_size_distribution')
            parser.set('particle_size_distribution', 'intArrThreshMode', mode)
            parser.set('particle_size_distribution', 'applyIntArrThresh', '1')
            for key, value in extra.items():
                parser.set('particle_size_distribution', key, value)
            parser.add_section('particle_image_processing')
            parser.set('particle_image_processing', 'tasMax', '100.0')

            ds_out = apply_level1_bulk_properties_and_qc(ds.copy(deep=True), ds_images, parser)
            for name in set(ds_out.data_vars) - set(ds.data_vars):
                with self.subTest(mode=mode, variable=name):
                    self.assertIn(name, LEVEL_1_VARIABLES)
                    meta = LEVEL_1_VARIABLES[name]
                    dims = (meta['dims'],) if isinstance(meta['dims'], str) else tuple(meta['dims'])
                    self.assertEqual(ds_out[name].dims, dims)
                    self.assertEqual(ds_out[name].dtype, np.dtype(meta['dtype']))
                    self.assertEqual(set(ds_out[name].attrs), set(meta['attrs']))
                    for key, value in meta['attrs'].items():
                        np.testing.assert_array_equal(ds_out[name].attrs[key], value)

    def test_apply_level1_and_qc_empty_dataset(self):
        """Test that empty datasets with zero particles are processed without crash."""
        # Create empty dataset with 0 particles
        ds = xr.Dataset(
            {
                'ParticleAutoReject': (('particle',), np.array([], dtype='|S1')),
                'InterArrivalTime': (('particle',), np.array([], dtype=float)),
                'ParticleArea': (('particle',), np.array([], dtype=float)),
                'ParticleLength': (('particle',), np.array([], dtype=float)),
                'ParticleWidth': (('particle',), np.array([], dtype=float)),
                'ParticleDiameter_MinR': (('particle',), np.array([], dtype=float)),
                'ParticleDiameter_AreaR': (('particle',), np.array([], dtype=float)),
                'D_eq': (('particle',), np.array([], dtype=float)),
                'HolroydHabit': (('particle',), np.array([], dtype='|S1')),
                'center_in': (('particle',), np.array([], dtype=np.byte)),
                'all_in': (('particle',), np.array([], dtype=np.byte)),
                'tas': (('particle',), np.array([], dtype=float)),
                'D_t': (('particle',), np.array([], dtype=float)),
            },
            coords={
                'particle': np.array([], dtype=int),
            }
        )
        ds.attrs['start_date'] = '2026-07-03 00:00:00'
        ds.attrs['probe_type'] = 2
        ds.attrs['diode_num'] = 128
        ds.attrs['diode_size'] = 0.01
        ds.attrs['tasMax'] = 100.0
        ds.attrs['bin_edges'] = np.arange(0.005, 2.565, 0.01)
        ds.attrs['bin_width'] = np.diff(ds.attrs['bin_edges'])
        ds.attrs['armdst'] = 70.0
        ds.attrs['SAmethod'] = 0
        ds.attrs['diameter_choice'] = 1
        ds.attrs['applyIntArrThresh'] = 1
        ds.attrs['defaultIntArrThresh'] = 1e-5
        ds.attrs['reaccptShatrs'] = 0
        ds.attrs['reaccptD'] = 50.0
        ds.attrs['reaccptMaxIAT'] = 1e-4
        ds.attrs['iCreateAspectRatio'] = 0
        ds.attrs['iCreateBad'] = 0

        # Run size_distribution_segment on empty dataset
        from cops.analysis import size_distribution_segment
        ds_SD = size_distribution_segment(ds)

        # Output should be valid, dimensions are correct, but variables are skipped if empty
        self.assertEqual(ds_SD.attrs['DoFConstant'], 8.12)
        self.assertEqual(ds_SD.sizes['bins'], len(ds.attrs['bin_edges']) - 1)
        self.assertIn('n_D', ds_SD)
        self.assertIn('active_sample_time', ds_SD)
        self.assertNotIn('sum_IntArr', ds_SD)
        self.assertTrue(np.isnan(ds_SD['n_D'].values).all())
        self.assertEqual(ds_SD['active_sample_time'].item(), 1.0)
        self.assertEqual(ds_SD['overload_correction_status'].item(), 2)

        # A standalone segment must honor strict invalidation even when no
        # grouped overload allocation was attached upstream.
        ds.attrs['missing_overload_policy'] = 'invalidate'
        ds_SD_invalid = size_distribution_segment(ds)
        self.assertTrue(np.isnan(ds_SD_invalid['active_sample_time'].item()))
        self.assertEqual(
            ds_SD_invalid['overload_correction_status'].item(),
            3,
        )

    def test_calculate_particle_image_level1_variables_parallel_empty(self):
        """Test calculate_particle_image_level1_variables_parallel with empty images."""
        class MockSPIFAttr:
            start_date = '2026-07-03 00:00:00'
            institution = 'Mock'
            project = 'MockProj'

        class MockIMHeader:
            pixels = xr.DataArray(128)
            resolution = xr.DataArray(10)
            instrument_name = '2DS'

        ds_images = xr.Dataset(
            {
                'image_sec': (('Images',), np.array([], dtype=int)),
                'image_ns': (('Images',), np.array([], dtype=int)),
                'image_len': (('Images',), np.array([], dtype=int)),
                'image': (('Images', 'slice', 'diode'), np.zeros((0, 0, 128), dtype=bool)),
            },
            coords={'Images': np.array([], dtype=int)}
        )

        from configparser import ConfigParser
        from cops.config import ensure_probe_config
        config = ensure_probe_config(ConfigParser())

        from cops.analysis import calculate_particle_image_level1_variables_parallel
        ds_out = calculate_particle_image_level1_variables_parallel(
            MockSPIFAttr(), MockIMHeader(), ds_images, config
        )

        # Output should be valid, dimensions are correct, but variables are skipped if empty
        self.assertEqual(ds_out.sizes['particle'], 0)
        self.assertNotIn('ParticleLength', ds_out)

    def test_entrypoints_in_place_and_separate_files(self):
        """Test public entrypoints in both in-place and separate-file modes."""
        import tempfile
        import os
        import uuid
        from cops.analysis import process_spif_image_append_level1_data, process_spif_level1_append_level2_data

        with tempfile.TemporaryDirectory() as tmpdir:
            project_name = f"ENTRYPROJ_{uuid.uuid4().hex}"
            config_path = os.path.join(tmpdir, f"{project_name}.2DS.ini")
            with open(config_path, "w") as f:
                f.write(SYNTHETIC_CONFIG_CONTENT + "DoFConstant = 5.5\n")

            # Mode A: In-place Level-1 and Level-2 processing
            inplace_path = os.path.join(tmpdir, "inplace.nc")
            create_synthetic_spif(inplace_path, project=project_name, probe="2DS")

            process_spif_image_append_level1_data(inplace_path, output_spif_path=None, parallel_method="serial")

            ds_l1 = xr.open_dataset(inplace_path, group="2DS/level-1", decode_times=False)
            self.assertEqual(ds_l1.sizes["particle"], 3)
            self.assertIn("ParticleLength", ds_l1)
            ds_l1.close()

            process_spif_level1_append_level2_data(inplace_path, output_spif_path=None, parallel_method="serial")

            ds_l2 = xr.open_dataset(inplace_path, group="2DS/level-2", decode_times=False)
            self.assertIn("n_D", ds_l2)
            self.assertIn("bin_edges", ds_l2)
            self.assertNotIn("bin_dD", ds_l2)
            self.assertNotIn("bin_edges", ds_l2.attrs)
            self.assertNotIn("bin_width", ds_l2.attrs)
            self.assertEqual(ds_l2.attrs["DoFConstant"], 5.5)
            ds_l2.close()

            # Mode D: Missing core TAS with a user-supplied constant propagated through Level-2
            fallback_path = os.path.join(tmpdir, "fallback_tas.nc")
            create_synthetic_spif(
                fallback_path,
                project=project_name,
                probe="2DS",
                include_tas=False,
            )

            process_spif_image_append_level1_data(
                fallback_path,
                output_spif_path=None,
                parallel_method="serial",
                tas=100.0,
            )

            ds_l1 = xr.open_dataset(fallback_path, group="2DS/level-1", decode_times=False)
            self.assertIn("tas", ds_l1)
            np.testing.assert_allclose(ds_l1["tas"].values, 100.0)
            self.assertEqual(ds_l1.attrs["tas_source"], "user_input_constant")
            ds_l1.close()

            process_spif_level1_append_level2_data(
                fallback_path,
                output_spif_path=None,
                parallel_method="serial",
            )

            ds_l2 = xr.open_dataset(fallback_path, group="2DS/level-2", decode_times=False)
            self.assertIn("n_D", ds_l2)
            ds_l2.close()

            # Mode E: Geometry-only Level-1 does not require TAS and omits bulk/QC outputs
            geometry_config_path = os.path.join(tmpdir, f"{project_name}.geometry-only.2DS.ini")
            geometry_config = SYNTHETIC_CONFIG_CONTENT.replace(
                "tasMax = 150.0",
                "tasMax = 150.0\napplyLevel1BulkAndQC = 0",
            )
            with open(geometry_config_path, "w") as f:
                f.write(geometry_config)

            geometry_path = os.path.join(tmpdir, "geometry_only.nc")
            create_synthetic_spif(
                geometry_path,
                project=project_name,
                probe="2DS",
                include_tas=False,
            )
            process_spif_image_append_level1_data(
                geometry_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=geometry_config_path,
            )

            ds_l1 = xr.open_dataset(geometry_path, group="2DS/level-1", decode_times=False)
            self.assertEqual(ds_l1.attrs["applyLevel1BulkAndQC"], 0)
            self.assertEqual(ds_l1.attrs["level1_bulk_qc_status"], "disabled")
            self.assertNotIn("tas", ds_l1)
            self.assertNotIn("particle_mass", ds_l1)
            self.assertNotIn("particle_phase", ds_l1)
            ds_l1.close()

            # Geometry-only Level-1 can retain supplied TAS for Level-2 fallback calculations
            geometry_tas_path = os.path.join(tmpdir, "geometry_only_with_tas.nc")
            create_synthetic_spif(
                geometry_tas_path,
                project=project_name,
                probe="2DS",
                include_tas=False,
            )
            process_spif_image_append_level1_data(
                geometry_tas_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=geometry_config_path,
                tas=100.0,
            )
            process_spif_level1_append_level2_data(
                geometry_tas_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=geometry_config_path,
            )

            ds_l2 = xr.open_dataset(geometry_tas_path, group="2DS/level-2", decode_times=False)
            self.assertIn("n_D", ds_l2)
            ds_l2.close()

            # Mode B: Separate output file Level-1 and Level-2 processing
            in_path = os.path.join(tmpdir, "separate_input.nc")
            l1_path = os.path.join(tmpdir, "separate_l1.nc")
            l2_path = os.path.join(tmpdir, "separate_l2.nc")
            create_synthetic_spif(in_path, project=project_name, probe="2DS")

            process_spif_image_append_level1_data(in_path, output_spif_path=l1_path, parallel_method="serial")

            ds_l1 = xr.open_dataset(l1_path, group="2DS/level-1", decode_times=False)
            self.assertEqual(ds_l1.sizes["particle"], 3)
            ds_l1.close()

            process_spif_level1_append_level2_data(l1_path, output_spif_path=l2_path, parallel_method="serial")

            ds_l1_copied = xr.open_dataset(l2_path, group="2DS/level-1", decode_times=False)
            self.assertEqual(ds_l1_copied.sizes["particle"], 3)
            ds_l1_copied.close()
            ds_l2 = xr.open_dataset(l2_path, group="2DS/level-2", decode_times=False)
            self.assertIn("n_D", ds_l2)
            self.assertEqual(ds_l2.attrs["DoFConstant"], 5.5)
            ds_l2.close()

            # Mode C: Nested groups A/B
            nested_path = os.path.join(tmpdir, "nested.nc")
            create_synthetic_spif(nested_path, project=project_name, probe="2DS", nested=True)
            process_spif_image_append_level1_data(nested_path, output_spif_path=None, parallel_method="serial")
            ds_l1 = xr.open_dataset(nested_path, group="A/B/level-1", decode_times=False)
            self.assertEqual(ds_l1.sizes["particle"], 3)
            ds_l1.close()

    def test_level2_group_uses_configured_five_second_interval(self):
        """Verify config attributes survive grouping and reach each Level-2 segment."""
        import os
        import tempfile
        import uuid
        from cops.analysis import (
            process_spif_image_append_level1_data,
            process_spif_level1_append_level2_data,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            project_name = f"INTERVALPROJ_{uuid.uuid4().hex}"
            config_path = os.path.join(tmpdir, f"{project_name}.2DS.ini")
            with open(config_path, "w") as config_file:
                config_file.write(
                    SYNTHETIC_CONFIG_CONTENT + "time_interval_sec = 5\n"
                )

            spif_path = os.path.join(tmpdir, "five_second_interval.nc")
            create_synthetic_spif(
                spif_path,
                project=project_name,
                probe="2DS",
                include_overload=True,
            )

            process_spif_image_append_level1_data(
                spif_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=config_path,
            )
            process_spif_level1_append_level2_data(
                spif_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=config_path,
            )

            with xr.open_dataset(
                spif_path,
                group="2DS/level-2",
                decode_times=False,
            ) as ds_level2:
                self.assertEqual(ds_level2.attrs["time_interval_sec"], 5)
                self.assertEqual(ds_level2.attrs["Time_Interval"], "5 seconds")
                self.assertEqual(
                    ds_level2.time_sec.attrs["time_interval"], "5 seconds"
                )
                np.testing.assert_allclose(
                    ds_level2["active_sample_time"].values,
                    5.0,
                )

    def test_level2_missing_overload_source_defaults_to_nominal_with_status(self):
        """Legacy inputs stay usable while explicitly reporting unavailable correction."""
        import os
        import tempfile
        import uuid
        from cops.analysis import (
            process_spif_image_append_level1_data,
            process_spif_level1_append_level2_data,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            project_name = f"OVERLOADPROJ_{uuid.uuid4().hex}"
            config_path = os.path.join(tmpdir, f"{project_name}.2DS.ini")
            with open(config_path, "w") as config_file:
                config_file.write(SYNTHETIC_CONFIG_CONTENT)

            spif_path = os.path.join(tmpdir, "missing_overload.nc")
            create_synthetic_spif(spif_path, project=project_name, probe="2DS")

            process_spif_image_append_level1_data(
                spif_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=config_path,
            )
            process_spif_level1_append_level2_data(
                spif_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=config_path,
            )

            with xr.open_dataset(
                spif_path,
                group="2DS/level-1",
                decode_times=False,
            ) as ds_level1:
                assert ds_level1["overload_flag"].attrs["source"] == "unavailable"
                assert np.isnan(ds_level1["overload_flag"].values).all()

            with xr.open_dataset(
                spif_path,
                group="2DS/level-2",
                decode_times=False,
            ) as ds_level2:
                np.testing.assert_allclose(
                    ds_level2["active_sample_time"].values,
                    1.0,
                )
                np.testing.assert_array_equal(
                    ds_level2["overload_correction_status"].values,
                    [2, 2, 2],
                )
                assert np.isfinite(ds_level2["sample_vol"].values).all()
                assert ds_level2.attrs["missing_overload_policy"] == "warn_nominal"
                assert ds_level2.attrs["overload_correction_source"] == "unavailable"

    def test_level2_missing_overload_source_can_invalidate_science(self):
        """Strict invalidation remains available as an explicit policy."""
        import os
        import tempfile
        import uuid
        from cops.analysis import (
            process_spif_image_append_level1_data,
            process_spif_level1_append_level2_data,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            project_name = f"OVERLOADINVALID_{uuid.uuid4().hex}"
            config_path = os.path.join(tmpdir, f"{project_name}.2DS.ini")
            with open(config_path, "w") as config_file:
                config_file.write(
                    SYNTHETIC_CONFIG_CONTENT
                    + "missing_overload_policy = invalidate\n"
                )

            spif_path = os.path.join(tmpdir, "missing_overload_invalid.nc")
            create_synthetic_spif(spif_path, project=project_name, probe="2DS")

            process_spif_image_append_level1_data(
                spif_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=config_path,
            )
            process_spif_level1_append_level2_data(
                spif_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=config_path,
            )

            with xr.open_dataset(
                spif_path,
                group="2DS/level-2",
                decode_times=False,
            ) as ds_level2:
                assert np.isnan(
                    ds_level2["active_sample_time"].values
                ).all()
                assert np.isnan(ds_level2["sample_vol"].values).all()
                np.testing.assert_array_equal(
                    ds_level2["overload_correction_status"].values,
                    [3, 3, 3],
                )
                assert ds_level2.attrs["missing_overload_policy"] == "invalidate"

    def test_level2_splits_first_particle_overload_at_group_boundary(self):
        """A crossing IAT contributes to both adjacent Level-2 intervals."""
        import os
        import tempfile
        import uuid
        from cops.analysis import (
            process_spif_image_append_level1_data,
            process_spif_level1_append_level2_data,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            project_name = f"OVERLOADBOUNDARY_{uuid.uuid4().hex}"
            config_path = os.path.join(tmpdir, f"{project_name}.2DS.ini")
            with open(config_path, "w") as config_file:
                config_file.write(SYNTHETIC_CONFIG_CONTENT)

            spif_path = os.path.join(tmpdir, "boundary_overload.nc")
            create_synthetic_spif(
                spif_path,
                project=project_name,
                probe="2DS",
                overload_flags=[0, 1, 0],
            )

            process_spif_image_append_level1_data(
                spif_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=config_path,
            )
            process_spif_level1_append_level2_data(
                spif_path,
                output_spif_path=None,
                parallel_method="serial",
                config_path=config_path,
            )

            with xr.open_dataset(
                spif_path,
                group="2DS/level-2",
                decode_times=False,
            ) as ds_level2:
                np.testing.assert_allclose(
                    ds_level2["active_sample_time"].values,
                    [0.0001, 0.9998, 1.0],
                    atol=1e-10,
                )
                np.testing.assert_array_equal(
                    ds_level2["overload_correction_status"].values,
                    [0, 0, 0],
                )

    def test_missing_config_behavior(self):
        """Test that missing configuration file raises FileNotFoundError by default, but allows fallback if allow_missing_config=True."""
        import tempfile
        import os
        import uuid
        from cops.analysis import process_spif_image_append_level1_data

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = os.path.join(tmpdir, "missing_config.nc")
            project_name = f"MISSINGPROJ_{uuid.uuid4().hex}"

            # Create synthetic spif with config file name NOT present in CWD
            create_synthetic_spif(tmp_path, project=project_name, probe="2DS")

            # Default allow_missing_config=False should raise FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                process_spif_image_append_level1_data(tmp_path, parallel_method="serial")

            # Explicit allow_missing_config=True should warn and succeed
            process_spif_image_append_level1_data(tmp_path, parallel_method="serial", allow_missing_config=True)

            # Verify Level-1 subgroup was added
            ds_l1 = xr.open_dataset(tmp_path, group="2DS/level-1", decode_times=False)
            self.assertEqual(ds_l1.sizes["particle"], 3)
            ds_l1.close()

    def test_serial_mode_warnings_absent(self):
        """Test that serial mode does not log a parallel fallback warning."""
        import tempfile
        import os
        import uuid
        from cops.analysis import process_spif_image_append_level1_data

        with tempfile.TemporaryDirectory() as tmpdir:
            project_name = f"SERIALPROJ_{uuid.uuid4().hex}"
            config_path = os.path.join(tmpdir, f"{project_name}.2DS.ini")
            with open(config_path, "w") as f:
                f.write(SYNTHETIC_CONFIG_CONTENT)

            tmp_path = os.path.join(tmpdir, "serial.nc")
            create_synthetic_spif(tmp_path, project=project_name, probe="2DS")

            with patch("cops.analysis.logger.warning") as warning:
                process_spif_image_append_level1_data(tmp_path, parallel_method="serial")

            warning_formats = [call.args[0] for call in warning.call_args_list]
            self.assertFalse(
                any(
                    message.startswith("Parallel method")
                    for message in warning_formats
                )
            )
