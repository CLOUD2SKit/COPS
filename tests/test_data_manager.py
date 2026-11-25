"""
Tests for the GUI DataManager unit-conversion layer.

DataManager.get_variable() returns canonical display units:
Nt in #/L, WC/IWC/LWC in g/m^3, PSDs in #/m^3/um, diameters in um.
Source variables follow COPS Level-2 conventions (conc: cm-3, n_D: cm-4,
mass: g/cm4, bin geometry in mm).
"""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("PyQt6")

from cops.gui.data_manager import DataManager


BIN_EDGES_MM = np.array([0.1, 0.2, 0.4, 0.8, 1.6])  # non-uniform on purpose
BIN_CENTER_MM = 0.5 * (BIN_EDGES_MM[:-1] + BIN_EDGES_MM[1:])
BIN_DD_MM = np.diff(BIN_EDGES_MM)
N_TIME = 3


def make_level2(with_conc=True, with_mass=True):
    """Synthetic COPS Level-2 dataset with known, analytic content."""
    n_D = np.ones((N_TIME, len(BIN_CENTER_MM)))  # [cm-4]
    data_vars = {
        "bin_center": ("bins", BIN_CENTER_MM, {"units": "millimeter"}),
        "bin_edges": ("bin_edges", BIN_EDGES_MM, {"units": "millimeter"}),
        "n_D": (("time", "bins"), n_D, {"units": "cm-4"}),
    }
    if with_conc:
        data_vars["conc"] = ("time", np.full(N_TIME, 2.0), {"units": "cm-3"})
    if with_mass:
        mass = np.full((N_TIME, len(BIN_CENTER_MM)), 3.0)  # [g/cm4]
        data_vars["mass"] = (("time", "bins"), mass, {"units": "g/cm4"})

    ds = xr.Dataset(
        {name: xr.DataArray(data, dims=dims, attrs=attrs)
         for name, (dims, data, attrs) in data_vars.items()},
        coords={"time": np.arange(N_TIME, dtype=float)},
    )
    return ds


def make_manager(**kwargs):
    dm = DataManager()
    dm._ds_level2 = make_level2(**kwargs)
    return dm


def test_nt_from_conc_is_per_liter():
    dm = make_manager()
    nt = dm.get_variable("Nt")
    # conc = 2 cm^-3 = 2000 L^-1
    np.testing.assert_allclose(nt, np.full(N_TIME, 2000.0))


def test_psd_converted_to_per_m3_per_um():
    dm = make_manager()
    psd = dm.get_variable("conc1d", time_idx=0)
    # 1 cm^-4 = 1 #/cm^3/cm = 100 #/m^3/um
    np.testing.assert_allclose(psd, np.full(len(BIN_CENTER_MM), 100.0))


def test_nt_derived_from_psd_matches_integration():
    dm = make_manager(with_conc=False)
    nt = dm.get_variable("Nt")
    assert nt is not None, "derived quantities must not be discarded"
    # Nt = sum(n_D * dD_cm) * 1e3, with n_D = 1 cm-4 and dD in cm
    expected = np.sum(BIN_DD_MM * 0.1) * 1e3  # [#/L]
    np.testing.assert_allclose(nt, np.full(N_TIME, expected))


def test_wc_from_mass_integrates_bin_width():
    dm = make_manager()
    wc = dm.get_variable("WC")
    # WC = sum(mass * dD_cm) * 1e6 with mass = 3 g/cm4
    expected = 3.0 * np.sum(BIN_DD_MM * 0.1) * 1e6  # [g/m^3]
    np.testing.assert_allclose(wc, np.full(N_TIME, expected))


def test_wc_derived_from_psd_scale():
    dm = make_manager(with_conc=False, with_mass=False)
    wc = dm.get_variable("WC", time_idx=0)
    assert wc is not None
    # counts per bin [#/cm^3] with Brown & Francis mass (all bins > 100 um here)
    counts = 1.0 * BIN_DD_MM * 0.1
    d_cm = BIN_CENTER_MM * 0.1
    mass_g = 0.00294 * d_cm ** 1.9
    expected = np.sum(counts * mass_g) * 1e6  # [g/m^3]
    np.testing.assert_allclose(wc, expected)


def test_phase_water_content_is_not_inferred_from_generic_mass():
    dm = make_manager()

    assert dm.get_variable("IWC") is None
    assert dm.get_variable("LWC") is None


def test_wc_uses_explicit_twc_when_phase_water_contents_exist():
    dm = make_manager()
    dm._ds_level2["IWC"] = xr.DataArray(
        np.full(N_TIME, 1.0), dims="time", attrs={"units": "g/m3"}
    )
    dm._ds_level2["LWC"] = xr.DataArray(
        np.full(N_TIME, 2.0), dims="time", attrs={"units": "g/m3"}
    )
    dm._ds_level2["TWC"] = xr.DataArray(
        np.full(N_TIME, 4.0), dims="time", attrs={"units": "g/m3"}
    )

    np.testing.assert_allclose(dm.get_variable("IWC"), np.full(N_TIME, 1.0))
    np.testing.assert_allclose(dm.get_variable("LWC"), np.full(N_TIME, 2.0))
    np.testing.assert_allclose(dm.get_variable("WC"), np.full(N_TIME, 4.0))


def test_diameters_derived_in_microns():
    dm = make_manager(with_conc=False)
    meand = dm.get_variable("MeanD", time_idx=0)
    mvd = dm.get_variable("MVD", time_idx=0)
    counts = BIN_DD_MM * 0.1
    d_um = BIN_CENTER_MM * 1000.0
    np.testing.assert_allclose(meand, np.sum(counts * d_um) / np.sum(counts))
    np.testing.assert_allclose(
        mvd, np.sum(counts * d_um**4) / np.sum(counts * d_um**3)
    )


def test_mmd_derived_from_psd_is_cumulative_mass_median():
    dm = make_manager(with_conc=False)

    # The D^3-weighted cumulative mass first reaches 50% in the 1200-um bin.
    np.testing.assert_allclose(dm.get_variable("MMD"), np.full(N_TIME, 1200.0))
    np.testing.assert_allclose(dm.get_variable("MMD", time_idx=0), 1200.0)


def test_mmd_derived_from_empty_psd_is_nan():
    dm = make_manager(with_conc=False)
    dm._ds_level2["n_D"][:] = 0.0

    assert np.isnan(dm.get_variable("MMD")).all()


def test_bin_centers_in_microns():
    dm = make_manager()
    np.testing.assert_allclose(dm.get_bin_centers(), BIN_CENTER_MM * 1000.0)
    np.testing.assert_allclose(dm.get_bin_edges(), BIN_EDGES_MM * 1000.0)
    np.testing.assert_allclose(dm._get_bin_widths_cm(), BIN_DD_MM * 0.1)


def test_time_uses_dimension_size_when_coordinate_is_absent():
    dm = DataManager()
    dm._ds_level2 = xr.Dataset({"value": ("segment", [1.0, 2.0, 3.0])})

    np.testing.assert_array_equal(dm.time, np.arange(3))


def test_active_sample_time_alias_prefers_new_name_and_reads_legacy_name():
    dm = make_manager()
    dm._ds_level2['active_sample_time'] = xr.DataArray(
        [0.8, 0.9, 1.0], dims='time', attrs={'units': 's'}
    )
    dm._ds_level2['sum_IntArr'] = xr.DataArray(
        [0.5, 0.5, 0.5], dims='time', attrs={'units': 's'}
    )

    np.testing.assert_allclose(dm.get_variable('activetime'), [0.8, 0.9, 1.0])

    del dm._ds_level2['active_sample_time']
    np.testing.assert_allclose(dm.get_variable('activetime'), [0.5, 0.5, 0.5])


def test_particle_binning_handles_nonmonotonic_level1_times():
    dm = DataManager()
    dm._ds_level2 = xr.Dataset(coords={"time": [0.0, 1.0]})
    dm._ds_level1 = xr.Dataset(
        {
            "time_sec": ("particle", [0.1, 1.1, 0.2, 1.2]),
            "HolroydHabit": ("particle", np.array(["s", "l", "i", "g"])),
            "ParticleAutoReject": (
                "particle",
                np.array(["0", "S", "H", "R"]),
            ),
            "ParticleDiodeStats": (
                ("particle", "diode"),
                [[1, 0], [0, 2], [3, 1], [4, 0]],
            ),
        }
    )

    np.testing.assert_allclose(dm.get_particle_times(0), [0.1, 0.2])
    np.testing.assert_allclose(dm.get_particle_times(1), [1.1, 1.2])
    np.testing.assert_array_equal(dm.get_variable("dhist", time_idx=0), [4, 1])
    assert dm.get_particle_indices_for_time(0) == (0, 2)
    np.testing.assert_array_equal(dm.get_particle_row_indices(0), [0, 2])
    np.testing.assert_array_equal(dm.get_particle_row_indices(1, page=1, page_size=1), [3])
    assert dm.get_particle_row_indices(0, page=2, page_size=1).size == 0
    assert dm.get_particle_row_indices(0, page=-1, page_size=1).size == 0
    assert dm.get_particle_row_indices(0, page_size=0).size == 0
    assert "HolroydHabit" in dm.particle_variable_names
    np.testing.assert_array_equal(
        dm.get_particle_variable("HolroydHabit", 0),
        ["s", "i"],
    )
    np.testing.assert_array_equal(
        dm.get_particle_variable("ParticleAutoReject", 1, page=1, page_size=1),
        ["R"],
    )
    assert dm.get_particle_variable("missing", 0) is None
    assert dm.get_particle_variable(
        "HolroydHabit", 0, page=-1, page_size=1
    ).size == 0

    dm._ds_header = xr.Dataset({"pixels": xr.DataArray(2)})
    dm._ds_core = xr.Dataset(
        {
            "image_len": ("Images", [1, 1, 1, 1]),
            "image": ("Pixels", [10, 11, 20, 21, 30, 31, 40, 41]),
        }
    )
    image, lengths = dm.get_stitched_particle_image(0)
    np.testing.assert_array_equal(image, [[10, 11], [30, 31]])
    np.testing.assert_array_equal(lengths, [1, 1])
