"""
Comprehensive unit tests for cops.io module.

Tests cover:
- Configuration file copying and management
- SPIF file reading (headers, images, groups)
- Image extraction (single and multiple particles)
- NetCDF file operations
"""

import logging
import unittest
import pytest
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import xarray as xr
import numpy as np

from cops.io import (
    copy_instrument_configuration,
    read_spif_header,
    read_spif_images,
    read_spif_group,
    get_ith_particle_image,
    get_multi_particle_image,
)


class TestCopyInstrumentConfiguration(unittest.TestCase):
    """Tests for copy_instrument_configuration function."""

    def setUp(self):
        """Set up temporary directory for each test."""
        self.test_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        os.chdir(self.test_dir)

    def tearDown(self):
        """Clean up temporary directory and restore working directory."""
        os.chdir(self.original_cwd)
        import shutil

        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_copy_valid_instrument(self):
        """Test copying configuration for a valid instrument (2DS)."""
        copy_instrument_configuration("2DS")

        # Check that the config file was created
        self.assertTrue(os.path.exists("2DS.ini"))

    def test_copy_with_project_name(self):
        """Test copying configuration with a project name prefix."""
        copy_instrument_configuration("2DS", project_name="TestProject")

        # Check that the config file was created with project prefix
        self.assertTrue(os.path.exists("TestProject.2DS.ini"))

    def test_copy_with_aux_config(self):
        """Test copying both instrument and auxiliary configuration files."""
        copy_instrument_configuration(
            "2DS", project_name="TestProject", aux_config=True
        )

        # Check that both files were created
        self.assertTrue(os.path.exists("TestProject.2DS.ini"))
        self.assertTrue(os.path.exists("TestProject.aux_config.ini"))

    def test_copy_invalid_instrument(self):
        """Test that copying an invalid instrument name raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            copy_instrument_configuration("INVALID_PROBE")

    def test_copy_config_safeties(self):
        """Test FileExistsError when destination exists and overwrite=False."""
        # Create a file at target location
        with open("2DS.ini", "w") as f:
            f.write("existing")
        
        with self.assertRaises(FileExistsError):
            copy_instrument_configuration("2DS", overwrite=False)
            
        # Should succeed with overwrite=True
        copy_instrument_configuration("2DS", overwrite=True)

    def test_copy_with_custom_destination(self):
        """Test copying to a custom destination path."""
        custom_path = os.path.join(self.test_dir, "custom_config.ini")
        copy_instrument_configuration("CIP", dst_instrument_config=custom_path)

        # Check that the file was created at custom location
        self.assertTrue(os.path.exists(custom_path))

    def test_copy_multiple_instruments(self):
        """Test copying multiple instrument configurations."""
        instruments = ["2DS", "CIP", "HVPS"]
        for instrument in instruments:
            copy_instrument_configuration(instrument, project_name="MultiTest")

        # Check all config files were created
        for instrument in instruments:
            self.assertTrue(os.path.exists(f"MultiTest.{instrument}.ini"))


class TestSPIFReaders(unittest.TestCase):
    """Tests for SPIF file reading functions."""

    @pytest.fixture(autouse=True)
    def setup(self, sample_spif_file, sample_spif_with_group):
        """Use pytest fixtures in unittest class."""
        self.sample_spif_file = sample_spif_file
        self.sample_spif_with_group = sample_spif_with_group

    def test_read_spif_header(self):
        """Test reading SPIF header from root group."""
        header = read_spif_header(str(self.sample_spif_file))

        # Check that header is an xarray Dataset
        self.assertIsInstance(header, xr.Dataset)

        # Check expected variables exist
        self.assertIn("time", header.variables)
        self.assertIn("image_len", header.variables)
        self.assertIn("particle_count", header.variables)
        self.assertIn("pixels", header.variables)

        # Check dimensions
        self.assertEqual(header.sizes["particle"], 10)

    def test_read_spif_header_with_group(self):
        """Test reading SPIF header from a specific group."""
        header = read_spif_header(str(self.sample_spif_with_group), group="2DS")

        self.assertIsInstance(header, xr.Dataset)
        self.assertIn("time", header.variables)
        self.assertEqual(header.sizes["particle"], 5)

    def test_read_spif_images(self):
        """Test reading SPIF image data from 'core' group explicitly."""
        # read_spif_images with group=None correctly reads from 'core' subgroup as documented
        images = read_spif_images(str(self.sample_spif_file), group=None)

        self.assertIsInstance(images, xr.Dataset)
        self.assertIn("image", images.variables)

    def test_read_spif_images_none_group(self):
        """Test reading images with None group reads 'core' subgroup."""
        images = read_spif_images(str(self.sample_spif_file), group=None)

        self.assertIsInstance(images, xr.Dataset)
        self.assertIn("image", images.variables)

    def test_read_spif_group(self):
        """Test reading arbitrary group from SPIF file."""
        group_data = read_spif_group(str(self.sample_spif_with_group), group="2DS")

        self.assertIsInstance(group_data, xr.Dataset)
        self.assertIn("time", group_data.variables)

    def test_read_spif_group_root(self):
        """Test reading root group with read_spif_group."""
        root_data = read_spif_group(str(self.sample_spif_file), group=None)

        self.assertIsInstance(root_data, xr.Dataset)
        self.assertIn("time", root_data.variables)

    def test_read_nonexistent_file(self):
        """Test reading from a nonexistent file raises appropriate error."""
        with self.assertRaises(Exception):
            read_spif_header("/nonexistent/file.nc")


class TestImageExtraction(unittest.TestCase):
    """Tests for particle image extraction functions."""

    @pytest.fixture(autouse=True)
    def setup(self, sample_spif_file):
        """Use pytest fixtures in unittest class."""
        self.sample_spif_file = sample_spif_file
        # Load header
        self.ds_header = read_spif_header(str(sample_spif_file))
        # Read images directly from 'core' group
        self.ds_images = read_spif_group(str(sample_spif_file), group="core")
        # Add image_len from header since get_ith_particle_image expects it
        self.ds_images["image_len"] = self.ds_header["image_len"]

    def test_get_ith_particle_image_first(self):
        """Test extracting the first particle image (index 0)."""
        image = get_ith_particle_image(self.ds_header, self.ds_images, 0)

        # Check that result is a DataArray
        self.assertIsInstance(image, xr.DataArray)

        # Check dimensions
        self.assertIn("slice", image.dims)
        self.assertIn("diode", image.dims)

        # Check shape matches expected (image_len[0] x pixels)
        expected_slices = self.ds_images.image_len[0].values
        expected_diodes = self.ds_header.pixels.values
        self.assertEqual(image.shape, (expected_slices, expected_diodes))

    def test_get_ith_particle_image_middle(self):
        """Test extracting a middle particle image (index 4)."""
        image = get_ith_particle_image(self.ds_header, self.ds_images, 4)

        self.assertIsInstance(image, xr.DataArray)
        expected_slices = self.ds_images.image_len[4].values
        expected_diodes = self.ds_header.pixels.values
        self.assertEqual(image.shape, (expected_slices, expected_diodes))

    def test_get_ith_particle_image_last(self):
        """Test extracting the last particle image."""
        last_index = len(self.ds_images.image_len) - 1
        image = get_ith_particle_image(self.ds_header, self.ds_images, last_index)

        self.assertIsInstance(image, xr.DataArray)
        expected_slices = self.ds_images.image_len[last_index].values
        expected_diodes = self.ds_header.pixels.values
        self.assertEqual(image.shape, (expected_slices, expected_diodes))

    def test_get_ith_particle_has_attributes(self):
        """Test that extracted image has proper attributes."""
        image = get_ith_particle_image(self.ds_header, self.ds_images, 0)

        self.assertIn("long_name", image.attrs)
        self.assertIn("0-th particle", image.attrs["long_name"])

    def test_get_multi_particle_image(self):
        """Test extracting multiple consecutive particle images."""
        start = 0
        n_particles = 3

        multi_image = get_multi_particle_image(
            self.ds_header, self.ds_images, start, n_particles
        )

        # Check that result is a DataArray
        self.assertIsInstance(multi_image, xr.DataArray)

        # Check dimensions
        self.assertIn("slice", multi_image.dims)
        self.assertIn("diode", multi_image.dims)

        # Check total slices matches sum of image lengths
        expected_slices = int(
            self.ds_images.image_len[start : start + n_particles].sum().values
        )
        expected_diodes = self.ds_header.pixels.values
        self.assertEqual(multi_image.shape, (expected_slices, expected_diodes))

    def test_get_multi_particle_image_middle_range(self):
        """Test extracting particles from the middle of the dataset."""
        start = 3
        n_particles = 4

        multi_image = get_multi_particle_image(
            self.ds_header, self.ds_images, start, n_particles
        )

        expected_slices = int(
            self.ds_images.image_len[start : start + n_particles].sum().values
        )
        expected_diodes = self.ds_header.pixels.values
        self.assertEqual(multi_image.shape, (expected_slices, expected_diodes))

    def test_get_multi_particle_single(self):
        """Test extracting a single particle using multi_particle (n=1)."""
        multi_image = get_multi_particle_image(self.ds_header, self.ds_images, 5, 1)

        # Should match single particle extraction
        single_image = get_ith_particle_image(self.ds_header, self.ds_images, 5)

        np.testing.assert_array_equal(multi_image.values, single_image.values)

    def test_get_multi_particle_has_attributes(self):
        """Test that multi-particle image has proper attributes."""
        multi_image = get_multi_particle_image(self.ds_header, self.ds_images, 0, 3)

        self.assertIn("long_name", multi_image.attrs)
        self.assertIn("3 particles", multi_image.attrs["long_name"])
        self.assertIn("0-th particle", multi_image.attrs["long_name"])


class TestNetCDFOperations(unittest.TestCase):
    """Tests for NetCDF file manipulation functions."""

    def test_append_dataset_to_netcdf(self):
        """Test appending an xarray Dataset to an existing NetCDF file."""
        from cops.io import append_xarrayDataset_to_existing_NetCDF_file

        # Create a temporary NetCDF file
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Create an initial NetCDF file
            initial_ds = xr.Dataset(
                {"var1": (["x"], [1, 2, 3])}, attrs={"title": "Initial Dataset"}
            )
            initial_ds.to_netcdf(tmp_path, mode="w", format="NETCDF4")

            # Create a dataset to append
            append_ds = xr.Dataset(
                {"var2": (["y"], [4, 5, 6])}, attrs={"description": "Appended Dataset"}
            )

            # Append the dataset
            append_xarrayDataset_to_existing_NetCDF_file(
                tmp_path, append_ds, "new_group"
            )

            # Verify the appended group exists
            appended = xr.open_dataset(tmp_path, group="new_group")
            self.assertIn("var2", appended.variables)
            self.assertEqual(appended.attrs["description"], "Appended Dataset")

        finally:
            # Clean up
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_append_with_parent_group(self):
        """Test appending to a specific parent group."""
        from cops.io import append_xarrayDataset_to_existing_NetCDF_file

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Create file with parent group
            initial_ds = xr.Dataset({"var1": (["x"], [1, 2, 3])})
            initial_ds.to_netcdf(tmp_path, mode="w", format="NETCDF4")

            parent_ds = xr.Dataset({"var2": (["y"], [4, 5])})
            parent_ds.to_netcdf(
                tmp_path, mode="a", group="parent_group", format="NETCDF4"
            )

            # Append to parent group
            append_ds = xr.Dataset({"var3": (["z"], [7, 8, 9])})
            append_xarrayDataset_to_existing_NetCDF_file(
                tmp_path, append_ds, "child_group", parent_group="parent_group"
            )

            # Verify the nested structure
            child = xr.open_dataset(tmp_path, group="parent_group/child_group")
            self.assertIn("var3", child.variables)

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_failed_append_leaves_no_target_group_and_can_be_retried(self):
        """A serialization error must not leave a subgroup that blocks retries."""
        from cops.io import append_xarrayDataset_to_existing_NetCDF_file
        import netCDF4 as nc

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            xr.Dataset({"seed": (["x"], [0])}).to_netcdf(
                tmp_path, mode="w", format="NETCDF4"
            )
            append_ds = xr.Dataset(
                {"value": (["particle"], [1, 2])},
                attrs={"invalid": {"nested": "mapping"}},
            )

            with self.assertRaises(TypeError):
                append_xarrayDataset_to_existing_NetCDF_file(
                    tmp_path, append_ds, "level-1"
                )

            with nc.Dataset(tmp_path, "r") as root:
                self.assertEqual(list(root.groups), [])

            append_ds.attrs["invalid"] = "mapping"
            append_xarrayDataset_to_existing_NetCDF_file(
                tmp_path, append_ds, "level-1"
            )

            with xr.open_dataset(tmp_path, group="level-1") as appended:
                np.testing.assert_array_equal(appended["value"].values, [1, 2])

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_interrupted_append_resumes_existing_staging_group(self):
        """A retry should complete and promote an interrupted staging group."""
        from cops.io import append_xarrayDataset_to_existing_NetCDF_file
        import netCDF4 as nc

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            xr.Dataset({"seed": (["x"], [0])}).to_netcdf(
                tmp_path, mode="w", format="NETCDF4"
            )
            with nc.Dataset(tmp_path, "a") as root:
                staging = root.createGroup("__cops_staging_level-1")
                staging.createDimension("particle", 2)
                partial = staging.createVariable("value", "i8", ("particle",))
                partial[0] = 99

            append_ds = xr.Dataset(
                {
                    "value": (["particle"], np.array([1, 2], dtype=np.int64)),
                    "extra": (["particle"], np.array([3.0, 4.0])),
                }
            )
            append_xarrayDataset_to_existing_NetCDF_file(
                tmp_path, append_ds, "level-1"
            )

            with nc.Dataset(tmp_path, "r") as root:
                self.assertEqual(list(root.groups), ["level-1"])
                np.testing.assert_array_equal(
                    root.groups["level-1"].variables["value"][:], [1, 2]
                )
                np.testing.assert_array_equal(
                    root.groups["level-1"].variables["extra"][:], [3.0, 4.0]
                )

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_append_string_datetime_timedelta_dtypes(self):
        """Append must handle string, datetime64, and timedelta64 variables.

        Regression test: the datetime64/timedelta64 branches reference numpy,
        so a missing `import numpy as np` in io.py crashes the loop mid-write
        and leaves a half-populated subgroup.
        """
        from cops.io import append_xarrayDataset_to_existing_NetCDF_file

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            xr.Dataset({"seed": (["x"], [0])}).to_netcdf(
                tmp_path, mode="w", format="NETCDF4"
            )

            append_ds = xr.Dataset(
                {
                    "num": (["p"], np.array([1.0, 2.0, 3.0])),
                    "habit_U": (["p"], np.array(["s", "l", "o"])),  # fixed unicode
                    "habit_O": (["p"], np.array(["aa", "bb", "cc"], dtype=object)),
                    "t": (
                        ["p"],
                        np.array(
                            ["2024-01-01", "NaT", "2024-01-03"],  # middle is NaT
                            dtype="datetime64[ns]",
                        ),
                    ),
                    "dt": (["p"], np.array([5, 10, 15], dtype="timedelta64[s]")),
                }
            )

            append_xarrayDataset_to_existing_NetCDF_file(
                tmp_path, append_ds, "level-x"
            )

            sentinel = np.iinfo(np.int64).min

            # Read raw (no masking) to inspect stored int64 + _FillValue
            raw = xr.open_dataset(
                tmp_path, group="level-x", decode_times=False, mask_and_scale=False
            )
            # All variables present (loop did not crash mid-write)
            for v in ("num", "habit_U", "habit_O", "t", "dt"):
                self.assertIn(v, raw.variables)

            # String round-trip
            self.assertEqual(list(raw["habit_U"].values.astype(str)), ["s", "l", "o"])
            self.assertEqual(list(raw["habit_O"].values.astype(str)), ["aa", "bb", "cc"])

            # datetime64: NaT encoded as sentinel and declared via _FillValue
            self.assertEqual(raw["t"].attrs.get("_FillValue"), sentinel)
            self.assertEqual(raw["t"].values[1], sentinel)
            # Non-NaT entries reconstruct exactly
            self.assertEqual(
                raw["t"].values[0].astype("datetime64[ns]"),
                append_ds["t"].values[0],
            )
            self.assertIn("units", raw["t"].attrs)

            # timedelta64 stored as int64 nanoseconds (5 s -> 5e9 ns); no NaT -> no fill
            np.testing.assert_array_equal(
                raw["dt"].values, np.array([5, 10, 15]) * 1_000_000_000
            )
            self.assertNotIn("_FillValue", raw["dt"].attrs)

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_append_xarrayDataset_nested_groups(self):
        """Test append_xarrayDataset_to_existing_NetCDF_file with nested parent groups."""
        from cops.io import append_xarrayDataset_to_existing_NetCDF_file
        import netCDF4 as nc

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Create a simple NetCDF file with nested groups A/B/core
            with nc.Dataset(tmp_path, 'w', format="NETCDF4") as root:
                grp_a = root.createGroup("A")
                grp_b = grp_a.createGroup("B")
                grp_b.createGroup("core")

            append_ds = xr.Dataset({"val": (["x"], [42])})

            # Appending with parent_group="A/B" should succeed because parent path exists
            append_xarrayDataset_to_existing_NetCDF_file(
                tmp_path, append_ds, "level-1", parent_group="A/B"
            )

            # Re-read to confirm it was written inside A/B/level-1
            ds = xr.open_dataset(tmp_path, group="A/B/level-1")
            self.assertEqual(int(ds["val"].values[0]), 42)
            ds.close()

            # Appending to a non-existent parent path should raise KeyError
            with self.assertRaises(KeyError):
                append_xarrayDataset_to_existing_NetCDF_file(
                    tmp_path, append_ds, "level-1", parent_group="A/C"
                )

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class TestDecodeRawData(unittest.TestCase):
    """Tests for decode_OAP_raw_data function."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        os.chdir(self.test_dir)

    def tearDown(self):
        os.chdir(self.original_cwd)
        import shutil
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_decode_missing_config_raises(self):
        """Test decode_OAP_raw_data raises FileNotFoundError if config is missing."""
        from cops.io import decode_OAP_raw_data
        
        # Non-empty list so it passes early guard
        raw_files = [os.path.join(self.test_dir, "dummy_raw")]
        with self.assertRaises(FileNotFoundError):
            decode_OAP_raw_data(raw_files, "2DS", create_config_template=False)

    def test_decode_template_creation(self):
        """Test template creation behavior and overwrite options."""
        from cops.io import decode_OAP_raw_data
        
        raw_files = [os.path.join(self.test_dir, "dummy_raw")]
        
        # Test creating default template
        decode_OAP_raw_data(raw_files, "2DS", create_config_template=True)
        self.assertTrue(os.path.exists("2DS.ini"))
        
        # Write custom contents to check overwrite behavior
        with open("2DS.ini", "w") as f:
            f.write("custom_data")
            
        # By default (overwrite_config_template=False), it should raise FileExistsError
        with self.assertRaises(FileExistsError):
            decode_OAP_raw_data(raw_files, "2DS", create_config_template=True, overwrite_config_template=False)
            
        # With overwrite_config_template=True, it should overwrite
        decode_OAP_raw_data(raw_files, "2DS", create_config_template=True, overwrite_config_template=True)
        with open("2DS.ini", "r") as f:
            content = f.read()
        self.assertNotEqual(content, "custom_data")


def test_decode_warns_when_manual_ini_update_cannot_find_key(
    tmp_path, monkeypatch, cops_caplog
):
    from cops.io import decode_OAP_raw_data

    config_path = tmp_path / "probe.ini"
    config_path.write_text("[root]\n")
    raw_path = tmp_path / "sample.raw"
    monkeypatch.setattr(
        "cops.io.convert_instrument_raw_data_to_spif", lambda *args, **kwargs: None
    )
    cops_caplog.set_level(logging.WARNING, logger="cops.io")

    decode_OAP_raw_data(
        [str(raw_path)],
        "2DS",
        project_name="TEST",
        out_dir=str(tmp_path),
        config_path=str(config_path),
    )

    assert "configuration was not updated" in cops_caplog.text
    assert "project" not in config_path.read_text()


def test_decode_logs_configuration_keys_with_original_case(
    tmp_path, monkeypatch, cops_caplog
):
    from cops.io import decode_OAP_raw_data

    config_path = tmp_path / "probe.ini"
    config_path.write_text(
        "[root]\n"
        "Project = ORIGINAL\n"
        "[particle_image_processing]\n"
        "iRectEllipse = 1\n"
        "applyLevel1BulkAndQC = 0\n"
    )
    raw_path = tmp_path / "sample.raw"
    monkeypatch.setattr(
        "cops.io.convert_instrument_raw_data_to_spif", lambda *args, **kwargs: None
    )
    cops_caplog.set_level(logging.INFO, logger="cops.io")

    decode_OAP_raw_data(
        [str(raw_path)],
        "2DS",
        project_name="TEST",
        out_dir=str(tmp_path),
        config_path=str(config_path),
    )

    assert "Project = TEST" in cops_caplog.text
    assert "iRectEllipse = 1" in cops_caplog.text
    assert "applyLevel1BulkAndQC = 0" in cops_caplog.text
    assert "Project = TEST" in config_path.read_text()
    assert "project = TEST" not in config_path.read_text()
    assert "irectellipse = 1" not in cops_caplog.text


def test_decode_logs_configuration_and_skip_status_by_default(
    tmp_path, monkeypatch, cops_caplog
):
    from cops.io import decode_OAP_raw_data

    config_path = tmp_path / "ICCP2024.2DS.ini"
    config_path.write_text(
        "[root]\n"
        "project = ICCP2024\n"
        "[instrument]\n"
        "instrument_name = 2DS\n"
        "[particle_size_distribution]\n"
        "diameter_choice = 6\n"
    )
    raw_path = tmp_path / "sample.2DS"
    output_path = tmp_path / "sample.2DS.nc"
    output_path.touch()
    monkeypatch.setattr(
        "cops.io.convert_instrument_raw_data_to_spif", lambda *args, **kwargs: None
    )
    cops_caplog.set_level(logging.INFO, logger="cops.io")

    decode_OAP_raw_data(
        [str(raw_path)],
        "2DS",
        project_name="ICCP2024",
        out_dir=str(tmp_path),
        config_path=str(config_path),
    )

    output = cops_caplog.text
    assert f"Probe configuration file '{config_path}' exists!" in output
    assert "Here is the configuration." in output
    assert "Section: instrument" in output
    assert "  instrument_name = 2DS" in output
    assert "  diameter_choice = 6" in output
    assert f"Processing file: {raw_path}" in output
    assert f"File '{output_path}' already exists!" in output
    assert "All raw files have been processed. Done!" in output

    configuration_records = [
        record.getMessage()
        for record in cops_caplog.records
        if "Here is the configuration." in record.getMessage()
    ]
    assert len(configuration_records) == 1
    assert "Section: instrument" in configuration_records[0]
    assert "  diameter_choice = 6" in configuration_records[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
