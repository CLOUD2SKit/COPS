"""
Pytest configuration and shared fixtures for COPS tests.

This module provides common fixtures used across multiple test files.
"""

import logging
import pytest
import numpy as np
import xarray as xr
import tempfile
from pathlib import Path


@pytest.fixture
def cops_caplog(caplog):
    """Capture records handled by the non-propagating ``cops`` logger."""
    logger = logging.getLogger("cops")
    original_propagate = logger.propagate
    logger.addHandler(caplog.handler)
    logger.propagate = False
    try:
        yield caplog
    finally:
        logger.removeHandler(caplog.handler)
        logger.propagate = original_propagate


@pytest.fixture
def sample_spif_file(tmp_path):
    """
    Creates a minimal sample SPIF file for testing.

    Returns the path to a temporary SPIF NetCDF file with basic structure:
    - Root group with header data
    - core subgroup with image data
    """
    spif_path = tmp_path / "sample_spif.nc"

    # Create a minimal SPIF file structure
    # Root group - header information
    n_particles = 10
    header_ds = xr.Dataset(
        {
            "time": (["particle"], np.arange(n_particles, dtype=np.float64)),
            "image_len": (
                ["particle"],
                np.array([5, 7, 3, 8, 6, 4, 9, 5, 7, 6], dtype=np.int32),
            ),
            "particle_count": (
                ["particle"],
                np.arange(1, n_particles + 1, dtype=np.int32),
            ),
        },
        coords={
            "particle": np.arange(n_particles),
        },
        attrs={
            "title": "Test SPIF File",
            "institution": "Test Institution",
        },
    )

    # Add pixels as a variable (number of diodes)
    header_ds["pixels"] = xr.DataArray(128, attrs={"long_name": "Number of diodes"})

    # Save root group
    header_ds.to_netcdf(spif_path, mode="w", format="NETCDF4")

    # Add core subgroup with image data
    image_lens = header_ds["image_len"].values
    total_image_pixels = int(np.sum(image_lens) * 128)  # 128 diodes

    core_ds = xr.Dataset(
        {
            "image": (
                ["imagelen"],
                np.random.randint(0, 2, total_image_pixels, dtype=np.uint8),
            ),
        },
        coords={
            "imagelen": np.arange(total_image_pixels),
        },
    )

    core_ds.to_netcdf(spif_path, mode="a", group="core", format="NETCDF4")

    return spif_path


@pytest.fixture
def sample_spif_with_group(tmp_path):
    """
    Creates a SPIF file with a custom group structure for testing.

    Returns the path to a SPIF file with:
    - Root group
    - Instrument group (e.g., '2DS')
    - level-0 subgroup
    """
    spif_path = tmp_path / "sample_spif_grouped.nc"

    # Create root dataset
    root_ds = xr.Dataset(attrs={"title": "Test SPIF with Groups"})
    root_ds.to_netcdf(spif_path, mode="w", format="NETCDF4")

    # Create instrument group
    n_particles = 5
    instrument_ds = xr.Dataset(
        {
            "time": (["particle"], np.arange(n_particles, dtype=np.float64)),
            "image_len": (["particle"], np.array([5, 6, 4, 7, 5], dtype=np.int32)),
        },
        coords={
            "particle": np.arange(n_particles),
        },
        attrs={"instrument": "2DS"},
    )

    instrument_ds.to_netcdf(spif_path, mode="a", group="2DS", format="NETCDF4")

    return spif_path


@pytest.fixture
def temp_config_dir(tmp_path):
    """
    Creates a temporary directory for config file testing.
    """
    config_dir = tmp_path / "config_test"
    config_dir.mkdir()
    return config_dir
