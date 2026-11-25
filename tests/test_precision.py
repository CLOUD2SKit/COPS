"""Level-1/Level-2 precision must not depend on NumPy's type-promotion rules."""

import netCDF4
import numpy as np
import pytest

from cops.analysis import (
    process_spif_image_append_level1_data as level1,
    process_spif_level1_append_level2_data as level2,
)
from cops.config import SizeDistributionConfig

from ml_test_support import create_spif, write_config


@pytest.fixture
def level1_path(tmp_path):
    cfg = write_config(tmp_path / "probe.ini", choice=6)
    src = create_spif(tmp_path / "in.nc", resolution=10.0)
    out = tmp_path / "l1.nc"
    level1(str(src), str(out), parallel_method="serial", config_path=str(cfg))
    return out, str(cfg)


def test_level1_diode_size_is_float64(level1_path):
    with netCDF4.Dataset(level1_path[0]) as root:
        assert root["2DS-V"]["level-1"].diode_size == 10.0 * 1e-3


def test_level2_diode_size_is_float64(level1_path, tmp_path, monkeypatch):
    seen = []
    original = SizeDistributionConfig.resolve_bin_edges

    def spy(self, diode_size):
        seen.append(diode_size)
        return original(self, diode_size)

    monkeypatch.setattr(SizeDistributionConfig, "resolve_bin_edges", spy)
    l1, cfg = level1_path
    level2(str(l1), str(tmp_path / "l2.nc"), parallel_method="serial", config_path=cfg)
    assert seen and all(value == 10.0 * 1e-3 for value in seen)


@pytest.mark.parametrize(
    "name", ["particle_mass", "particle_massbl", "particle_mass_liquid"]
)
def test_level1_stores_mass_as_float64(level1_path, name):
    with netCDF4.Dataset(level1_path[0]) as root:
        assert root["2DS-V"]["level-1"][name].dtype == np.float64
