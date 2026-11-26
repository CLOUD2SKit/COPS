"""Level-2 must not reuse Level-1 QC codes made with different QC settings.

Regression: Level-1 run with shattering QC disabled, Level-2 run with it enabled
(1 us threshold).  The third particle arrives 0.1 us after the second, so the
requested QC rejects it; reusing the cached Level-1 codes silently kept it while
the Level-2 metadata documented the requested settings.
"""

import re
from dataclasses import replace

import netCDF4
import numpy as np
import pytest
import xarray as xr

from cops.analysis import (QC_SETTINGS_ATTR, apply_level1_bulk_properties_and_qc,
                           check_level2_qc_settings, qc_settings_record,
                           size_distribution_segment)
from cops.analysis import process_spif_image_append_level1_data as level1
from cops.analysis import process_spif_level1_append_level2_data as level2
from cops.config import (ConfigProvenance, ImageProcessingConfig, MLSizingConfig,
                         ProbeProcessingConfig, SizeDistributionConfig)
from cops.ml.errors import StaleOutputError

from ml_test_support import create_spif, write_config


def _level1():
    return xr.Dataset({k: ("particle", v) for k, v in {
        "D_s": np.array([200, 400, 600], dtype=np.float32),
        "D_eq": np.array([195, 390, 570], dtype=np.float32),
        "ParticleArea": np.array([0.03, 0.12, 0.25]),
        "HolroydHabit": np.array(["s", "s", "s"]),
        "AreaRatioFilled": np.array([0.95, 0.95, 0.95]),
        "ParticleAutoReject": np.array(["0", "0", "0"]),
        "InterArrivalTime": np.array([0.1, 0.1, 1e-7]),     # third: 0.1 us after second
        "time_sec": np.array([1000, 1000, 1000], dtype=np.int32),
        "all_in": np.ones(3, dtype=np.int8), "center_in": np.ones(3, dtype=np.int8),
    }.items()}, attrs={"diode_size": 0.01})


CORE = xr.Dataset({"tas": ("Images", [100.0, 100.0, 100.0]),
                   "overload_flag": ("Images", np.zeros(3, dtype=np.uint8))})


def _cfg(apply_qc):
    return ProbeProcessingConfig(
        ImageProcessingConfig(),
        SizeDistributionConfig(probe_type=2, diameter_choice=6, applyIntArrThresh=apply_qc,
                               defaultIntArrThresh=1e-6, reaccptShatrs=0,
                               iCreateBad=0, iCreateAspectRatio=0),
        ConfigProvenance(None, "test"), MLSizingConfig())


def _segment(ds, cfg):
    ds = ds.copy(deep=True)
    ds["tas"] = ("particle", [100.0, 100.0, 100.0])
    for part in (cfg.size, cfg.image, cfg.ml):
        ds.attrs.update(part.attrs_for_dataset())
    edges = np.arange(0.005, 1.805, 0.01)
    ds.attrs.update({"bin_edges": edges, "bin_width": np.diff(edges), "diode_num": 128,
                     "diode_size": 0.01, "armdst": 70.0})
    return size_distribution_segment(ds)


def _accepted(ds_sd):
    return int(np.nansum(ds_sd["count"].values))


def test_segment_refuses_cached_qc_made_with_other_settings():
    no_qc = apply_level1_bulk_properties_and_qc(_level1(), CORE, _cfg(0))
    assert (no_qc["ParticleAutoReject"].values == "0").all()
    with pytest.raises(StaleOutputError, match="QC settings"):
        _segment(no_qc, _cfg(1))
    with_qc = apply_level1_bulk_properties_and_qc(_level1(), CORE, _cfg(1))
    with pytest.raises(StaleOutputError, match="QC settings"):
        _segment(with_qc, _cfg(0))


def test_matching_qc_reuse_equals_recomputation():
    with_qc = apply_level1_bulk_properties_and_qc(_level1(), CORE, _cfg(1))
    reused = _segment(with_qc, _cfg(1))
    recomputed = _segment(_level1(), _cfg(1))              # geometry-only input
    assert _accepted(recomputed) == 2
    assert _accepted(reused) == 2
    np.testing.assert_array_equal(reused["count"].values, recomputed["count"].values)


def test_check_reports_only_changed_settings():
    no_qc = apply_level1_bulk_properties_and_qc(_level1(), CORE, _cfg(0))
    requested = qc_settings_record(replace(_cfg(1).size, reaccptD=0.1))
    with pytest.raises(StaleOutputError) as err:
        check_level2_qc_settings(no_qc.attrs, True, requested, where="f.nc:g")
    lines = str(err.value).splitlines()
    assert "  applyIntArrThresh: Level-1=0, requested=1" in lines
    assert "  reaccptD: Level-1=0.05, requested=0.1" in lines
    assert len([ln for ln in lines if ln.startswith("  ")]) == 2    # unchanged settings omitted
    assert "Regenerate Level-1 before running Level-2" in lines[-1]
    check_level2_qc_settings(no_qc.attrs, True, qc_settings_record(_cfg(0).size), where="f.nc:g")
    check_level2_qc_settings(no_qc.attrs, False, requested, where="f.nc:g")  # geometry-only
    # Unrelated Level-2 settings do not count as a QC change.
    check_level2_qc_settings(no_qc.attrs, True,
                             qc_settings_record(replace(_cfg(0).size, SAmethod=1)), where="f.nc:g")


def test_legacy_level1_compares_stored_settings_and_treats_others_as_unknown():
    """Older Level-1 files store only ``iat_qc_source`` (the IAT threshold mode)."""
    no_qc = apply_level1_bulk_properties_and_qc(_level1(), CORE, _cfg(0))
    legacy = {k: v for k, v in no_qc.attrs.items() if k != QC_SETTINGS_ATTR}
    assert legacy["iat_qc_source"] == "fixed"
    adaptive = qc_settings_record(replace(_cfg(0).size, intArrThreshMode="adaptive"))
    with pytest.raises(StaleOutputError, match="intArrThreshMode: Level-1=fixed, requested=adaptive"):
        check_level2_qc_settings(legacy, True, adaptive, where="f.nc:g")
    # Not stored -> unknown: warn (never compare against defaults), keep reuse.
    with pytest.warns(UserWarning, match="applyIntArrThresh") as record:
        check_level2_qc_settings(legacy, True, qc_settings_record(_cfg(1).size), where="f.nc:g")
    assert "intArrThreshMode" not in str(record[0].message)            # stored and equal
    nothing_stored = {k: v for k, v in legacy.items() if k != "iat_qc_source"}
    with pytest.warns(UserWarning, match="intArrThreshMode"):
        check_level2_qc_settings(nothing_stored, True, adaptive, where="f.nc:g")


# --- NetCDF pipeline: Level-1 file -> Level-2 with changed QC settings ----------------
def _pipeline_config(path, **settings):
    text = open(write_config(path, choice=6)).read()
    for key, value in settings.items():
        line = f"{key} = {value}"
        text, n = re.subn(rf"^{key} = .*$", line, text, flags=re.M)
        if n == 0:
            text = text.replace("[particle_size_distribution]\n",
                                f"[particle_size_distribution]\n{line}\n")
    path.write_text(text)
    return str(path)


@pytest.fixture
def level1_file(tmp_path):
    """Level-1 written with shattering QC disabled (applyIntArrThresh = 0)."""
    cfg = _pipeline_config(tmp_path / "l1.ini")
    out = tmp_path / "l1.nc"
    level1(str(create_spif(tmp_path / "in.nc")), str(out), parallel_method="serial", config_path=cfg)
    with netCDF4.Dataset(out) as nc:
        assert "applyIntArrThresh" in nc["2DS-V"]["level-1"].getncattr(QC_SETTINGS_ATTR)
    return out, cfg


def test_pipeline_refuses_changed_qc_before_creating_output(level1_file, tmp_path):
    l1, cfg = level1_file
    l2 = tmp_path / "l2.nc"
    changed = _pipeline_config(tmp_path / "l2.ini", applyIntArrThresh=1)
    with pytest.raises(StaleOutputError, match="applyIntArrThresh: Level-1=0, requested=1") as err:
        level2(str(l1), str(l2), parallel_method="serial", config_path=changed)
    assert "reaccptShatrs" not in str(err.value)
    assert not l2.exists()
    level2(str(l1), str(l2), parallel_method="serial", config_path=cfg)   # same settings: runs
    assert l2.exists()


def test_pipeline_legacy_level1(level1_file, tmp_path):
    l1, _ = level1_file
    with netCDF4.Dataset(l1, "a") as nc:                 # as written before the record existed
        nc["2DS-V"]["level-1"].delncattr(QC_SETTINGS_ATTR)
    l2 = tmp_path / "l2.nc"
    adaptive = _pipeline_config(tmp_path / "adaptive.ini", intArrThreshMode="adaptive")
    with pytest.raises(StaleOutputError, match="intArrThreshMode: Level-1=fixed, requested=adaptive"):
        level2(str(l1), str(l2), parallel_method="serial", config_path=adaptive)
    assert not l2.exists()
    unverifiable = _pipeline_config(tmp_path / "qc.ini", applyIntArrThresh=1)
    with pytest.warns(UserWarning, match="applyIntArrThresh"):
        level2(str(l1), str(l2), parallel_method="serial", config_path=unverifiable)
    assert l2.exists()


def test_record_survives_netcdf_attribute_types():
    """Attributes read back from NetCDF are numpy scalars / arrays; records must still match."""
    cfg = _cfg(1).size
    attrs = {k: (np.asarray(v) if isinstance(v, list) else np.float64(v) if isinstance(v, float)
                 else np.int64(v) if isinstance(v, int) else v)
             for k, v in cfg.attrs_for_dataset().items()}
    attrs["accepted_codes"] = np.asarray(attrs["accepted_codes"])
    assert qc_settings_record(attrs) == qc_settings_record(cfg)
    single = dict(attrs, accepted_codes="0")                        # one-element list -> str
    assert qc_settings_record(single) == qc_settings_record(replace(cfg, accepted_codes=("0",)))
