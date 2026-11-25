"""
Unit tests for COPS configuration management models and loaders.
"""

import os
from configparser import ConfigParser
from dataclasses import fields
from importlib import resources
import pytest
import numpy as np

from cops.config import (
    ConfigProvenance,
    ImageProcessingConfig,
    MLClassificationConfig,
    MLSizingConfig,
    SizeDistributionConfig,
    ProbeProcessingConfig,
    ensure_probe_config,
    load_probe_config,
    resolve_dof_constant,
    resolve_probe_config_name,
    _safe_parse_bin_edges,
)
from cops.constants import ACCEPTED_CODES, DIAMETER_CATEGORIES, PROBE_CATEGORIES


def test_config_provenance_attrs():
    prov_missing = ConfigProvenance(path=None, status="DEGRADED: Fallback")
    assert prov_missing.attrs == {
        "processing_config_source": "missing",
        "processing_provenance_status": "DEGRADED: Fallback",
    }

    prov_nominal = ConfigProvenance(path="/path/to/config.ini", status="NOMINAL: Configured")
    assert prov_nominal.attrs == {
        "processing_config_source": "/path/to/config.ini",
        "processing_provenance_status": "NOMINAL: Configured",
    }


def test_image_processing_config_defaults():
    cfg = ImageProcessingConfig()
    assert cfg.particle_mask == 0
    assert cfg.iRectEllipse == 0
    assert cfg.iCalcAllDiodeStats == 0
    assert cfg.applyLevel1BulkAndQC == 1
    assert cfg.attrs_for_dataset() == {
        'applyLevel1BulkAndQC': 1,
        'tasMax': 170.0,
        'phase_method': 'soda2_roundness',
        'phase_roundness_mode': 'standard',
        'phase_area_ratio_floor': 0.40,
        'phase_max_liquid_diameter_mm': 6.0,
        'phase_size_rule_diodes': 10,
    }

    cfg_custom = ImageProcessingConfig(particle_mask=255)
    assert cfg_custom.particle_mask == 255


def test_image_processing_config_validation():
    with pytest.raises(ValueError, match="tasMax must be a positive number"):
        ImageProcessingConfig(tasMax=-1.0)
    with pytest.raises(ValueError, match="particle_mask must be a non-negative integer"):
        ImageProcessingConfig(particle_mask=-1)
    with pytest.raises(ValueError, match="particle_mask must be a non-negative integer"):
        ImageProcessingConfig(particle_mask=1.5)
    with pytest.raises(ValueError, match="particle_mask must be a non-negative integer"):
        ImageProcessingConfig(particle_mask=True)
    with pytest.raises(ValueError, match="iRectEllipse must be 0 or 1"):
        ImageProcessingConfig(iRectEllipse=99)
    with pytest.raises(ValueError, match="applyLevel1BulkAndQC must be 0 or 1"):
        ImageProcessingConfig(applyLevel1BulkAndQC=99)
    with pytest.raises(ValueError, match="applyLevel1BulkAndQC must be 0 or 1"):
        ImageProcessingConfig(applyLevel1BulkAndQC=True)


def test_image_processing_config_from_parser():
    parser = ConfigParser()
    parser.add_section('particle_image_processing')
    parser.set('particle_image_processing', 'particle_mask', '1')
    parser.set('particle_image_processing', 'applyLevel1BulkAndQC', '0')
    parser.set('particle_image_processing', 'tasMax', '150.5')

    cfg = ImageProcessingConfig.from_parser(parser)
    assert cfg.particle_mask == 1
    assert cfg.applyLevel1BulkAndQC == 0
    assert cfg.tasMax == 150.5


def test_size_distribution_config_defaults():
    cfg = SizeDistributionConfig()
    assert cfg.probe_type == 0
    assert cfg.diameter_choice == 6
    assert cfg.time_interval_sec == 1
    assert cfg.missing_overload_policy == "warn_nominal"
    assert cfg.accepted_codes == tuple(ACCEPTED_CODES)

    cfg_list = SizeDistributionConfig(accepted_codes=['0', 'H'])
    assert cfg_list.accepted_codes == ('0', 'H')
    assert isinstance(cfg_list.accepted_codes, tuple)

    cfg_str = SizeDistributionConfig(accepted_codes='all')
    assert cfg_str.accepted_codes == ('all',)
    assert isinstance(cfg_str.accepted_codes, tuple)


def test_size_distribution_config_accepts_korolev_diameter():
    cfg = SizeDistributionConfig(diameter_choice=7)

    assert cfg.diameter_choice == 7
    assert DIAMETER_CATEGORIES[cfg.diameter_choice] == (
        'D_korolev',
        'Korolev-out-of-focus-corrected diameter',
    )


def test_size_distribution_config_validation():
    with pytest.raises(ValueError, match="probe_type must be a non-negative integer"):
        SizeDistributionConfig(probe_type='2')
    with pytest.raises(ValueError, match="probe_type must be a non-negative integer"):
        SizeDistributionConfig(probe_type=True)
    with pytest.raises(ValueError, match="time_interval_sec must be a positive integer"):
        SizeDistributionConfig(time_interval_sec=0)
    with pytest.raises(ValueError, match="time_interval_sec must be a positive integer"):
        SizeDistributionConfig(time_interval_sec=-5)
    with pytest.raises(ValueError, match="time_interval_sec must be a positive integer"):
        SizeDistributionConfig(time_interval_sec=1.5)
    with pytest.raises(ValueError, match="time_interval_sec must be a positive integer"):
        SizeDistributionConfig(time_interval_sec=True)
    with pytest.raises(ValueError, match="missing_overload_policy must be"):
        SizeDistributionConfig(missing_overload_policy="unknown")
    with pytest.raises(ValueError, match="Invalid diameter_choice"):
        SizeDistributionConfig(diameter_choice=99)

    with pytest.raises(ValueError, match="Invalid SAmethod"):
        SizeDistributionConfig(SAmethod=99)

    with pytest.raises(ValueError, match="applyIntArrThresh must be 0 or 1"):
        SizeDistributionConfig(applyIntArrThresh=99)

    with pytest.raises(ValueError, match="defaultIntArrThresh must be positive"):
        SizeDistributionConfig(defaultIntArrThresh=-1.0)

    with pytest.raises(ValueError, match="reaccptD must be positive"):
        SizeDistributionConfig(reaccptD=-0.05)

    with pytest.raises(ValueError, match="reaccptMaxIAT must be positive"):
        SizeDistributionConfig(reaccptMaxIAT=0.0)

    with pytest.raises(ValueError, match="accepted_codes must be a non-empty tuple"):
        SizeDistributionConfig(accepted_codes=())

    with pytest.raises(ValueError, match="accepted_codes must be a non-empty tuple of nonblank strings"):
        SizeDistributionConfig(accepted_codes=[''])

    with pytest.raises(ValueError, match="accepted_codes contains invalid codes"):
        SizeDistributionConfig(accepted_codes=['invalid_code'])


def test_size_distribution_config_from_parser():
    parser = ConfigParser()
    parser.add_section('particle_size_distribution')
    parser.set('particle_size_distribution', 'diameter_choice', '3')
    parser.set('particle_size_distribution', 'time_interval_sec', '5')
    parser.set('particle_size_distribution', 'missing_overload_policy', 'invalidate')
    parser.set('particle_size_distribution', 'accepted_codes', "['0', 'H']")

    cfg = SizeDistributionConfig.from_parser(parser)
    assert cfg.diameter_choice == 3
    assert cfg.time_interval_sec == 5
    assert cfg.missing_overload_policy == 'invalidate'
    assert cfg.accepted_codes == ('0', 'H')

    parser_blank = ConfigParser()
    parser_blank.add_section('particle_size_distribution')
    parser_blank.set('particle_size_distribution', 'accepted_codes', '')
    cfg_blank = SizeDistributionConfig.from_parser(parser_blank)
    assert cfg_blank.accepted_codes == tuple(ACCEPTED_CODES)


def test_size_distribution_config_wavelength():
    cfg = SizeDistributionConfig()
    assert cfg.laser_wavelength == 680.0

    with pytest.raises(ValueError, match="laser_wavelength must be a positive number"):
        SizeDistributionConfig(laser_wavelength=0.0)

    # Values outside 100-2000 nm are rejected (likely um/mm mix-up)
    with pytest.raises(ValueError, match="laser_wavelength must be in nanometers"):
        SizeDistributionConfig(laser_wavelength=0.68)
    with pytest.raises(ValueError, match="laser_wavelength must be in nanometers"):
        SizeDistributionConfig(laser_wavelength=680e3)

    parser = ConfigParser()
    parser.add_section('wavelength')
    parser.set('wavelength', 'value', '783.5')

    cfg_parsed = SizeDistributionConfig.from_parser(parser)
    assert cfg_parsed.laser_wavelength == 783.5

    attrs = cfg_parsed.attrs_for_dataset()
    assert attrs['laser_wavelength'] == 783.5
    assert 'bin_edges' not in attrs
    assert 'bin_width' not in attrs


def test_size_distribution_config_dof_constant():
    assert resolve_dof_constant(0) == 3.0
    assert resolve_dof_constant(2) == 8.12
    assert resolve_dof_constant(2, 5.5) == 5.5

    cfg = SizeDistributionConfig()
    assert cfg.DoFConstant is None
    assert cfg.resolved_dof_constant == 3.0
    assert cfg.attrs_for_dataset()['DoFConstant'] == 3.0

    cfg_spec = SizeDistributionConfig(probe_type=2)
    assert cfg_spec.resolved_dof_constant == 8.12
    assert cfg_spec.attrs_for_dataset()['DoFConstant'] == 8.12

    invalid_values = (0.0, -1.0, True, np.nan, np.inf, -np.inf, "5.5")
    for invalid_value in invalid_values:
        with pytest.raises(ValueError, match="DoFConstant must be a finite positive number or omitted"):
            resolve_dof_constant(2, invalid_value)
        with pytest.raises(ValueError, match="DoFConstant must be a finite positive number or omitted"):
            SizeDistributionConfig(DoFConstant=invalid_value)

    parser = ConfigParser()
    parser.add_section('particle_size_distribution')
    parser.set('particle_size_distribution', 'DoFConstant', '5.5')

    cfg_parsed = SizeDistributionConfig.from_parser(parser)
    assert cfg_parsed.DoFConstant == 5.5
    assert cfg_parsed.resolved_dof_constant == 5.5
    assert cfg_parsed.attrs_for_dataset()['DoFConstant'] == 5.5


def test_safe_parse_bin_edges():
    diode_size = 0.025
    arr = _safe_parse_bin_edges(f"np.arange({diode_size}/2, 1.0, {diode_size})", diode_size)
    assert isinstance(arr, np.ndarray)
    assert len(arr) > 2
    assert arr[0] == diode_size / 2


def test_probe_processing_config_and_ensure():
    parser = ConfigParser()
    parser.add_section('particle_image_processing')
    parser.set('particle_image_processing', 'tasMax', '180.0')

    cfg = ensure_probe_config(parser)
    assert isinstance(cfg, ProbeProcessingConfig)
    assert cfg.image.tasMax == 180.0
    assert cfg.provenance.status == "NOMINAL: Loaded from raw ConfigParser instance"

    # Ensuring an already ensured config returns itself
    assert ensure_probe_config(cfg) is cfg

    with pytest.raises(TypeError, match="Expected ProbeProcessingConfig or ConfigParser"):
        ensure_probe_config("invalid_config")


def test_load_probe_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Test missing config fallback
    cfg_missing = load_probe_config(os.path.join(tmp_path, "dummy.nc"), "PROJ", "PROBE", allow_missing=True)
    assert cfg_missing.provenance.path is None
    assert "DEGRADED" in cfg_missing.provenance.status

    # Test nominal config loading
    config_file = tmp_path / "PROJ.PROBE.ini"
    config_file.write_text("[particle_image_processing]\ntasMax = 195.0\n")

    cfg_nominal = load_probe_config(os.path.join(tmp_path, "dummy.nc"), "PROJ", "PROBE")
    assert cfg_nominal.provenance.path == str(config_file)
    assert "NOMINAL" in cfg_nominal.provenance.status
    assert cfg_nominal.image.tasMax == 195.0


@pytest.mark.parametrize(
    ("instrument_name", "resolution", "expected"),
    [
        ("CIP", 15, "CIP"),
        ("CIP", 25, "CIP25"),
        ("CIPGS", 15, "CIP_grey"),
        (" cip ", np.float32(25), "CIP25"),
        ("2DS", 10, "2DS"),
    ],
)
def test_resolve_probe_config_name(instrument_name, resolution, expected):
    assert resolve_probe_config_name(instrument_name, resolution) == expected


@pytest.mark.parametrize(
    ("instrument_name", "resolution", "expected_name", "probe_type"),
    [
        ("CIP", 25, "CIP25", 7),
        ("CIPGS", 15, "CIP_grey", 8),
    ],
)
def test_cip_variant_header_loads_expected_config(
    tmp_path, instrument_name, resolution, expected_name, probe_type
):
    config_file = tmp_path / f"TEST.{expected_name}.ini"
    config_file.write_text(
        f"[particle_size_distribution]\nprobe_type = {probe_type}\n"
    )

    resolved_name = resolve_probe_config_name(instrument_name, resolution)
    config = load_probe_config(tmp_path / "sample.nc", "TEST", resolved_name)

    assert config.provenance.path == str(config_file)
    assert config.size.probe_type == probe_type


def test_packaged_templates_put_tasmax_where_it_is_read():
    templates = [p for p in (resources.files("cops") / "probe_config").iterdir()
                 if p.name.endswith(".ini") and p.name != "aux_config.ini"]
    assert templates
    for template in templates:
        parser = ConfigParser()
        parser.read_string(template.read_text())
        assert parser.has_option("particle_image_processing", "tasMax"), template.name
        assert not parser.has_option("particle_size_distribution", "tasMax"), template.name


# Independent of the templates: probe name -> (pixel resolution [um], laser wavelength [nm]).
TEMPLATE_OPTICS = {
    "HVPS": (150, 783),
    "2DS": (10, 783),
    "HVPS4": (150, 783),
    "Fast2DS": (10, 783),
    "CIP": (15, 658),
    "PIP": (100, 658),
    "CIP25": (25, 658),
    "CIP_grey": (15, 658),
    "2DC": (50, 658),
}


@pytest.mark.parametrize("probe_type, probe_name", [(key, name) for key, (name, _) in PROBE_CATEGORIES.items()])
def test_packaged_template_states_every_key_and_matches_defaults(probe_type, probe_name):
    """Templates name every processing key; only the documented values differ from the loader."""
    resolution_um, wavelength_nm = TEMPLATE_OPTICS[probe_name]
    parser = ConfigParser()
    template = resources.files("cops") / "probe_config" / f"{probe_name}.ini"
    parser.read_string(template.read_text())

    def keys(config_class, prefix=""):
        return {f"{prefix}{field.name}".lower() for field in fields(config_class)}

    size_keys = keys(SizeDistributionConfig) - {"laser_wavelength", "dofconstant", "bin_edges_str"} | {"bin_edges"}
    for section, expected in (
        ("particle_image_processing", keys(ImageProcessingConfig)),
        ("particle_size_distribution", size_keys),
        ("ml_sizing", keys(MLSizingConfig, "ml_")),
        ("ml_classification", keys(MLClassificationConfig, "ml_")),
    ):
        assert set(parser.options(section)) == expected, section

    cfg = ProbeProcessingConfig.from_parser(parser)
    assert cfg.image == ImageProcessingConfig(iCalcAllDiodeStats=1)
    assert cfg.size == SizeDistributionConfig(
        probe_type=probe_type,
        laser_wavelength=wavelength_nm,
        bin_edges_str=cfg.size.bin_edges_str,  # resolved and checked below
        applyIntArrThresh=0,
        intArrThreshMode="probabilistic",
        iCreateBad=1,
    )
    # 300 bins of one pixel width, centred on whole multiples of the resolution; edges in mm.
    assert parser.getfloat("resolution", "value") == resolution_um
    np.testing.assert_allclose(
        cfg.size.resolve_bin_edges(resolution_um * 1e-3),
        (np.arange(301) + 0.5) * resolution_um * 1e-3,
        rtol=1e-12,
    )
    assert cfg.ml == MLSizingConfig()
    assert cfg.classification == MLClassificationConfig()


def test_load_probe_config_resolves_probe_type(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # probe_name resolution when probe_type is unconfigured (0):
    # exact case-insensitive matching
    expected = {
        "2DS": 2,        # exact code
        "HVPS": 1,       # exact case-insensitive code
        "Fast2DS": 4,    # exact code
        "hvps4": 3,      # case-insensitive exact code
        "HVPS3": 0,      # no exact match
        "UNKNOWN": 0,    # no match: stays unconfigured
    }
    for probe_name, probe_type in expected.items():
        cfg = load_probe_config(os.path.join(tmp_path, "dummy.nc"), "PROJ", probe_name, allow_missing=True)
        assert cfg.size.probe_type == probe_type, probe_name

    # An explicitly configured probe_type is never overridden
    config_file = tmp_path / "PROJ.2DS.ini"
    config_file.write_text("[particle_size_distribution]\nprobe_type = 5\n")
    cfg = load_probe_config(os.path.join(tmp_path, "dummy.nc"), "PROJ", "2DS")
    assert cfg.size.probe_type == 5


def test_size_distribution_config_adaptive_fields():
    cfg = SizeDistributionConfig()
    assert cfg.intArrThreshMode == "fixed"
    assert cfg.intArrAdaptiveWindowSec == 1
    assert cfg.intArrBins == 35
    assert cfg.intArrMinCount == 200
    assert cfg.intArrMaxSeconds == 1.0
    assert cfg.intArrFallback == "fixed"

    with pytest.raises(ValueError, match="intArrThreshMode must be 'fixed', 'adaptive', 'probabilistic', or 'probabilistic_multifeature'"):
        SizeDistributionConfig(intArrThreshMode="unknown")
    with pytest.raises(ValueError, match="intArrAdaptiveWindowSec must be a positive integer"):
        SizeDistributionConfig(intArrAdaptiveWindowSec=0)
    with pytest.raises(ValueError, match="intArrBins must be a positive integer"):
        SizeDistributionConfig(intArrBins=-5)
    with pytest.raises(ValueError, match="intArrMinCount must be a positive integer"):
        SizeDistributionConfig(intArrMinCount=0)
    with pytest.raises(ValueError, match="intArrMaxSeconds must be positive"):
        SizeDistributionConfig(intArrMaxSeconds=0.0)
    with pytest.raises(ValueError, match="intArrFallback must be 'fixed'"):
        SizeDistributionConfig(intArrFallback="adaptive")

    parser = ConfigParser()
    parser.add_section('particle_size_distribution')
    parser.set('particle_size_distribution', 'intArrThreshMode', 'adaptive')
    parser.set('particle_size_distribution', 'intArrAdaptiveWindowSec', '5')
    parser.set('particle_size_distribution', 'intArrBins', '40')
    parser.set('particle_size_distribution', 'intArrMinCount', '150')
    parser.set('particle_size_distribution', 'intArrMaxSeconds', '0.5')
    parser.set('particle_size_distribution', 'intArrFallback', 'fixed')

    cfg_parsed = SizeDistributionConfig.from_parser(parser)
    assert cfg_parsed.intArrThreshMode == "adaptive"
    assert cfg_parsed.intArrAdaptiveWindowSec == 5
    assert cfg_parsed.intArrBins == 40
    assert cfg_parsed.intArrMinCount == 150
    assert cfg_parsed.intArrMaxSeconds == 0.5
    assert cfg_parsed.intArrFallback == "fixed"


def test_size_distribution_config_probabilistic_fields():
    cfg = SizeDistributionConfig()
    assert cfg.intArrProbAlphaStart == 0.01
    assert cfg.intArrProbAlphaExtend == 0.05
    assert cfg.intArrProbRollingWindowSec == 5
    assert cfg.intArrProbMinLambda == 10.0

    with pytest.raises(ValueError, match="intArrProbAlphaStart and intArrProbAlphaExtend must satisfy"):
        SizeDistributionConfig(intArrProbAlphaStart=0.1, intArrProbAlphaExtend=0.05)
    with pytest.raises(ValueError, match="intArrProbRollingWindowSec must be a positive integer"):
        SizeDistributionConfig(intArrProbRollingWindowSec=0)
    with pytest.raises(ValueError, match="intArrProbMinLambda must be positive"):
        SizeDistributionConfig(intArrProbMinLambda=-5.0)

    parser = ConfigParser()
    parser.add_section('particle_size_distribution')
    parser.set('particle_size_distribution', 'intArrThreshMode', 'probabilistic')
    parser.set('particle_size_distribution', 'intArrProbAlphaStart', '0.005')
    parser.set('particle_size_distribution', 'intArrProbAlphaExtend', '0.02')
    parser.set('particle_size_distribution', 'intArrProbRollingWindowSec', '10')
    parser.set('particle_size_distribution', 'intArrProbMinLambda', '15.0')

    cfg_parsed = SizeDistributionConfig.from_parser(parser)
    assert cfg_parsed.intArrThreshMode == "probabilistic"
    assert cfg_parsed.intArrProbAlphaStart == 0.005
    assert cfg_parsed.intArrProbAlphaExtend == 0.02
    assert cfg_parsed.intArrProbRollingWindowSec == 10
    assert cfg_parsed.intArrProbMinLambda == 15.0

    attrs = cfg_parsed.attrs_for_dataset()
    assert attrs['intArrThreshMode'] == "probabilistic"
    assert attrs['intArrProbAlphaStart'] == 0.005
    assert attrs['intArrProbAlphaExtend'] == 0.02
    assert attrs['intArrProbRollingWindowSec'] == 10
    assert attrs['intArrProbMinLambda'] == 15.0


def test_size_distribution_config_multifeature_fields():
    cfg = SizeDistributionConfig()
    assert cfg.intArrMFScoreStart == 0.75
    assert cfg.intArrMFScoreExtend == 0.55
    assert cfg.intArrMFIatWeight == 0.50
    assert cfg.intArrMFDensityWeight == 0.15
    assert cfg.intArrMFSizeWeight == 0.20
    assert cfg.intArrMFFragmentWeight == 0.10
    assert cfg.intArrMFMorphWeight == 0.05
    assert cfg.intArrMFSmallDiameterMm == 0.20
    assert cfg.intArrMFParentRatio == 2.0
    assert cfg.intArrMFDensityEdgeHalfWindow == 5
    assert cfg.intArrMFDensityMaxSeconds == 1e-3
    assert cfg.intArrMFAreaRatioGood == 0.6
    assert cfg.intArrMFWriteComponentDiagnostics == 0

    # Invalid weights sum
    with pytest.raises(ValueError, match="Multifeature weights must sum to 1.0"):
        SizeDistributionConfig(intArrMFIatWeight=0.1)

    # Invalid weight bounds
    with pytest.raises(ValueError, match="Multifeature weights must be between 0.0 and 1.0"):
        SizeDistributionConfig(intArrMFIatWeight=-0.5, intArrMFDensityWeight=1.5)

    # Invalid non-weight float parameters
    with pytest.raises(ValueError, match="intArrMFSmallDiameterMm must be strictly positive"):
        SizeDistributionConfig(intArrMFSmallDiameterMm=-0.2)
    with pytest.raises(ValueError, match="intArrMFAreaRatioGood must be greater than AREA_RATIO_MIN"):
        SizeDistributionConfig(intArrMFAreaRatioGood=0.2)
    with pytest.raises(ValueError, match="intArrMFScoreExtend must be less than or equal to intArrMFScoreStart"):
        SizeDistributionConfig(intArrMFScoreStart=0.4, intArrMFScoreExtend=0.6)

    # Invalid flags
    with pytest.raises(ValueError, match="intArrMFWriteComponentDiagnostics must be 0 or 1"):
        SizeDistributionConfig(intArrMFWriteComponentDiagnostics=2)

    parser = ConfigParser()
    parser.add_section('particle_size_distribution')
    parser.set('particle_size_distribution', 'intArrThreshMode', 'probabilistic_multifeature')
    parser.set('particle_size_distribution', 'intArrMFScoreStart', '0.8')
    parser.set('particle_size_distribution', 'intArrMFScoreExtend', '0.6')
    parser.set('particle_size_distribution', 'intArrMFIatWeight', '0.40')
    parser.set('particle_size_distribution', 'intArrMFDensityWeight', '0.20')
    parser.set('particle_size_distribution', 'intArrMFSizeWeight', '0.25')
    parser.set('particle_size_distribution', 'intArrMFFragmentWeight', '0.10')
    parser.set('particle_size_distribution', 'intArrMFMorphWeight', '0.05')
    parser.set('particle_size_distribution', 'intArrMFSmallDiameterMm', '0.25')
    parser.set('particle_size_distribution', 'intArrMFParentRatio', '3.0')
    parser.set('particle_size_distribution', 'intArrMFDensityEdgeHalfWindow', '10')
    parser.set('particle_size_distribution', 'intArrMFDensityMaxSeconds', '2e-3')
    parser.set('particle_size_distribution', 'intArrMFAreaRatioGood', '0.7')
    parser.set('particle_size_distribution', 'intArrMFWriteComponentDiagnostics', '1')

    cfg_parsed = SizeDistributionConfig.from_parser(parser)
    assert cfg_parsed.intArrThreshMode == "probabilistic_multifeature"
    assert cfg_parsed.intArrMFScoreStart == 0.8
    assert cfg_parsed.intArrMFScoreExtend == 0.6
    assert cfg_parsed.intArrMFIatWeight == 0.40
    assert cfg_parsed.intArrMFDensityWeight == 0.20
    assert cfg_parsed.intArrMFSizeWeight == 0.25
    assert cfg_parsed.intArrMFFragmentWeight == 0.10
    assert cfg_parsed.intArrMFMorphWeight == 0.05
    assert cfg_parsed.intArrMFSmallDiameterMm == 0.25
    assert cfg_parsed.intArrMFParentRatio == 3.0
    assert cfg_parsed.intArrMFDensityEdgeHalfWindow == 10
    assert cfg_parsed.intArrMFDensityMaxSeconds == 2e-3
    assert cfg_parsed.intArrMFAreaRatioGood == 0.7
    assert cfg_parsed.intArrMFWriteComponentDiagnostics == 1

    attrs = cfg_parsed.attrs_for_dataset()
    assert attrs['intArrThreshMode'] == "probabilistic_multifeature"
    assert attrs['intArrMFScoreStart'] == 0.8
    assert attrs['intArrMFScoreExtend'] == 0.6
    assert attrs['intArrMFIatWeight'] == 0.40
    assert attrs['intArrMFDensityWeight'] == 0.20
    assert attrs['intArrMFSizeWeight'] == 0.25
    assert attrs['intArrMFFragmentWeight'] == 0.10
    assert attrs['intArrMFMorphWeight'] == 0.05
    assert attrs['intArrMFSmallDiameterMm'] == 0.25
    assert attrs['intArrMFParentRatio'] == 3.0
    assert attrs['intArrMFDensityEdgeHalfWindow'] == 10
    assert attrs['intArrMFDensityMaxSeconds'] == 2e-3
    assert attrs['intArrMFAreaRatioGood'] == 0.7
    assert attrs['intArrMFWriteComponentDiagnostics'] == 1


def test_adjacent_used_when_only_adjacent_exists(tmp_path):
    # Setup adjacent config
    spif_dir = tmp_path / "data"
    spif_dir.mkdir()
    spif_file = spif_dir / "dummy.nc"
    
    adj_config = spif_dir / "PROJ.PROBE.ini"
    adj_config.write_text("[particle_image_processing]\ntasMax = 100.0\n")
    
    from cops.config import resolve_probe_config_path
    resolved = resolve_probe_config_path(str(spif_file), "PROJ", "PROBE", config_path=None)
    assert resolved == str(adj_config)


def test_cwd_requires_allow_cwd_fallback_when_only_cwd_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    
    spif_dir = tmp_path / "data"
    spif_dir.mkdir()
    spif_file = spif_dir / "dummy.nc"
    
    cwd_config = tmp_path / "PROJ.PROBE.ini"
    cwd_config.write_text("[particle_image_processing]\ntasMax = 200.0\n")
    
    from cops.config import resolve_probe_config_path
    
    # allow_cwd_fallback=False (default) should return None
    resolved = resolve_probe_config_path(str(spif_file), "PROJ", "PROBE", config_path=None, allow_cwd_fallback=False)
    assert resolved is None
    
    # allow_cwd_fallback=True should fallback to cwd_config
    resolved = resolve_probe_config_path(str(spif_file), "PROJ", "PROBE", config_path=None, allow_cwd_fallback=True)
    assert resolved == str(cwd_config)


def test_ambiguous_different_paths_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    
    spif_dir = tmp_path / "data"
    spif_dir.mkdir()
    spif_file = spif_dir / "dummy.nc"
    
    adj_config = spif_dir / "PROJ.PROBE.ini"
    adj_config.write_text("[particle_image_processing]\ntasMax = 100.0\n")
    
    cwd_config = tmp_path / "PROJ.PROBE.ini"
    cwd_config.write_text("[particle_image_processing]\ntasMax = 200.0\n")
    
    from cops.config import resolve_probe_config_path
    
    # Should raise ValueError regardless of allow_cwd_fallback
    with pytest.raises(ValueError, match="Ambiguous configurations found at different paths"):
        resolve_probe_config_path(str(spif_file), "PROJ", "PROBE", config_path=None, allow_cwd_fallback=False)
        
    with pytest.raises(ValueError, match="Ambiguous configurations found at different paths"):
        resolve_probe_config_path(str(spif_file), "PROJ", "PROBE", config_path=None, allow_cwd_fallback=True)


def test_explicit_config_path_wins(tmp_path):
    spif_dir = tmp_path / "data"
    spif_dir.mkdir()
    spif_file = spif_dir / "dummy.nc"
    
    adj_config = spif_dir / "PROJ.PROBE.ini"
    adj_config.write_text("[particle_image_processing]\ntasMax = 100.0\n")
    
    explicit_config = tmp_path / "custom.ini"
    explicit_config.write_text("[particle_image_processing]\ntasMax = 300.0\n")
    
    from cops.config import resolve_probe_config_path
    resolved = resolve_probe_config_path(str(spif_file), "PROJ", "PROBE", config_path=str(explicit_config))
    assert resolved == str(explicit_config)


def test_missing_explicit_path_raises(tmp_path):
    spif_file = tmp_path / "dummy.nc"
    
    from cops.config import resolve_probe_config_path
    with pytest.raises(FileNotFoundError, match="Explicit configuration file .* not found"):
        resolve_probe_config_path(str(spif_file), "PROJ", "PROBE", config_path=str(tmp_path / "non_existent.ini"))


def test_image_processing_config_phase_bool_validation():
    # Test that boolean values raise ValueError for phase config fields
    with pytest.raises(ValueError, match="phase_area_ratio_floor must be between 0.0 and 1.0"):
        ImageProcessingConfig(phase_area_ratio_floor=True)

    with pytest.raises(ValueError, match="phase_max_liquid_diameter_mm must be a positive number"):
        ImageProcessingConfig(phase_max_liquid_diameter_mm=True)

    with pytest.raises(ValueError, match="phase_size_rule_diodes must be a positive integer"):
        ImageProcessingConfig(phase_size_rule_diodes=True)
