import pytest
import numpy as np
import xarray as xr
from configparser import ConfigParser

from cops.config import ImageProcessingConfig
from cops.analysis import (
    classify_particle_phase,
    apply_level1_bulk_properties_and_qc,
    size_distribution_segment,
    vectorized_single_vt,
)
from cops.variables import LEVEL_1_VARIABLES, LEVEL_2_VARIABLES


def test_image_processing_config_phase_fields():
    # Test default values
    cfg = ImageProcessingConfig()
    assert cfg.phase_method == "soda2_roundness"
    assert cfg.phase_roundness_mode == "standard"
    assert cfg.phase_area_ratio_floor == 0.40
    assert cfg.phase_max_liquid_diameter_mm == 6.0
    assert cfg.phase_size_rule_diodes == 10

    # Test custom values & validation
    cfg_custom = ImageProcessingConfig(
        phase_method="none",
        phase_roundness_mode="strict",
        phase_area_ratio_floor=0.55,
        phase_max_liquid_diameter_mm=5.0,
        phase_size_rule_diodes=8,
    )
    assert cfg_custom.phase_method == "none"
    assert cfg_custom.phase_roundness_mode == "strict"
    assert cfg_custom.phase_area_ratio_floor == 0.55
    assert cfg_custom.phase_max_liquid_diameter_mm == 5.0
    assert cfg_custom.phase_size_rule_diodes == 8

    # Test parser loading
    parser = ConfigParser()
    parser.add_section('particle_image_processing')
    parser.set('particle_image_processing', 'phase_method', 'soda2_roundness')
    parser.set('particle_image_processing', 'phase_roundness_mode', 'strict')
    parser.set('particle_image_processing', 'phase_area_ratio_floor', '0.45')
    parser.set('particle_image_processing', 'phase_max_liquid_diameter_mm', '4.0')
    parser.set('particle_image_processing', 'phase_size_rule_diodes', '12')

    cfg_parsed = ImageProcessingConfig.from_parser(parser)
    assert cfg_parsed.phase_method == "soda2_roundness"
    assert cfg_parsed.phase_roundness_mode == "strict"
    assert cfg_parsed.phase_area_ratio_floor == 0.45
    assert cfg_parsed.phase_max_liquid_diameter_mm == 4.0
    assert cfg_parsed.phase_size_rule_diodes == 12

    # Validation errors
    with pytest.raises(ValueError, match="phase_method must be"):
        ImageProcessingConfig(phase_method="invalid_mode")
    with pytest.raises(ValueError, match="phase_roundness_mode must be"):
        ImageProcessingConfig(phase_roundness_mode="invalid_mode")
    with pytest.raises(ValueError, match="phase_area_ratio_floor must be"):
        ImageProcessingConfig(phase_area_ratio_floor=1.5)


def test_classify_particle_phase_rules():
    # 0.025 mm diode size
    diode_size = 0.025

    # 1. Homogeneous freezing override: Temp < -40 => Ice (2)
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.9, 0.9]),
        holroyd_habit=np.array(['s', 't']),
        diameter_mm=np.array([0.1, 0.1]),
        diode_size_mm=diode_size,
        Temp=np.array([-45.0, -41.0]),
    )
    assert np.all(phase == 2)

    # 2. Floor Check: arearatio_filled < floor (0.40) => Ice (2)
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.35]),
        holroyd_habit=np.array(['s']),
        diameter_mm=np.array([0.1]),
        diode_size_mm=diode_size,
        Temp=np.array([-10.0]),
    )
    assert phase[0] == 2

    # 3. Max size check: diameter > max_liquid (6.0) => Ice (2)
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.9]),
        holroyd_habit=np.array(['s']),
        diameter_mm=np.array([7.0]),
        diode_size_mm=diode_size,
        Temp=np.array([-10.0]),
    )
    assert phase[0] == 2

    # 4. Standard mode thresholds (large particles > 10 diodes)
    # 10 diodes * 0.025 = 0.25 mm
    # For large particle (D = 0.3 mm > 0.25 mm):
    # standard threshold is 0.50. 0.55 should pass (Liquid=1), 0.45 should fail (Ice=2)
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.55, 0.45]),
        holroyd_habit=np.array(['s', 'h']),
        diameter_mm=np.array([0.3, 0.3]),
        diode_size_mm=diode_size,
        Temp=np.array([-10.0, -10.0]),
        phase_roundness_mode="standard",
    )
    assert phase[0] == 1
    assert phase[1] == 2

    # 5. Strict mode thresholds (large particles > 10 diodes)
    # strict threshold is 0.70. 0.75 should pass (Liquid=1), 0.65 should fail (Ice=2)
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.75, 0.65]),
        holroyd_habit=np.array(['s', 'h']),
        diameter_mm=np.array([0.3, 0.3]),
        diode_size_mm=diode_size,
        Temp=np.array([-10.0, -10.0]),
        phase_roundness_mode="strict",
    )
    assert phase[0] == 1
    assert phase[1] == 2

    # 6. Tiny particles (D <= 10 diodes)
    # D = 0.2 mm <= 0.25 mm. Threshold is 0.40.
    # 0.45 should pass (Liquid=1), 0.35 should fail (Ice=2)
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.45, 0.35]),
        holroyd_habit=np.array(['t', 't']),
        diameter_mm=np.array([0.2, 0.2]),
        diode_size_mm=diode_size,
        Temp=np.array([-10.0, -10.0]),
    )
    assert phase[0] == 1
    assert phase[1] == 2

    # 7. Warm regime override: Temp > 0 => Habit spherical/tiny and arearatio >= floor (0.4) => Liquid (1)
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.42, 0.42]),
        holroyd_habit=np.array(['s', 'h']), # s is liquid habit, h is ice habit
        diameter_mm=np.array([0.3, 0.3]), # large (> 0.25)
        diode_size_mm=diode_size,
        Temp=np.array([5.0, 5.0]),
        phase_roundness_mode="strict", # standard liquid would require 0.70 for large drops
    )
    assert phase[0] == 1 # spherical habit override passes in warm regime
    assert phase[1] == 2 # non-spherical habit is classified as ice


def test_tiny_particle_soda2_threshold_and_configurable_floor():
    common = {
        'holroyd_habit': np.array(['t']),
        'diameter_mm': np.array([0.2]),
        'diode_size_mm': 0.025,
    }

    # Lowering the configurable floor does not relax the fixed SODA2 threshold
    # in the mixed-phase regime: area ratio 0.30 remains unclassified.
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.30]),
        Temp=np.array([-10.0]),
        phase_area_ratio_floor=0.20,
        **common,
    )
    assert phase[0] == 0

    # Raising the floor can make the rule stricter: a particle that passes the
    # fixed 0.40 SODA2 threshold is rejected by the higher configurable floor.
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.45]),
        Temp=np.array([-10.0]),
        phase_area_ratio_floor=0.55,
        **common,
    )
    assert phase[0] == 2

    # The warm liquid-habit override intentionally uses the configurable floor
    # directly, so a tiny spherical candidate above 0.20 is accepted as liquid.
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.30]),
        Temp=np.array([5.0]),
        phase_area_ratio_floor=0.20,
        **common,
    )
    assert phase[0] == 1


def test_liquid_mass_and_vt():
    # Liquid mass formula check: m = 1e-3 * pi/6 * D^3
    # For D = 2.0 mm, mass should be 1e-3 * pi/6 * 8.0 = 4.18879e-3 g
    d_clean = np.array([2.0])
    particle_phase = np.array([1], dtype=np.int8)
    particle_mass_liquid = np.where(
        particle_phase == 1,
        1e-3 * (np.pi / 6.0) * d_clean**3,
        0.0
    )
    expected_mass = 1e-3 * (np.pi / 6.0) * 8.0
    assert pytest.approx(particle_mass_liquid[0]) == expected_mass

    # Test vectorized_single_vt liquid calculations
    # Pres = 1013.25 hPa, Temp = 15.0 °C
    # mass converted to kg (expected_mass * 1e-3)
    # diameter converted to m (2.0 * 1e-3)
    vt_liq = vectorized_single_vt(
        diameter=2.0 * 1e-3,
        area_ratio=1.0,
        mass=expected_mass * 1e-3,
        P=1013.25,
        T=15.0
    )
    assert vt_liq > 0.0


def test_legacy_input_cases_and_budget():
    # Setup dummy dataset for size_distribution_segment
    time = np.array([36000.0, 36001.0])
    bin_edges = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    bin_width = np.diff(bin_edges)

    # 2 particles
    ds = xr.Dataset(
        {
            'ParticleAutoReject': (('particle',), np.array(["0", "0"], dtype='U1')),
            'InterArrivalTime': (('particle',), np.array([1.0, 1.0], dtype=float)),
            'ParticleArea': (('particle',), np.array([0.01, 0.05], dtype=float)),
            'HolroydHabit': (('particle',), np.array(['s', 's'], dtype='U1')),
            'center_in': (('particle',), np.array([1, 1], dtype=np.byte)),
            'all_in': (('particle',), np.array([1, 1], dtype=np.byte)),
            'tas': (('particle',), np.array([100.0, 100.0], dtype=float)),
            'D_s': (('particle',), np.array([150.0, 300.0], dtype=float)),
            'D_eq': (('particle',), np.array([150.0, 300.0], dtype=float)),
        },
        coords={
            'particle': np.array([0, 1], dtype=int),
        }
    )

    # Probe processing attrs
    ds.attrs['tasMax'] = 170.0
    ds.attrs['bin_edges'] = bin_edges
    ds.attrs['bin_width'] = bin_width
    ds.attrs['armdst'] = 61.0
    ds.attrs['diode_num'] = 64
    ds.attrs['diode_size'] = 0.025
    ds.attrs['probe_type'] = 0
    ds.attrs['applyIntArrThresh'] = 0
    ds.attrs['defaultIntArrThresh'] = 1e-5
    ds.attrs['reaccptShatrs'] = 0
    ds.attrs['reaccptD'] = 0.05
    ds.attrs['reaccptMaxIAT'] = 1e-4
    ds.attrs['diameter_choice'] = 6 # D_s
    ds.attrs['SAmethod'] = 1
    ds.attrs['iCreateAspectRatio'] = 0
    ds.attrs['iCreateBad'] = 0
    ds.attrs['phase_method'] = "soda2_roundness"
    ds.attrs['phase_roundness_mode'] = "standard"

    # CASE A: Missing AreaRatioFilled and particle_phase => Skip phase processing
    ds_case_a = ds.copy()
    res_a = size_distribution_segment(ds_case_a)
    assert res_a.attrs['phase_processing_status'] == "missing_input_skipping"
    assert res_a['tas'].item() == pytest.approx(100.0)
    assert 'LWC' not in res_a
    assert 'IWC' not in res_a
    assert 'TWC' not in res_a

    # CASE C: AreaRatioFilled is present, but particle_phase is missing
    # D_s is 150 um (0.15 mm) and 300 um (0.3 mm)
    # tiny: 0.15 mm / 0.025 mm = 6 diodes <= 10 diodes => threshold 0.40. ar_filled = 0.90 => Liquid
    # large: 0.3 mm / 0.025 mm = 12 diodes > 10 diodes => threshold 0.50. ar_filled = 0.45 => Ice (using ice habit 'h')
    ds_case_c = ds.copy()
    ds_case_c['AreaRatioFilled'] = xr.DataArray(np.array([0.90, 0.45]), dims='particle')
    ds_case_c['HolroydHabit'] = xr.DataArray(np.array(['s', 'h'], dtype='U1'), dims='particle')
    res_c = size_distribution_segment(ds_case_c)
    assert res_c.attrs['phase_processing_status'] == "enabled"
    # Verify both LWC and IWC are non-zero / non-nan
    assert res_c['LWC'].values > 0.0
    assert res_c['IWC'].values > 0.0
    assert res_c['UWC'].values >= 0.0
    assert res_c['TWC'].values > 0.0
    # Verify water content budget holds: TWC = LWC + IWC + UWC
    assert pytest.approx(res_c['TWC'].values) == (res_c['LWC'].values + res_c['IWC'].values + res_c['UWC'].values)

    # CASE B: particle_phase is present but liquid variables are missing
    ds_case_b = ds.copy()
    ds_case_b['particle_phase'] = xr.DataArray(np.array([1, 2], dtype=np.int8), dims='particle')
    ds_case_b['AreaRatioFilled'] = xr.DataArray(np.array([0.90, 0.45]), dims='particle')
    res_b = size_distribution_segment(ds_case_b)
    assert res_b.attrs['phase_processing_status'] == "enabled"
    assert res_b['LWC'].values > 0.0
    assert res_b['IWC'].values > 0.0
    assert pytest.approx(res_b['TWC'].values) == (res_b['LWC'].values + res_b['IWC'].values + res_b['UWC'].values)

    # Missing TAS makes every sample-volume bin invalid. Derived concentration
    # and water-content products must remain NaN rather than looking like a
    # physically meaningful zero-particle observation.
    ds_invalid_tas = ds.copy(deep=True)
    ds_invalid_tas['tas'] = xr.DataArray(
        np.array([np.nan, np.nan]), dims='particle'
    )
    ds_invalid_tas['particle_phase'] = xr.DataArray(
        np.array([1, 2], dtype=np.int8), dims='particle'
    )
    ds_invalid_tas['AreaRatioFilled'] = xr.DataArray(
        np.array([0.90, 0.45]), dims='particle'
    )

    res_invalid_tas = size_distribution_segment(ds_invalid_tas)

    assert np.isnan(res_invalid_tas['sample_vol'].values).all()
    for variable in ('n_D', 'mass', 'n_D_liquid', 'mass_liquid'):
        assert np.isnan(res_invalid_tas[variable].values).all(), variable
    for variable in ('conc', 'conc_liquid', 'LWC', 'IWC', 'UWC', 'TWC'):
        assert np.isnan(res_invalid_tas[variable].values), variable


def test_phase_method_none_behavior():
    # Setup dummy dataset
    bin_edges = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    bin_width = np.diff(bin_edges)
    ds = xr.Dataset(
        {
            'ParticleAutoReject': (('particle',), np.array(["0", "0"], dtype='U1')),
            'InterArrivalTime': (('particle',), np.array([1.0, 1.0], dtype=float)),
            'ParticleArea': (('particle',), np.array([0.01, 0.05], dtype=float)),
            'HolroydHabit': (('particle',), np.array(['s', 's'], dtype='U1')),
            'center_in': (('particle',), np.array([1, 1], dtype=np.byte)),
            'all_in': (('particle',), np.array([1, 1], dtype=np.byte)),
            'tas': (('particle',), np.array([100.0, 100.0], dtype=float)),
            'D_s': (('particle',), np.array([150.0, 300.0], dtype=float)),
            'D_eq': (('particle',), np.array([150.0, 300.0], dtype=float)),
        },
        coords={
            'particle': np.array([0, 1], dtype=int),
        }
    )
    ds.attrs['tasMax'] = 170.0
    ds.attrs['bin_edges'] = bin_edges
    ds.attrs['bin_width'] = bin_width
    ds.attrs['armdst'] = 61.0
    ds.attrs['diode_num'] = 64
    ds.attrs['diode_size'] = 0.025
    ds.attrs['probe_type'] = 0
    ds.attrs['applyIntArrThresh'] = 0
    ds.attrs['defaultIntArrThresh'] = 1e-5
    ds.attrs['reaccptShatrs'] = 0
    ds.attrs['reaccptD'] = 0.05
    ds.attrs['reaccptMaxIAT'] = 1e-4
    ds.attrs['diameter_choice'] = 6 # D_s
    ds.attrs['SAmethod'] = 1
    ds.attrs['iCreateAspectRatio'] = 0
    ds.attrs['iCreateBad'] = 0
    ds.attrs['phase_method'] = "none"
    ds.attrs['phase_roundness_mode'] = "standard"

    res = size_distribution_segment(ds)
    assert res.attrs['phase_processing_status'] == "disabled"

    # Verify phase-specific variables are completely omitted from output
    for var in ['LWC', 'IWC', 'UWC', 'TWC', 'n_D_liquid', 'n_D_ice', 'n_D_unknown', 'mass_liquid', 'mass_ice', 'mass_unknown']:
        assert var not in res


def test_missing_temp_morphology_only_fallback():
    # D = 0.3 mm > 0.25 mm. With standard mode (large threshold = 0.50)
    # D = 0.3 mm, arearatio = 0.55, habit = 's' (spherical)
    # Temp = None. This should use morphology-only logic and identify as Liquid (1)
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.55]),
        holroyd_habit=np.array(['s']),
        diameter_mm=np.array([0.3]),
        diode_size_mm=0.025,
        Temp=None,
        phase_roundness_mode="standard"
    )
    assert phase[0] == 1

    # Large diameter > 6.0 mm should be Ice (2) even with Temp=None
    phase = classify_particle_phase(
        arearatio_filled=np.array([0.9]),
        holroyd_habit=np.array(['s']),
        diameter_mm=np.array([7.0]),
        diode_size_mm=0.025,
        Temp=None
    )
    assert phase[0] == 2


def test_liquid_re_density_shape_factor():
    from cops.analysis import normalize_and_calculate_concentrations
    # Setup dummy distribution inputs
    dist = {
        'count': np.array([1, 1, 0, 0, 0]),
        'count_AreaR': np.array([1, 1, 0, 0, 0]),
        'HabitSD': np.zeros((5, 10)),
        'HabitMSD': np.zeros((5, 10)),
        'area': np.array([0.05, 0.05, 0.0, 0.0, 0.0]),
        'partarea': np.array([0.05, 0.05, 0.0, 0.0, 0.0]),
        'iwc': np.array([1.0, 2.0, 0.0, 0.0, 0.0]), # mass binned Stat [g]
        'iwcbl': np.array([1.0, 2.0, 0.0, 0.0, 0.0]),
        'vt': np.array([1.0, 1.0, 0.0, 0.0, 0.0]),
        'pr': np.array([1.0, 2.0, 0.0, 0.0, 0.0]),
        'area_dist2': np.zeros((5, 10)),
        'mean_ar1': np.array([0.9, 0.9, 0.0, 0.0, 0.0])
    }
    svol2 = np.array([1000.0, 1000.0, 1000.0, 1000.0, 1000.0])
    binwidth_cm = np.array([0.01, 0.01, 0.01, 0.01, 0.01])

    # Calculate liquid normalized variables (density=1.0, shape_factor=0.75)
    res_liquid = normalize_and_calculate_concentrations(
        dist, svol2, binwidth_cm, iCreateAspectRatio=0,
        density=1.0, shape_factor=0.75
    )
    # Calculate ice normalized variables (density=0.91, shape_factor=np.sqrt(3)/3.0)
    res_ice = normalize_and_calculate_concentrations(
        dist, svol2, binwidth_cm, iCreateAspectRatio=0,
        density=0.91, shape_factor=np.sqrt(3)/3.0
    )

    assert res_liquid['re'] > 0.0
    assert res_ice['re'] > 0.0
    # Liquid density = 1.0, shape_factor = 0.75 => ratio = 0.75
    # Ice density = 0.91, shape_factor = 0.577 => ratio = 0.634
    # Therefore re_liquid should differ from re_ice by exactly (0.75 / 1.0) / (0.577 / 0.91)
    expected_ratio = (0.75 / 1.0) / ((np.sqrt(3)/3.0) / 0.91)
    assert pytest.approx(res_liquid['re'] / res_ice['re']) == expected_ratio


def test_phase_configuration_provenance_persistence():
    from cops.config import SizeDistributionConfig
    # Setup dummy dataset with time interval attributes
    bin_edges = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    bin_width = np.diff(bin_edges)
    ds = xr.Dataset(
        {
            'ParticleAutoReject': (('particle',), np.array(["0", "0"], dtype='U1')),
            'InterArrivalTime': (('particle',), np.array([1.0, 1.0], dtype=float)),
            'ParticleArea': (('particle',), np.array([0.01, 0.05], dtype=float)),
            'HolroydHabit': (('particle',), np.array(['s', 's'], dtype='U1')),
            'center_in': (('particle',), np.array([1, 1], dtype=np.byte)),
            'all_in': (('particle',), np.array([1, 1], dtype=np.byte)),
            'tas': (('particle',), np.array([100.0, 100.0], dtype=float)),
            'D_s': (('particle',), np.array([150.0, 300.0], dtype=float)),
            'D_eq': (('particle',), np.array([150.0, 300.0], dtype=float)),
        },
        coords={
            'particle': np.array([0, 1], dtype=int),
        }
    )
    ds.attrs['tasMax'] = 170.0
    ds.attrs['bin_edges'] = bin_edges
    ds.attrs['bin_width'] = bin_width
    ds.attrs['armdst'] = 61.0
    ds.attrs['diode_num'] = 64
    ds.attrs['diode_size'] = 0.025
    ds.attrs['probe_type'] = 0
    ds.attrs['applyIntArrThresh'] = 0
    ds.attrs['defaultIntArrThresh'] = 1e-5
    ds.attrs['reaccptShatrs'] = 0
    ds.attrs['reaccptD'] = 0.05
    ds.attrs['reaccptMaxIAT'] = 1e-4
    ds.attrs['diameter_choice'] = 6 # D_s
    ds.attrs['SAmethod'] = 1
    ds.attrs['iCreateAspectRatio'] = 0
    ds.attrs['iCreateBad'] = 0
    ds.attrs['phase_method'] = "soda2_roundness"
    ds.attrs['phase_roundness_mode'] = "strict"
    ds.attrs['phase_area_ratio_floor'] = 0.40
    ds.attrs['phase_max_liquid_diameter_mm'] = 6.0
    ds.attrs['phase_size_rule_diodes'] = 10

    res = size_distribution_segment(ds)
    # Check that phase config values were preserved in the output dataset global attributes
    assert res.attrs['phase_method'] == "soda2_roundness"
    assert res.attrs['phase_roundness_mode'] == "strict"
    assert res.attrs['phase_area_ratio_floor'] == 0.40
    assert res.attrs['phase_max_liquid_diameter_mm'] == 6.0
    assert res.attrs['phase_size_rule_diodes'] == 10
