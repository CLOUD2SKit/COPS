"""Selected diameters, bulk provenance and reuse guards (no scikit-learn).

Includes regressions for the three provenance bypasses found in independent review:
direct ``size_distribution_segment`` reuse of stale bulk, ``add_level1_ml_sizing_outputs``
certifying pre-existing bulk, and an explicit missing ``config_path`` silently skipping.
"""

from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from cops.analysis import apply_level1_bulk_properties_and_qc, size_distribution_segment
from cops.config import (ConfigProvenance, ImageProcessingConfig, MLSizingConfig,
                         ProbeProcessingConfig, SizeDistributionConfig)
from cops.ml import schema as S
from cops.ml.errors import MLConfigurationError, StaleOutputError
from cops.ml.sizing.pipeline import add_level1_ml_sizing_outputs
from cops.ml.sizing.selection import (ML_OUTPUTS_ATTR, SELECTED_DIAMETER_ATTR, SELECTION_ATTR, check_existing_level1,
                                      check_existing_level2, check_level2_inputs,
                                      check_persisted_selected_diameter, diameter_selection_record,
                                      provenance_attrs, resolve_particle_diameter_um,
                                      selected_diameter_attrs, selected_diameter_record, selected_ml_diameter)

ML_OUT = {"bundle_name": "b", "bundle_manifest_sha256": "m" * 64, "feature_schema_digest": "f",
          "probe": "2DS", "particle_mask": 0, "model_sha256": {"knn": "k" * 64, "hgb": "h" * 64}}


def _level1():
    """Three particles: ML available, ML unavailable (status 1), ML available + tiny N_s."""
    ds = xr.Dataset({k: ("particle", v) for k, v in {
        "D_s": np.array([200, 400, 600], dtype=np.float32),
        "N_s": np.array([20, 40, 1.5], dtype=np.float32),
        "D_eq": np.array([195, 390, 570], dtype=np.float32),
        "D_s_knn": np.array([300, np.nan, 1000], dtype=np.float32),
        "ml_status_knn": np.array([0, 1, 0], dtype=np.uint8),
        "ParticleArea": np.array([0.03, 0.12, 0.25]),
        "HolroydHabit": np.array(["s", "s", "s"]),
        "AreaRatioFilled": np.array([0.95, 0.95, 0.95]),
        "ParticleAutoReject": np.array(["0", "0", "0"]),
        "InterArrivalTime": np.array([0.1, 0.1, 0.1]),
        "time_sec": np.array([1000, 1000, 1000], dtype=np.int32),
        "all_in": np.ones(3, dtype=np.int8), "center_in": np.ones(3, dtype=np.int8),
    }.items()}, attrs={"diode_size": 0.01})
    ds.attrs[ML_OUTPUTS_ATTR] = provenance_attrs(None, ML_OUT)[ML_OUTPUTS_ATTR]
    return ds


CORE = xr.Dataset({"tas": ("Images", [100.0, 100.0, 100.0]),
                   "overload_flag": ("Images", np.zeros(3, dtype=np.uint8))})


def _cfg(choice, min_n_s=0.0):
    ml = MLSizingConfig(families=("knn",), bundle_path="/unused", model_probe="2DS", min_n_s=min_n_s)
    return ProbeProcessingConfig(
        ImageProcessingConfig(),
        SizeDistributionConfig(probe_type=2, diameter_choice=choice, applyIntArrThresh=0,
                               reaccptShatrs=0, iCreateBad=0, iCreateAspectRatio=0),
        ConfigProvenance(None, "test"), ml)


def test_effective_diameter_fallback_and_cutoff():
    ds = _level1()
    eff, src = selected_ml_diameter(ds, "knn")
    np.testing.assert_array_equal(eff, np.float32([300, 400, 1000]))
    assert src.tolist() == [S.SOURCE_ML, S.SOURCE_FALLBACK_UNAVAILABLE, S.SOURCE_ML]
    eff, src = selected_ml_diameter(ds, "knn", min_n_s=2.0)
    np.testing.assert_array_equal(eff, np.float32([300, 400, 600]))
    assert src[2] == S.SOURCE_FALLBACK_BELOW_MIN_N_S
    # Choices 1-7 are the stored variable itself.
    assert resolve_particle_diameter_um(ds, 6).identical(ds["D_s"])
    with pytest.raises(MLConfigurationError):
        selected_ml_diameter(ds.drop_vars("D_s_knn"), "knn")


def test_active_level1_equals_raw_path_with_substituted_diameter():
    """Independent control: choice 6 on D_s := expected selected diameter."""
    active = apply_level1_bulk_properties_and_qc(_level1(), CORE, _cfg(8))
    oracle_in = _level1()
    oracle_in["D_s"] = ("particle", np.float32([300, 400, 1000]))
    oracle = apply_level1_bulk_properties_and_qc(oracle_in, CORE, replace(_cfg(6), ml=MLSizingConfig()))
    for k in ("particle_mass", "area_ratio", "particle_vt", "particle_pr", "particle_phase",
              "particle_mass_liquid", "ParticleAutoReject"):
        np.testing.assert_array_equal(active[k].values, oracle[k].values)
    np.testing.assert_array_equal(active["D_s"].values, np.float32([200, 400, 600]))  # raw kept
    assert diameter_selection_record(8, ml_outputs=ML_OUT)["ml"]["family"] == "knn"
    assert '"diameter_choice": 8' in active.attrs[SELECTION_ATTR]


def _segment(ds, cfg):
    ds = ds.copy(deep=True)
    ds["tas"] = ("particle", [100.0, 100.0, 100.0])
    for part in (cfg.size, cfg.image, cfg.ml):
        ds.attrs.update(part.attrs_for_dataset())
    edges = np.arange(0.005, 1.805, 0.01)
    ds.attrs.update({"bin_edges": edges, "bin_width": np.diff(edges), "diode_num": 128,
                     "diode_size": 0.01, "armdst": 70.0})
    return size_distribution_segment(ds)


def test_segment_refuses_stale_cached_bulk():
    raw = apply_level1_bulk_properties_and_qc(_level1(), CORE, _cfg(6))
    with pytest.raises(StaleOutputError):
        _segment(raw, _cfg(8))                        # raw bulk -> active ML
    active = apply_level1_bulk_properties_and_qc(_level1(), CORE, _cfg(8))
    with pytest.raises(StaleOutputError):
        _segment(active, _cfg(6))                     # active bulk -> raw
    with pytest.raises(StaleOutputError):
        _segment(active, _cfg(8, min_n_s=2.0))        # changed support cutoff
    legacy = raw.copy()
    for key in (SELECTION_ATTR, "diameter_selection_signature"):
        legacy.attrs.pop(key)
    _segment(legacy, _cfg(6))                         # legacy raw reuse unchanged
    with pytest.raises(StaleOutputError):
        _segment(legacy, _cfg(8))
    # Consistent reuse and geometry-only input both work and agree.
    reused = _segment(active, _cfg(8))
    recomputed = _segment(_level1(), _cfg(8))
    np.testing.assert_array_equal(reused["n_D"].values, recomputed["n_D"].values)


def test_ml_materialization_never_certifies_existing_bulk():
    bulk = apply_level1_bulk_properties_and_qc(_level1(), CORE, _cfg(6))
    with pytest.raises(MLConfigurationError):
        add_level1_ml_sizing_outputs(bulk, CORE, _cfg(10), instrument=None)
    # Disabled ML returns the dataset untouched (no attributes added).
    before = dict(bulk.attrs)
    add_level1_ml_sizing_outputs(bulk, CORE, replace(_cfg(6), ml=MLSizingConfig()), instrument=None)
    assert bulk.attrs == before


def test_reuse_guards():
    act = diameter_selection_record(8, ml_outputs=ML_OUT)
    raw = diameter_selection_record(6)
    raw_bulk_attrs = provenance_attrs(raw, ML_OUT)
    with pytest.raises(StaleOutputError):
        check_level2_inputs(raw_bulk_attrs, True, act, "t")
    check_level2_inputs(raw_bulk_attrs, False, act, "t")          # geometry-only Level-1
    with pytest.raises(StaleOutputError):
        check_existing_level1({}, raw, ML_OUT, None, "t")               # raw group -> ML request
    with pytest.raises(StaleOutputError):
        check_existing_level1(provenance_attrs(act, ML_OUT), raw, None, None, "t")
    check_existing_level1({}, raw, None, None, "t")                      # legacy raw skip
    with pytest.raises(StaleOutputError):
        check_existing_level2(provenance_attrs(act, ML_OUT), raw, None, "t")
    other = {**ML_OUT, "bundle_manifest_sha256": "z" * 64}
    with pytest.raises(StaleOutputError):                         # diagnostic bundle change
        check_existing_level2(provenance_attrs(raw, ML_OUT), raw, other, "t")
    with pytest.raises(StaleOutputError):                         # model family change
        check_level2_inputs(provenance_attrs(None, ML_OUT), False,
                            diameter_selection_record(10, ml_outputs={**ML_OUT, "model_sha256": {"hgb": "x"}}), "t")


def test_conflicting_old_and_new_provenance_is_rejected():
    attrs = provenance_attrs(diameter_selection_record(6), ML_OUT)
    attrs["ml_outputs_signature"] = "different legacy identity"
    with pytest.raises(StaleOutputError, match="conflicting ML metadata"):
        check_existing_level2(attrs, diameter_selection_record(6), ML_OUT, "t")


def test_conflicting_selected_diameter_records_reject_matching_signatures():
    selection = diameter_selection_record(8, ml_outputs=ML_OUT)
    attrs = {**provenance_attrs(selection, ML_OUT), **selected_diameter_attrs(selection)}
    checks = (
        lambda: check_existing_level1(attrs, selection, ML_OUT, selection, "t"),
        lambda: check_level2_inputs(attrs, True, selection, "t"),
        lambda: check_existing_level2(attrs, selection, ML_OUT, "t"),
        lambda: check_persisted_selected_diameter(xr.Dataset(attrs=attrs), 8),
    )
    attrs["effective_diameter_selection"] = attrs[SELECTED_DIAMETER_ATTR]
    for check in checks:
        check()
    different = diameter_selection_record(10, ml_outputs=ML_OUT)
    attrs["effective_diameter_selection"] = selected_diameter_attrs(different)[SELECTED_DIAMETER_ATTR]
    for check in checks:
        with pytest.raises(StaleOutputError, match="conflicting ML metadata attributes selected_diameter_selection"):
            check()


def test_effective_resolver_requires_positive_ml_size():
    """status 0 with a zero/negative raw ML size is not selectable (fallback, not ML)."""
    ds = _level1()
    ds["D_s_knn"] = ("particle", np.float32([0.0, np.nan, -5.0]))
    ds["ml_status_knn"] = ("particle", np.uint8([0, 1, 0]))
    eff, src = selected_ml_diameter(ds, "knn")
    np.testing.assert_array_equal(eff, ds["D_s"].values)
    assert src.tolist() == [S.SOURCE_FALLBACK_UNAVAILABLE] * 3


def test_geometry_only_effective_identity_guard():
    """Persisted D_selected identity is checked even when no bulk/QC record exists."""
    hgb = selected_diameter_record(10, "D_s", 0.0, ML_OUT)
    attrs = {**provenance_attrs(None, ML_OUT), **selected_diameter_attrs(hgb)}
    check_existing_level1(attrs, None, ML_OUT, hgb, "t")                  # same request: skip ok
    for other in (selected_diameter_record(8, "D_s", 0.0, ML_OUT),       # family change
                  selected_diameter_record(10, "D_s", 10000.0, ML_OUT),  # cutoff change
                  None):                                                 # active -> diagnostic
        with pytest.raises(StaleOutputError):
            check_existing_level1(attrs, None, ML_OUT, other, "t")
    with pytest.raises(StaleOutputError):                                 # diagnostic -> active
        check_existing_level1(provenance_attrs(None, ML_OUT), None, ML_OUT, hgb, "t")
    assert selected_diameter_record(6, "D_s", 0.0, ML_OUT) is None


def test_active_choice_requires_family_and_probe():
    with pytest.raises(MLConfigurationError):
        replace(_cfg(9))                                           # rf not enabled
    with pytest.raises(MLConfigurationError):
        ProbeProcessingConfig(ImageProcessingConfig(), SizeDistributionConfig(diameter_choice=8),
                              ConfigProvenance(None, "t"),
                              MLSizingConfig(families=("knn",), bundle_path="/b"))


# ---- split / mixed records and guards -----------------------------------------------------
SPLIT_OUT = {"bundle_name": "s", "bundle_manifest_sha256": "s" * 64, "bundle_format_version": 2,
             "population_mode": "split", "feature_schema_digest": {"entire_in": "fe", "edge": "fg"},
             "probe": "2DS", "particle_mask": 0,
             "model_sha256": {"knn": {"entire_in": "ke", "edge": "kg"},
                              "hgb": {"entire_in": "he", "edge": "hg"}},
             "mixed_families": {"entire_in": "knn", "edge": "hgb"}}


def test_split_selection_records():
    from cops.ml.utils import signature
    knn = diameter_selection_record(8, ml_outputs=SPLIT_OUT)
    assert knn["ml"]["families"] == {"entire_in": "knn", "edge": "knn"}
    assert knn["ml"]["model_sha256"] == {"entire_in": "ke", "edge": "kg"}
    mixed = diameter_selection_record(11, ml_outputs=SPLIT_OUT)
    assert mixed["diameter_variable"] == "D_s_ml"
    assert mixed["ml"]["model_sha256"] == {"entire_in": "ke", "edge": "hg"}
    with pytest.raises(MLConfigurationError):                    # choice 11 needs split outputs
        diameter_selection_record(11, ml_outputs=ML_OUT)
    with pytest.raises(MLConfigurationError):                    # ... with a mixed mapping
        diameter_selection_record(11, ml_outputs={**SPLIT_OUT, "mixed_families": None})
    with pytest.raises(MLConfigurationError):                    # rf not produced
        diameter_selection_record(9, ml_outputs=SPLIT_OUT)
    # Each identity input changes the selection signature.
    base = signature(mixed)
    variants = [
        {**SPLIT_OUT, "model_sha256": {**SPLIT_OUT["model_sha256"], "hgb": {"entire_in": "he", "edge": "X"}}},
        {**SPLIT_OUT, "model_sha256": {**SPLIT_OUT["model_sha256"], "knn": {"entire_in": "X", "edge": "kg"}}},
        {**SPLIT_OUT, "feature_schema_digest": {"entire_in": "fe", "edge": "X"}},
        {**SPLIT_OUT, "mixed_families": {"entire_in": "hgb", "edge": "hgb"}},
        {**SPLIT_OUT, "bundle_manifest_sha256": "X" * 64},
    ]
    for v in variants:
        assert signature(diameter_selection_record(11, ml_outputs=v)) != base
    assert signature(diameter_selection_record(11, "D_s", 3.0, SPLIT_OUT)) != base       # cutoff
    assert signature(diameter_selection_record(11, "other", 0.0, SPLIT_OUT)) != base     # fallback
    # Same family under entire-only vs split never shares an identity.
    assert signature(diameter_selection_record(8, ml_outputs=ML_OUT)) != signature(knn)


def test_split_level2_input_guard():
    sel = diameter_selection_record(11, ml_outputs=SPLIT_OUT)
    check_level2_inputs(provenance_attrs(None, SPLIT_OUT), False, sel, "t")
    for produced in ({**SPLIT_OUT, "mixed_families": {"entire_in": "hgb", "edge": "knn"}},
                     {**SPLIT_OUT, "mixed_families": None},
                     {**SPLIT_OUT, "model_sha256": {**SPLIT_OUT["model_sha256"], "hgb": {"entire_in": "he", "edge": "Z"}}},
                     ML_OUT):
        with pytest.raises(StaleOutputError):
            check_level2_inputs(provenance_attrs(None, produced), False, sel, "t")
    # Entire-only Level-1 outputs cannot serve a split request of the same family.
    with pytest.raises(StaleOutputError):
        check_level2_inputs(provenance_attrs(None, ML_OUT), False,
                            diameter_selection_record(8, ml_outputs=SPLIT_OUT), "t")


def test_mixed_effective_diameter_and_resolver():
    ds = _level1()
    ds["D_s_ml"] = ("particle", np.float32([250, np.nan, 900]))
    ds["ml_status_ml"] = ("particle", np.uint8([0, S.STATUS_UNSUPPORTED_POPULATION, 0]))
    eff, src = selected_ml_diameter(ds, "ml", "D_s", 2.0)
    np.testing.assert_array_equal(eff, np.float32([250, 400, 600]))
    assert src.tolist() == [S.SOURCE_ML, S.SOURCE_FALLBACK_UNAVAILABLE, S.SOURCE_FALLBACK_BELOW_MIN_N_S]
    da = resolve_particle_diameter_um(ds, 11, "D_s", 2.0)
    assert da.attrs["source_variable"] == "D_s_ml"
    np.testing.assert_array_equal(da.values, eff)
    with pytest.raises(MLConfigurationError, match="ml_entire_family"):
        selected_ml_diameter(_level1(), "ml")


def test_split_config_validation():
    from configparser import ConfigParser
    ok = MLSizingConfig(families=("knn", "hgb"), bundle_path="/b", model_probe="2DS",
                        entire_family="knn", edge_family="hgb")
    assert ok.population_mode == "split" and ok.mixed_families == {"entire_in": "knn", "edge": "hgb"}
    assert ok.attrs_for_dataset()["ml_sizing_population_mode"] == "split"
    assert ok.attrs_for_dataset()["ml_sizing_edge_family"] == "hgb"
    assert MLSizingConfig().population_mode == "split" and not MLSizingConfig().enabled
    for kw in (dict(population_mode="both"),
               dict(entire_family="knn"),                                      # only one set
               dict(entire_family="knn", edge_family="rf"),                    # rf not enabled
               dict(entire_family="knn", edge_family="hgb", population_mode="entire_only")):
        with pytest.raises(MLConfigurationError):
            MLSizingConfig(**{**dict(families=("knn", "hgb"), bundle_path="/b"), **kw})
    with pytest.raises(MLConfigurationError):                                  # family without ML
        MLSizingConfig(entire_family="knn", edge_family="knn")

    def cfg(choice, ml):
        return ProbeProcessingConfig(ImageProcessingConfig(), SizeDistributionConfig(diameter_choice=choice),
                                     ConfigProvenance(None, "t"), ml)
    cfg(11, ok)
    with pytest.raises(MLConfigurationError):
        cfg(11, replace(ok, entire_family=None, edge_family=None))
    with pytest.raises(MLConfigurationError):
        cfg(11, MLSizingConfig(families=("knn",), bundle_path="/b", model_probe="2DS",
                               population_mode="entire_only"))
    with pytest.raises(MLConfigurationError):
        cfg(11, replace(ok, model_probe=None))
    parser = ConfigParser()
    parser.read_string("[ml_sizing]\nml_families = KNN, hgb\nml_bundle_path = /b\n"
                       "ml_population_mode = Entire_Only\n")
    assert MLSizingConfig.from_parser(parser).population_mode == "entire_only"
    parser.read_string("[ml_sizing]\nml_population_mode = split\nml_entire_family = KNN\n"
                       "ml_edge_family = hgb\n")
    assert MLSizingConfig.from_parser(parser).mixed_families == {"entire_in": "knn", "edge": "hgb"}
