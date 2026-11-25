"""Configuration and stored-field schema for optional ML classification."""

from configparser import ConfigParser
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from cops.config import (
    ConfigProvenance,
    ImageProcessingConfig,
    MLClassificationConfig,
    MLSizingConfig,
    ProbeProcessingConfig,
    SizeDistributionConfig,
)
from cops.ml.classification import schema as C
from cops.ml import schema as S
from cops.ml.errors import MLConfigurationError
from cops.variables import DIM_PARTICLE, LEVEL_1_VARIABLES


PROVENANCE = ConfigProvenance(None, "test")


def test_classification_defaults_are_disabled_and_frozen():
    cfg = MLClassificationConfig()
    assert cfg.families == ()
    assert cfg.bundle_path is None
    assert cfg.model_probe is None
    assert cfg.n_threads == 1
    assert cfg.batch_size == 20000
    assert not cfg.enabled
    assert cfg.attrs_for_dataset() == {}
    with pytest.raises(FrozenInstanceError):
        cfg.batch_size = 2

    aggregate = ProbeProcessingConfig(
        ImageProcessingConfig(), SizeDistributionConfig(), PROVENANCE
    )
    assert aggregate.classification == cfg


def test_classification_parser_and_identity_attributes(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    parser = ConfigParser()
    parser.read_string(
        "[ml_classification]\n"
        "ml_families = KNN; rf, hgb\n"
        "ml_bundle_path = ~/classification-bundle\n"
        "ml_model_probe = 2DS\n"
        "ml_n_threads = 3\n"
        "ml_batch_size = 4096\n"
    )
    cfg = MLClassificationConfig.from_parser(parser)
    assert cfg.families == ("knn", "rf", "hgb")
    assert cfg.bundle_path == str(tmp_path / "classification-bundle")
    assert cfg.model_probe == "2DS"
    assert cfg.n_threads == 3
    assert cfg.batch_size == 4096
    assert cfg.attrs_for_dataset() == {
        "ml_classification_families": "knn,rf,hgb",
        "ml_classification_bundle_path": str(tmp_path / "classification-bundle"),
        "ml_classification_model_probe": "2DS",
    }


def test_classification_rejects_unprefixed_keys():
    parser = ConfigParser()
    parser.read_string("[ml_classification]\nfamilies = hgb\nml_bundle_path = /b\nbatch_size = 8\n")
    with pytest.raises(MLConfigurationError,
                       match="families -> ml_families, batch_size -> ml_batch_size"):
        MLClassificationConfig.from_parser(parser)


def test_classification_bundle_environment_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("COPS_ML_CLASSIFICATION_BUNDLE", "~/env-bundle")
    parser = ConfigParser()
    parser.read_string("[ml_classification]\nml_families = knn\n")
    cfg = MLClassificationConfig.from_parser(parser)
    assert cfg.bundle_path == str(tmp_path / "env-bundle")

    monkeypatch.delenv("COPS_ML_CLASSIFICATION_BUNDLE")
    with pytest.raises(MLConfigurationError, match="no model bundle"):
        MLClassificationConfig.from_parser(parser)


def test_sizing_bundle_environment_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("COPS_ML_BUNDLE", raising=False)
    monkeypatch.setenv("COPS_ML_SIZING_BUNDLE", "~/env-bundle")
    parser = ConfigParser()
    parser.read_string("[ml_sizing]\nml_families = knn\n")
    cfg = MLSizingConfig.from_parser(parser)
    assert cfg.bundle_path == str(tmp_path / "env-bundle")

    monkeypatch.delenv("COPS_ML_SIZING_BUNDLE")
    with pytest.raises(MLConfigurationError, match="no model bundle"):
        MLSizingConfig.from_parser(parser)


def test_sizing_rejects_legacy_bundle_environment_variable(monkeypatch):
    monkeypatch.delenv("COPS_ML_SIZING_BUNDLE", raising=False)
    monkeypatch.setenv("COPS_ML_BUNDLE", "/old-bundle")
    parser = ConfigParser()
    parser.read_string("[ml_sizing]\nml_families = knn\n")
    with pytest.raises(MLConfigurationError, match="COPS_ML_BUNDLE -> COPS_ML_SIZING_BUNDLE"):
        MLSizingConfig.from_parser(parser)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"families": ("other",), "bundle_path": "/b"},
        {"families": ("knn", "knn"), "bundle_path": "/b"},
        {"families": ("knn",), "bundle_path": "/b", "n_threads": 0},
        {"families": ("knn",), "bundle_path": "/b", "n_threads": True},
        {"families": ("knn",), "bundle_path": "/b", "batch_size": -1},
        {"families": ("knn",), "bundle_path": "/b", "batch_size": 1.5},
    ],
)
def test_classification_validation(kwargs):
    with pytest.raises(MLConfigurationError):
        MLClassificationConfig(**kwargs)


@pytest.mark.parametrize("family", C.FAMILIES)
def test_ml_phase_requires_enabled_classification_family_and_probe(family):
    image = ImageProcessingConfig(phase_method=f"ml_{family}")
    with pytest.raises(MLConfigurationError, match="families to include"):
        ProbeProcessingConfig(image, SizeDistributionConfig(), PROVENANCE)

    diagnostic = MLClassificationConfig(families=(family,), bundle_path="/b")
    with pytest.raises(MLConfigurationError, match="explicit ml_model_probe"):
        ProbeProcessingConfig(image, SizeDistributionConfig(), PROVENANCE,
                              classification=diagnostic)

    active = MLClassificationConfig(
        families=(family,), bundle_path="/b", model_probe="2DS"
    )
    cfg = ProbeProcessingConfig(
        image, SizeDistributionConfig(), PROVENANCE, classification=active
    )
    assert cfg.classification.enabled
    assert not cfg.ml.enabled


def test_classification_and_sizing_are_independent():
    sizing = MLSizingConfig(
        families=("knn",), bundle_path="/sizing", model_probe="2DS"
    )
    cfg = ProbeProcessingConfig(
        ImageProcessingConfig(),
        SizeDistributionConfig(diameter_choice=8),
        PROVENANCE,
        ml=sizing,
    )
    assert cfg.ml.enabled
    assert not cfg.classification.enabled

    parser = ConfigParser()
    parser.read_string(
        "[particle_image_processing]\nphase_method = ml_hgb\n"
        "[ml_classification]\nml_families = hgb\nml_bundle_path = /classification\n"
        "ml_model_probe = HVPS\n"
    )
    parsed = ProbeProcessingConfig.from_parser(parser)
    assert parsed.image.phase_method == "ml_hgb"
    assert parsed.classification.families == ("hgb",)
    assert not parsed.ml.enabled


def test_classification_schema_names_codes_and_metadata():
    assert C.FAMILIES is S.FAMILIES
    assert C.CLASS_NAMES == ("drops", "columns", "ice")
    assert C.CLASS_MEANINGS == "unknown drops columns ice"
    assert C.PHASE_MEANINGS == "unknown liquid ice"
    assert C.STATUS_MEANINGS == S.STATUS_MEANINGS
    assert C.POPULATION_MEANINGS == S.POPULATION_MEANINGS
    assert C.POPULATION_VARIABLE == "ml_class_population"

    for family in C.FAMILIES:
        assert C.PROBABILITY_VARIABLE[family] == {
            name: f"ml_p_{name}_{family}" for name in C.CLASS_NAMES
        }
        probability_names = tuple(C.PROBABILITY_VARIABLE[family].values()) + (
            C.ICE_PHASE_PROBABILITY_VARIABLE[family],
        )
        for name in probability_names:
            meta = LEVEL_1_VARIABLES[name]
            assert meta["dtype"] is np.float64
            assert meta["dims"] == DIM_PARTICLE
            assert "uncalibrated" in meta["attrs"]["description"].lower()

        for name, meanings in (
            (C.CLASS_VARIABLE[family], C.CLASS_MEANINGS),
            (C.PHASE_VARIABLE[family], C.PHASE_MEANINGS),
            (C.STATUS_VARIABLE[family], C.STATUS_MEANINGS),
        ):
            meta = LEVEL_1_VARIABLES[name]
            assert meta["dtype"] is np.uint8
            assert meta["attrs"]["flag_meanings"] == meanings

    population = LEVEL_1_VARIABLES[C.POPULATION_VARIABLE]
    assert population["dtype"] is np.uint8
    np.testing.assert_array_equal(
        population["attrs"]["flag_values"], np.array([0, 1, 2], dtype=np.uint8)
    )
    assert population["attrs"]["flag_meanings"] == S.POPULATION_MEANINGS
