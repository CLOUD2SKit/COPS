"""Combined ML inference builds each feature batch once and preserves both outputs."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("sklearn")

from cops.analysis import process_spif_image_append_level1_data as level1
from cops.ml import features
from cops.ml.classification.bundle import load_classification_manifest
from cops.ml.classification.inference import (ProbeMLClassifier,
                                              predict_classification_particles)
from cops.ml.classification.schema import (CLASS_VARIABLE, ICE_PHASE_PROBABILITY_VARIABLE,
                                           PHASE_VARIABLE, POPULATION_VARIABLE,
                                           PROBABILITY_VARIABLE, STATUS_VARIABLE)
from cops.ml.sizing.bundle import load_bundle_manifest
from cops.ml.sizing.inference import ProbeMLSizer, predict_particles
from ml_classification_test_support import make_classification_test_bundle
from ml_test_support import create_spif, make_split_test_bundle, write_config

FAMILIES = ("knn", "rf", "hgb")


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    root = tmp_path_factory.mktemp("shared_features")
    return (make_split_test_bundle(root / "sizing"),
            make_classification_test_bundle(root / "classification"))


def _config(path, sizing=None, classification=None, mode="split", batch=4, class_batch=4):
    write_config(path, bundle=sizing, mode=mode,
                 ml_extra=f"ml_batch_size = {batch}",
                 image_extra="phase_method = soda2_roundness")
    if classification:
        with Path(path).open("a") as f:
            f.write(f"\n[ml_classification]\nml_families = knn,rf,hgb\n"
                    f"ml_bundle_path = {classification}\nml_model_probe = 2DS\n"
                    f"ml_batch_size = {class_batch}\n")
    return str(path)


def _run(src, out, config):
    level1(str(src), str(out), parallel_method="serial", config_path=config)
    with xr.open_dataset(out, group="2DS-V/level-1", decode_times=False) as ds:
        return ds.load()


def _class_variables():
    names = [POPULATION_VARIABLE]
    for family in FAMILIES:
        names.extend(PROBABILITY_VARIABLE[family].values())
        names.extend([ICE_PHASE_PROBABILITY_VARIABLE[family], CLASS_VARIABLE[family],
                      PHASE_VARIABLE[family], STATUS_VARIABLE[family]])
    return names


def _count_builds(monkeypatch):
    from cops.ml import combined
    from cops.ml.classification import inference as classification
    from cops.ml.sizing import inference
    original = features.build_split_design
    calls = []

    def counted(*args, **kwargs):
        rows = np.asarray(args[5] if len(args) > 5 else kwargs["rows"])
        calls.append(rows.copy())
        return original(*args, **kwargs)

    for module in (features, inference, classification, combined):
        if getattr(module, "build_split_design", None) is original:
            monkeypatch.setattr(module, "build_split_design", counted)
    return calls


@pytest.mark.parametrize("mode", ("split", "entire_only"))
def test_combined_preserves_standalone_predictions_and_metadata(tmp_path, bundles, mode):
    sizing, classification = bundles
    src = create_spif(tmp_path / "source.nc")
    size_ds = _run(src, tmp_path / "size.nc", _config(tmp_path / "size.ini", sizing=sizing, mode=mode))
    class_ds = _run(src, tmp_path / "class.nc", _config(tmp_path / "class.ini", classification=classification))
    both = _run(src, tmp_path / "both.nc", _config(tmp_path / "both.ini", sizing, classification, mode=mode))
    for family in FAMILIES:
        for name in (f"D_s_{family}", f"ml_y_hat_{family}", f"ml_status_{family}"):
            np.testing.assert_array_equal(both[name], size_ds[name], err_msg=name)
    for name in _class_variables():
        np.testing.assert_array_equal(both[name], class_ds[name], err_msg=name)
    np.testing.assert_array_equal(both["ml_support_flag"], size_ds["ml_support_flag"])
    if mode == "split":
        np.testing.assert_array_equal(both["ml_population"], size_ds["ml_population"])
    for key in ("ml_sizing_outputs", "ml_sizing_outputs_signature"):
        assert both.attrs[key] == size_ds.attrs[key]
    for key in ("ml_classification_outputs", "ml_classification_outputs_signature", "phase_selection"):
        assert both.attrs[key] == class_ds.attrs[key]
    np.testing.assert_array_equal(both["particle_phase"], class_ds["particle_phase"])
    np.testing.assert_array_equal(both["particle_mass_liquid"], class_ds["particle_mass_liquid"])


@pytest.mark.parametrize("mode", ("split", "entire_only"))
@pytest.mark.parametrize("sizing_batch,class_batch", ((4, 4), (7, 2), (2, 7)))
def test_combined_builds_one_bounded_stream(tmp_path, bundles, monkeypatch, sizing_batch, class_batch, mode):
    sizing, classification = bundles
    src = create_spif(tmp_path / "source.nc")
    calls = _count_builds(monkeypatch)
    initializations = {"sizing": 0, "classification": 0}
    for kind, cls in (("sizing", ProbeMLSizer), ("classification", ProbeMLClassifier)):
        original = cls.__init__
        def counted_init(self, *args, _original=original, _kind=kind, **kwargs):
            initializations[_kind] += 1
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(cls, "__init__", counted_init)
    out = _run(src, tmp_path / "out.nc", _config(tmp_path / "out.ini", sizing, classification,
               batch=sizing_batch, class_batch=class_batch, mode=mode))
    assert initializations == {"sizing": 1, "classification": 1}
    n = out.sizes["particle"]
    cap = min(sizing_batch, class_batch)
    assert len(calls) == math.ceil(n / cap)
    assert all(0 < len(rows) <= cap for rows in calls)
    np.testing.assert_array_equal(np.concatenate(calls), np.arange(n))


def test_combined_legacy_retains_center_flag_semantics(tmp_path, bundles):
    from cops.ml.combined import predict_sizing_and_classification
    sizing, classification = bundles
    src = create_spif(tmp_path / "source.nc")
    ds = _run(src, tmp_path / "raw.nc", _config(tmp_path / "raw.ini"))
    center = ds["center_in"].values.astype(float)
    center[0] = 0
    center[1] = np.nan
    ds["center_in"] = ("particle", center)
    with xr.open_dataset(src, group="2DS-V/core", decode_times=False) as core:
        images = core["image"].values.reshape(-1, 128)
        lengths = core["image_len"].values.copy()
    sizer = ProbeMLSizer(load_bundle_manifest(sizing), "2DS", FAMILIES, population_mode="entire_only")
    classifier = ProbeMLClassifier(load_classification_manifest(classification), "2DS", FAMILIES)
    size_expected = predict_particles(sizer, ds, images, lengths, batch_size=3)
    class_expected = predict_classification_particles(classifier, ds, images, lengths, batch_size=3)
    sized, classified = predict_sizing_and_classification(sizer, classifier, ds, images, lengths, batch_size=3)
    for family in FAMILIES:
        assert size_expected.status[family][0] == 0
        assert class_expected.status[family][0] != 0
        np.testing.assert_array_equal(sized.diameter_um[family], size_expected.diameter_um[family])
        np.testing.assert_array_equal(sized.status[family], size_expected.status[family])
        np.testing.assert_array_equal(classified.probabilities[family], class_expected.probabilities[family])
        np.testing.assert_array_equal(classified.phase[family], class_expected.phase[family])
        np.testing.assert_array_equal(classified.status[family], class_expected.status[family])
