from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from cops.ml.classification.bundle import MANIFEST_NAME, load_classification_manifest
from cops.ml.classification.inference import ProbeMLClassifier
from cops.ml.classification.knn import PortableWeightedKNNClassifier
from cops.ml.errors import BundleIntegrityError, FeatureSchemaError
from cops.ml.schema import POPULATION_SCHEMA
from ml_classification_test_support import make_classification_test_bundle


def _raw_reference(X_train, y, weight, X_query, k, mode):
    out = []
    for q in X_query:
        d = np.sqrt(((X_train - q) ** 2).sum(axis=1))
        threshold = np.partition(d, k - 1)[k - 1]
        use = d <= threshold
        if mode == "distance":
            zero = d == 0
            use = zero if zero.any() else use
            vote_weight = weight[use] if zero.any() else weight[use] / d[use]
        else:
            vote_weight = weight[use]
        votes = np.bincount(y[use], weights=vote_weight, minlength=3)
        out.append(votes / votes.sum())
    return np.asarray(out)


@pytest.mark.parametrize("mode", ["uniform", "distance"])
def test_portable_knn_matches_weighted_raw_rows_ties_duplicates_and_zero(mode):
    # Four equidistant boundary points, a duplicated exact point, unequal sample weights,
    # and a duplicated query exercise every semantic that compression must retain.
    X = np.array([[0., 0.], [0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    y = np.array([0, 2, 0, 1, 2, 1], dtype=np.int64)
    w = np.array([1., 3., 2., 4., 5., 6.])
    unique, inverse, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse * 3 + y, weights=w,
                       minlength=len(unique) * 3).reshape(len(unique), 3)
    model = PortableWeightedKNNClassifier(
        unique, counts, sums, np.zeros(2), np.ones(2), np.arange(3),
        n_neighbors=3, weights=mode, chunk_size=1, deduplicate_queries=True)
    query = np.array([[0., 0.], [0.2, 0.2], [0.2, 0.2]])
    np.testing.assert_allclose(model.predict_proba(query),
                               _raw_reference(X, y, w, query, 3, mode), rtol=1e-14, atol=1e-14)


def test_bundle_loads_without_source_study_and_predicts_both_populations(tmp_path):
    bundle = make_classification_test_bundle(tmp_path / "bundle")
    before = set(sys.modules)
    manifest = load_classification_manifest(bundle)
    classifier = ProbeMLClassifier(manifest, "2DS", ("knn", "rf", "hgb"))
    assert "jpsc" not in set(sys.modules) - before
    for population, expected in (("entire_in", [0.8, 0.1, 0.1]),
                                 ("edge", [0.1, 0.4, 0.5])):
        n_features = len(POPULATION_SCHEMA[population][1])
        result = classifier.predict_proba(np.zeros((3, n_features)), population)
        assert set(result) == {"knn", "rf", "hgb"}
        for values in result.values():
            assert values.shape == (3, 3)
            np.testing.assert_allclose(values, np.tile(expected, (3, 1)))


def test_manifest_rejects_missing_inventory_path_escape_and_schema_change(tmp_path):
    bundle = make_classification_test_bundle(tmp_path / "bundle")
    path = bundle / MANIFEST_NAME
    original = json.loads(path.read_text())
    mutations = (
        lambda d: d["models"].pop("edge/knn_2DS"),
        lambda d: d["models"]["edge/knn_2DS"].update(file="../escape.npz"),
        lambda d: d["feature_schemas"]["edge"]["names"].reverse(),
    )
    errors = (BundleIntegrityError, BundleIntegrityError, FeatureSchemaError)
    for mutate, error in zip(mutations, errors):
        data = json.loads(json.dumps(original))
        mutate(data)
        path.write_text(json.dumps(data))
        with pytest.raises(error):
            load_classification_manifest(bundle)
    path.write_text(json.dumps(original))


def test_requested_models_verify_both_populations_and_runtime(tmp_path):
    bundle = make_classification_test_bundle(tmp_path / "bundle")
    manifest = load_classification_manifest(bundle)
    with open(manifest.model("knn", "2DS", "edge").path, "ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(BundleIntegrityError, match="checksum"):
        ProbeMLClassifier(manifest, "2DS", ("knn",))

    bundle2 = make_classification_test_bundle(tmp_path / "runtime")
    path = bundle2 / MANIFEST_NAME
    data = json.loads(path.read_text())
    data["runtime"]["required"]["sklearn"] = "0.0"
    path.write_text(json.dumps(data))
    with pytest.raises(BundleIntegrityError, match="1.8.0"):
        ProbeMLClassifier(load_classification_manifest(bundle2), "2DS", ("rf",))


def test_model_feature_count_and_class_order_are_enforced(tmp_path):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    from sklearn.dummy import DummyClassifier

    bundle = make_classification_test_bundle(tmp_path / "bundle")
    manifest = load_classification_manifest(bundle)
    entry = manifest.model("rf", "2DS", "edge")
    bad = DummyClassifier(strategy="prior").fit(np.zeros((4, 54)), np.array([0, 1, 1, 0]))
    joblib.dump(bad, entry.path)
    data = json.loads((bundle / MANIFEST_NAME).read_text())
    import hashlib
    data["models"][entry.name]["sha256"] = hashlib.sha256(entry.path.read_bytes()).hexdigest()
    (bundle / MANIFEST_NAME).write_text(json.dumps(data))
    with pytest.raises(BundleIntegrityError, match="classes"):
        ProbeMLClassifier(load_classification_manifest(bundle), "2DS", ("rf",))

