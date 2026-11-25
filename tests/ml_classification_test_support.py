"""Tiny synthetic classification bundles for runtime and pipeline tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from cops.ml.classification.bundle import (BUNDLE_FORMAT, BUNDLE_FORMAT_VERSION, JOBLIB_FORMAT,
                                           KNN_FORMAT, MANIFEST_NAME)
from cops.ml.schema import FAMILIES, POPULATION_SCHEMA, feature_schema_digest


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_classification_test_bundle(root, probes=("2DS",)) -> Path:
    """Create a complete two-population/three-family bundle.

    Every family returns a liquid-dominant distribution for ``entire_in`` and an
    ice-dominant distribution for ``edge``.  Models are intentionally tiny and depend on
    no ignored project files.
    """
    joblib = pytest.importorskip("joblib")
    sklearn = pytest.importorskip("sklearn")
    from sklearn.dummy import DummyClassifier

    root = Path(root)
    instruments_all = {
        "2DS": {"instrument_name": "2DS", "resolution_um": 10.0, "n_diodes": 128,
                "training_channel": "2DS-V", "channels": ["2DS-V"]},
        "CIP": {"instrument_name": "CIP", "resolution_um": 25.0, "n_diodes": 64,
                "training_channel": "CIP", "channels": ["CIP"]},
        "HVPS": {"instrument_name": "HVPS", "resolution_um": 150.0, "n_diodes": 128,
                 "training_channel": "HVPS", "channels": ["HVPS"]},
        "PIP": {"instrument_name": "PIP", "resolution_um": 100.0, "n_diodes": 64,
                "training_channel": "PIP", "channels": ["PIP"]},
    }
    instruments = {probe: instruments_all[probe] for probe in probes}
    models = {}
    for population, counts in (("entire_in", (8, 1, 1)), ("edge", (1, 4, 5))):
        n_features = len(POPULATION_SCHEMA[population][1])
        model_dir = root / "models" / population
        model_dir.mkdir(parents=True, exist_ok=True)
        y = np.repeat(np.arange(3, dtype=np.int64), counts)
        X = np.zeros((len(y), n_features), dtype=np.float64)
        for probe in probes:
            for family in FAMILIES:
                params = {}
                if family == "knn":
                    path = model_dir / f"knn_{probe}.npz"
                    params = {"n_neighbors": 3, "weights": "distance", "chunk_size": 4,
                              "deduplicate_queries": True}
                    np.savez_compressed(
                        path, X_unique_scaled=np.zeros((1, n_features)),
                        unique_counts=np.array([len(y)], dtype=np.int64),
                        unique_class_weight_sums=np.asarray([counts], dtype=np.float64),
                        scaler_mean=np.zeros(n_features), scaler_scale=np.ones(n_features),
                        classes=np.arange(3, dtype=np.int64),
                        params=json.dumps(params, sort_keys=True))
                    fmt = KNN_FORMAT
                else:
                    path = model_dir / f"{family}_{probe}.joblib"
                    model = DummyClassifier(strategy="prior").fit(X, y)
                    joblib.dump(model, path)
                    fmt = JOBLIB_FORMAT
                name = f"{population}/{family}_{probe}"
                models[name] = {"population": population, "family": family, "probe": probe,
                                "file": path.relative_to(root).as_posix(), "sha256": _sha(path),
                                "format": fmt, "params": params}
    manifest = {
        "bundle_format": BUNDLE_FORMAT, "bundle_format_version": BUNDLE_FORMAT_VERSION,
        "bundle_name": "synthetic_classification_test", "task": "synthetic_source_category",
        "classes": {"labels": [0, 1, 2], "names": ["drops", "columns", "ice"]},
        "phase": {"liquid_classes": ["drops"], "ice_classes": ["columns", "ice"],
                  "tie": "liquid"},
        "runtime": {"fitted_with": {"sklearn": sklearn.__version__},
                    "required": {"sklearn": "1.8.0"}},
        "feature_schemas": {population: {"id": POPULATION_SCHEMA[population][0],
                                             "names": list(POPULATION_SCHEMA[population][1]),
                                             "digest": feature_schema_digest(population)}
                            for population in ("entire_in", "edge")},
        "instruments": instruments, "models": models,
        "provenance": {"synthetic": True},
    }
    (root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return root

