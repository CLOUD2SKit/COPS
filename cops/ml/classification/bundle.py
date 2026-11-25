"""Classifier bundle: manifest validation, checksum verification and model loading.

A classification bundle (e.g. ``models/classification/jeju_phase_shape_entire_in_edge_v1``) is a
directory written by :mod:`cops.ml.classification.export`::

    <bundle>/classification_manifest.json            classes, phase map, schemas, models
    <bundle>/models/<population>/<family>_<probe>.*  RF/HGB joblib or portable kNN .npz
    <bundle>/provenance/<population>/...             source-run records copied verbatim

It is separate from the sizing bundle format (:mod:`cops.ml.sizing.bundle`) but uses the
same shared 47/55-predictor schemas (:mod:`cops.ml.schema`).  Batch prediction lives in
:mod:`cops.ml.classification.inference`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors import BundleIntegrityError, FeatureSchemaError, MLConfigurationError
from ..schema import FAMILIES, POPULATION_SCHEMA, POPULATIONS, feature_schema_digest
from ..utils import require_tree_runtime, sha256_file, verify_model_file
from .schema import CLASS_NAMES

MANIFEST_NAME = "classification_manifest.json"
BUNDLE_FORMAT = "cops-ml-classification-bundle"
BUNDLE_FORMAT_VERSION = 1
KNN_FORMAT = "weighted_knn_classifier_npz_v1"
JOBLIB_FORMAT = "sklearn_joblib"
# Tree models are pickles: they must be loaded by the scikit-learn release that fitted them.
FITTED_SKLEARN = "1.8.0"


def _safe_file(root: Path, relative, label: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise BundleIntegrityError(f"{label} must be a safe relative path, got {relative!r}")
    path = root / rel
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise BundleIntegrityError(f"{label} escapes classification bundle root") from exc
    return path


@dataclass(frozen=True)
class ClassificationModelEntry:
    name: str
    population: str
    family: str
    probe: str
    path: Path
    sha256: str
    format: str
    params: dict
    record: dict


@dataclass(frozen=True)
class ClassificationManifest:
    root: Path
    data: dict
    manifest_sha256: str

    @property
    def name(self) -> str:
        return self.data["bundle_name"]

    @property
    def instruments(self) -> dict:
        return self.data["instruments"]

    def model(self, family: str, probe: str, population: str) -> ClassificationModelEntry:
        name = f"{population}/{family}_{probe}"
        record = self.data["models"].get(name)
        if record is None:
            raise BundleIntegrityError(f"classification bundle {self.name!r} has no model {name!r}")
        return ClassificationModelEntry(
            name=name, population=population, family=family, probe=probe,
            path=_safe_file(self.root, record["file"], f"model {name!r} file"),
            sha256=record["sha256"], format=record["format"],
            params=dict(record.get("params", {})), record=record)


def _check_feature_schema(population: str, record: dict) -> None:
    schema_id, names, _ = POPULATION_SCHEMA[population]
    if record.get("id") != schema_id or tuple(record.get("names", ())) != tuple(names):
        raise FeatureSchemaError(
            f"classification {population} feature schema/order differs from COPS {schema_id!r}")
    if record.get("digest") != feature_schema_digest(population):
        raise FeatureSchemaError(f"classification {population} feature-schema digest differs")


def load_classification_manifest(path) -> ClassificationManifest:
    """Load and structurally validate a manifest without unpickling models."""
    if path is None:
        raise BundleIntegrityError("no ML classification bundle configured")
    root = Path(path).expanduser()
    mpath = root / MANIFEST_NAME
    if not mpath.is_file():
        raise BundleIntegrityError(f"classification bundle manifest not found: {mpath}")
    try:
        data = json.loads(mpath.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleIntegrityError(f"cannot read classification manifest {mpath}: {exc}") from exc
    required = ("bundle_format", "bundle_format_version", "bundle_name", "task",
                "classes", "phase", "runtime", "feature_schemas", "instruments", "models")
    missing = [key for key in required if key not in data]
    if missing:
        raise BundleIntegrityError(f"classification manifest lacks keys {missing}")
    if data["bundle_format"] != BUNDLE_FORMAT or data["bundle_format_version"] != BUNDLE_FORMAT_VERSION:
        raise BundleIntegrityError(
            f"unsupported classification bundle {data['bundle_format']!r} "
            f"v{data['bundle_format_version']}")
    if data["task"] != "synthetic_source_category":
        raise BundleIntegrityError(f"unexpected classification task {data['task']!r}")
    classes = data["classes"]
    if classes.get("names") != list(CLASS_NAMES) or classes.get("labels") != [0, 1, 2]:
        raise BundleIntegrityError("classes must be labels [0,1,2] in drops/columns/ice order")
    phase = data["phase"]
    if (phase.get("liquid_classes") != ["drops"]
            or phase.get("ice_classes") != ["columns", "ice"]
            or phase.get("tie") != "liquid"):
        raise BundleIntegrityError("classification phase mapping is incompatible with COPS")
    schemas = data["feature_schemas"]
    if set(schemas) != set(POPULATIONS):
        raise BundleIntegrityError(f"classification feature_schemas must define {POPULATIONS}")
    for population in POPULATIONS:
        _check_feature_schema(population, schemas[population])
    if not isinstance(data["instruments"], dict) or not data["instruments"]:
        raise BundleIntegrityError("classification bundle must define instruments")
    for probe, spec in data["instruments"].items():
        if not isinstance(spec.get("channels"), list) or not spec["channels"]:
            raise BundleIntegrityError(f"classification instrument {probe!r} has no channels")
    expected = {f"{pop}/{fam}_{probe}" for pop in POPULATIONS for fam in FAMILIES
                for probe in data["instruments"]}
    if set(data["models"]) != expected:
        raise BundleIntegrityError(
            f"classification model inventory differs; "
            f"missing={sorted(expected - set(data['models']))}, "
            f"extra={sorted(set(data['models']) - expected)}")
    for name, record in data["models"].items():
        population, family, probe = (record.get(key) for key in ("population", "family", "probe"))
        if (name != f"{population}/{family}_{probe}" or population not in POPULATIONS
                or family not in FAMILIES or probe not in data["instruments"]):
            raise BundleIntegrityError(f"inconsistent classification model entry {name!r}")
        expected_format = KNN_FORMAT if family == "knn" else JOBLIB_FORMAT
        if record.get("format") != expected_format:
            raise BundleIntegrityError(f"classification model {name!r} must use {expected_format!r}")
        _safe_file(root, record.get("file", ""), f"model {name!r} file")
        sha = record.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            raise BundleIntegrityError(f"model {name!r} has invalid SHA-256")
    return ClassificationManifest(root=root, data=data,
                                  manifest_sha256=sha256_file(mpath))


def _check_runtime(manifest: ClassificationManifest, family: str) -> None:
    """Tree models need the pinned scikit-learn release; kNN is numpy-only."""
    if family not in ("rf", "hgb"):
        return
    required = manifest.data["runtime"].get("required", {}).get("sklearn")
    if required != FITTED_SKLEARN:
        raise BundleIntegrityError(
            f"classification tree bundle must pin fitted scikit-learn {FITTED_SKLEARN}, got {required!r}")
    require_tree_runtime(family, required)


def verify_classification_models(manifest: ClassificationManifest, probe: str, families) -> None:
    """Verify requested families for both populations before processing particles."""
    families = tuple(families)
    unknown = [family for family in families if family not in FAMILIES]
    if not families or unknown:
        raise MLConfigurationError(f"families must be a non-empty subset of {FAMILIES}, got {families}")
    if probe not in manifest.instruments:
        raise MLConfigurationError(f"classification bundle {manifest.name!r} has no instrument {probe!r}")
    for family in families:
        _check_runtime(manifest, family)
        for population in POPULATIONS:
            verify_model_file(manifest.model(family, probe, population))


def _validate_classes(model, name: str) -> None:
    classes = np.asarray(getattr(model, "classes_", None))
    if classes.dtype.kind not in "iu" or not np.array_equal(
            classes.astype(np.int64), np.array([0, 1, 2], dtype=np.int64)):
        raise BundleIntegrityError(f"{name}: classes must be integer [0, 1, 2]")


def load_model(entry: ClassificationModelEntry, manifest: ClassificationManifest,
               n_threads: int):
    """Verify, load and check one classifier (kNN from ``.npz``, RF/HGB from joblib)."""
    n_features = len(POPULATION_SCHEMA[entry.population][1])
    _check_runtime(manifest, entry.family)
    verify_model_file(entry)
    if entry.format == KNN_FORMAT:
        from .knn import PortableWeightedKNNClassifier
        try:
            with np.load(entry.path, allow_pickle=False) as z:
                params = json.loads(str(z["params"]))
                if params != entry.params:
                    raise BundleIntegrityError(f"{entry.name}: NPZ parameters differ from manifest")
                model = PortableWeightedKNNClassifier(
                    z["X_unique_scaled"], z["unique_counts"], z["unique_class_weight_sums"],
                    z["scaler_mean"], z["scaler_scale"], z["classes"],
                    n_neighbors=params["n_neighbors"], weights=params["weights"],
                    chunk_size=params.get("chunk_size", 128),
                    deduplicate_queries=params.get("deduplicate_queries", True))
        except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
            raise BundleIntegrityError(f"cannot load portable kNN {entry.name}: {exc}") from exc
    else:
        import joblib
        model = joblib.load(entry.path)
        if hasattr(model, "n_jobs"):
            model.n_jobs = int(n_threads)
    _validate_classes(model, entry.name)
    if getattr(model, "n_features_in_", None) != n_features:
        raise FeatureSchemaError(
            f"{entry.name}: expects {getattr(model, 'n_features_in_', None)} predictors, "
            f"COPS requires {n_features}")
    return model


