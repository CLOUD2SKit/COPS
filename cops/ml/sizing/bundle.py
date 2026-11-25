"""Local model bundle: manifest validation, checksum verification and model loading.

A bundle is a directory created by :mod:`cops.ml.sizing.export`::

    <bundle>/bundle_manifest.json   schema, runtime, instruments, per-model entries
    <bundle>/models/<family>_<probe>.{npz,joblib}   byte-identical frozen artefacts
    <bundle>/provenance/...          source-study records copied verbatim

Two format versions are read:

* **Version 1** (entire-in only): one feature schema, per-instrument support metadata,
  models keyed ``<family>_<probe>``.  Usable only with ``ml_population_mode =
  entire_only``.
* **Version 2** (split): a ``populations`` section with the feature schema, per-probe
  support metadata and source-study provenance of ``entire_in`` and ``edge``; models keyed
  ``<population>/<family>_<probe>`` under ``models/<population>/``.  A version-2 bundle
  must contain every family for every instrument in both populations.  It serves both
  ``split`` and ``entire_only`` (entire-in models) modes.

Its location is configured (``ml_bundle_path`` in ``[ml_sizing]`` or the
``COPS_ML_SIZING_BUNDLE`` environment variable); package code embeds no path.

Reading the manifest needs only the standard library and numpy.  Model loading imports
scikit-learn/joblib lazily.  Every model file's SHA-256 is verified against the manifest
**before** it is opened: random-forest and gradient-boosting artefacts are joblib pickles,
so only bundles from a trusted source should be configured.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors import BundleIntegrityError, FeatureSchemaError, MLConfigurationError, MLDependencyError
from ..schema import FAMILIES, POPULATION_MODES, POPULATION_SCHEMA, POPULATIONS, feature_schema_digest
from ..utils import require_tree_runtime, sha256_file, verify_model_file

logger = logging.getLogger(__name__)

MANIFEST_NAME = "bundle_manifest.json"
BUNDLE_FORMAT = "cops-ml-size-bundle"
BUNDLE_FORMAT_VERSION = 1          # entire-in only (legacy)
SPLIT_BUNDLE_FORMAT_VERSION = 2    # entire-in + edge populations
SUPPORTED_FORMAT_VERSIONS = (BUNDLE_FORMAT_VERSION, SPLIT_BUNDLE_FORMAT_VERSION)
KNN_FORMAT = "weighted_knn_npz_v1"
JOBLIB_FORMAT = "sklearn_joblib"


@dataclass(frozen=True)
class ModelEntry:
    """One bundled model as described by the manifest."""
    name: str
    family: str
    probe: str
    path: Path
    sha256: str
    format: str
    params: dict
    record: dict
    population: str = "entire_in"


def model_key(family: str, probe: str, population: str, version: int) -> str:
    """Manifest key of a model (``knn_2DS`` in v1, ``edge/knn_2DS`` in v2)."""
    if version == BUNDLE_FORMAT_VERSION:
        return f"{family}_{probe}"
    return f"{population}/{family}_{probe}"


@dataclass(frozen=True)
class BundleManifest:
    """Validated manifest of a bundle directory.

    ``manifest_sha256`` (hash of the manifest file) identifies the bundle in outputs.
    """
    root: Path
    data: dict
    manifest_sha256: str

    @property
    def name(self) -> str:
        return self.data["bundle_name"]

    @property
    def instruments(self) -> dict:
        return self.data["instruments"]

    @property
    def version(self) -> int:
        return int(self.data["bundle_format_version"])

    @property
    def populations(self) -> tuple[str, ...]:
        """Populations with models: ``("entire_in",)`` (v1) or ``("entire_in", "edge")`` (v2)."""
        return ("entire_in",) if self.version == BUNDLE_FORMAT_VERSION else POPULATIONS

    def model(self, family: str, probe: str, population: str = "entire_in") -> ModelEntry:
        if population not in self.populations:
            raise BundleIntegrityError(
                f"bundle {self.name!r} (format v{self.version}) has no {population!r} models")
        name = model_key(family, probe, population, self.version)
        entry = self.data["models"].get(name)
        if entry is None:
            raise BundleIntegrityError(f"bundle {self.name!r} has no model {name!r}")
        return ModelEntry(name=name, family=entry["family"], probe=entry["probe"],
                          path=self.root / entry["file"], sha256=entry["sha256"],
                          format=entry["format"], params=dict(entry.get("params", {})),
                          record=entry, population=population)

    def support(self, probe: str, population: str = "entire_in") -> dict:
        """Training ``N_s`` range and support regimes of one probe and population."""
        if self.version == BUNDLE_FORMAT_VERSION:
            if population != "entire_in":
                raise BundleIntegrityError(f"bundle {self.name!r} (v1) has no {population!r} support data")
            return self.instruments[probe]
        return self.data["populations"][population]["support"][probe]

    def require_population_mode(self, mode: str) -> None:
        """Refuse a bundle that cannot serve ``ml_population_mode = mode`` (never auto-switch)."""
        if mode not in POPULATION_MODES:
            raise MLConfigurationError(f"ml_population_mode must be one of {POPULATION_MODES}, got {mode!r}")
        if mode == "split" and self.version != SPLIT_BUNDLE_FORMAT_VERSION:
            raise MLConfigurationError(
                f"ml_population_mode = split (the default whenever ml_families is set and "
                f"ml_population_mode is omitted) needs a version-2 split bundle with entire-in "
                f"and center-in edge models, but bundle {self.name!r} at {self.root} is format "
                f"v{self.version} (entire-in models only). Either export a v2 bundle "
                "(python -m cops.ml.sizing.export --study-dir <jeju_probe_ml_gmd> "
                "--edge-study-dir <jeju_probe_ml_edge> --out <dir>) or set "
                "ml_population_mode = entire_only in [ml_sizing] to keep legacy entire-in-only sizing.")


_REQUIRED_KEYS = ("bundle_format", "bundle_format_version", "bundle_name", "target",
                  "runtime", "instruments", "models")


def load_bundle_manifest(bundle_path) -> BundleManifest:
    """Read and validate ``bundle_manifest.json`` (no model is opened).

    Raises
    ------
    BundleIntegrityError
        Missing directory/manifest, wrong format/version, model entries inconsistent.
    FeatureSchemaError
        The bundle's feature schema differs from :mod:`cops.ml.schema`.
    """
    if bundle_path is None:
        raise BundleIntegrityError("no ML model bundle configured (ml_bundle_path / COPS_ML_SIZING_BUNDLE)")
    root = Path(bundle_path).expanduser()
    mpath = root / MANIFEST_NAME
    if not mpath.is_file():
        raise BundleIntegrityError(f"ML model bundle manifest not found: {mpath}")
    try:
        data = json.loads(mpath.read_text())
    except json.JSONDecodeError as exc:
        raise BundleIntegrityError(f"malformed bundle manifest {mpath}: {exc}") from exc
    missing = [k for k in _REQUIRED_KEYS if k not in data]
    if missing:
        raise BundleIntegrityError(f"bundle manifest {mpath} lacks keys {missing}")
    if data["bundle_format"] != BUNDLE_FORMAT or data["bundle_format_version"] not in SUPPORTED_FORMAT_VERSIONS:
        raise BundleIntegrityError(
            f"unsupported bundle format {data['bundle_format']!r} v{data['bundle_format_version']}; "
            f"this COPS reads {BUNDLE_FORMAT!r} v{SUPPORTED_FORMAT_VERSIONS}")
    version = data["bundle_format_version"]
    if version == BUNDLE_FORMAT_VERSION:
        if "feature_schema" not in data:
            raise BundleIntegrityError(f"bundle manifest {mpath} lacks keys ['feature_schema']")
        _check_schema(data["feature_schema"], "entire_in")
    else:
        pops = data.get("populations")
        if not isinstance(pops, dict) or tuple(sorted(pops)) != tuple(sorted(POPULATIONS)):
            raise BundleIntegrityError(
                f"v2 bundle manifest {mpath} must define populations {POPULATIONS}, got "
                f"{None if not isinstance(pops, dict) else sorted(pops)}")
        for pop in POPULATIONS:
            _check_schema(pops[pop].get("feature_schema", {}), pop)
            support = pops[pop].get("support", {})
            missing_probes = [p for p in data["instruments"] if p not in support]
            if missing_probes:
                raise BundleIntegrityError(f"population {pop!r} lacks support data for {missing_probes}")
    target = data["target"]
    if target.get("prediction") != "log(D_truth / D_s)" or target.get("reconstruction") != "D_s * exp(y_hat)":
        raise BundleIntegrityError(f"unexpected bundle target convention {target}")
    for probe, spec in data["instruments"].items():
        if not isinstance(spec.get("channels"), list) or not spec["channels"]:
            raise BundleIntegrityError(f"instrument {probe!r} must list accepted 'channels'")
    for name, entry in data["models"].items():
        population = entry.get("population") if version != BUNDLE_FORMAT_VERSION else "entire_in"
        if entry.get("family") not in FAMILIES or population not in POPULATIONS \
                or name != model_key(entry["family"], entry.get("probe"), population, version):
            raise BundleIntegrityError(f"inconsistent model entry {name!r}")
        if entry.get("probe") not in data["instruments"]:
            raise BundleIntegrityError(f"model {name!r} refers to unknown instrument {entry.get('probe')!r}")
    if version == SPLIT_BUNDLE_FORMAT_VERSION:
        expected = {model_key(f, p, pop, version) for pop in POPULATIONS for f in FAMILIES
                    for p in data["instruments"]}
        missing = sorted(expected - set(data["models"]))
        if missing:
            raise BundleIntegrityError(f"incomplete v2 split bundle {mpath}: missing models {missing}")
    return BundleManifest(root=root, data=data, manifest_sha256=sha256_file(mpath))


def _check_schema(schema: dict, population: str) -> None:
    schema_id, names, _ = POPULATION_SCHEMA[population]
    if schema.get("id") != schema_id or tuple(schema.get("names", ())) != names:
        raise FeatureSchemaError(
            f"bundle {population} feature schema {schema.get('id')!r} does not match COPS "
            f"{schema_id!r} (ordered predictor names must be identical)")
    if schema.get("digest") != feature_schema_digest(population):
        raise FeatureSchemaError(f"bundle {population} feature-schema digest differs from this COPS version")


def check_runtime(manifest: BundleManifest, family: str) -> None:
    """Refuse an ML runtime that cannot reproduce the bundled model.

    * scikit-learn must be importable (all families: kNN uses its brute-force search).
    * Random-forest and gradient-boosting pickles are only guaranteed loadable and
      numerically identical with the exact scikit-learn version that wrote them, so that
      version is required.  kNN stores plain arrays; its exact recomputation makes it
      independent of the scikit-learn version.
    """
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:
        raise MLDependencyError(
            "ML size correction needs scikit-learn; install the optional extra "
            "from the COPS checkout: `python -m pip install -e '.[ml]'` (Python >= 3.11)") from exc
    if family in ("rf", "hgb"):
        require_tree_runtime(family, manifest.data["runtime"].get("required", {}).get("sklearn"))


def load_model(entry: ModelEntry, manifest: BundleManifest, n_threads: int = 1):
    """Verify and load one model; returns an object with ``predict(X) -> y_hat``.

    ``X`` is the raw float64 design matrix in the population's schema order (47 entire-in,
    55 edge predictors).  For random forests ``n_jobs`` is set to ``n_threads`` (prediction
    parallelism only).
    """
    n_features = len(POPULATION_SCHEMA[entry.population][1])
    check_runtime(manifest, entry.family)
    verify_model_file(entry)
    if entry.format == KNN_FORMAT:
        from .knn import WeightedKNNRegressor
        with np.load(entry.path, allow_pickle=False) as z:
            stored_params = json.loads(str(z["params"]))
            if stored_params != entry.params:
                raise BundleIntegrityError(
                    f"{entry.name}: params in file {stored_params} differ from manifest {entry.params}")
            model = WeightedKNNRegressor(
                z["X_scaled"], z["y"], z["w"], z["scaler_mean"], z["scaler_scale"],
                n_neighbors=stored_params["n_neighbors"], weights=stored_params["weights"],
                n_jobs=n_threads)
        if model.n_features != n_features:
            raise FeatureSchemaError(f"{entry.name}: expects {model.n_features} predictors")
        return model
    if entry.format == JOBLIB_FORMAT:
        import joblib
        # Pickle-based: preserving the fitted RF/HGB artefacts byte-for-byte requires it.
        # The checksum above ties the file to the manifest; the bundle itself must come
        # from a trusted export.
        model = joblib.load(entry.path)
        if getattr(model, "n_features_in_", None) != n_features:
            raise FeatureSchemaError(f"{entry.name}: expects {getattr(model, 'n_features_in_', None)} predictors")
        if hasattr(model, "n_jobs"):
            model.n_jobs = int(n_threads)
        return model
    raise BundleIntegrityError(f"{entry.name}: unknown model format {entry.format!r}")
