# cops.ml.classification

## Overview

Optional ML source-category classification and derived liquid/ice phase,
configured by the `[ml_classification]` INI section (read as
`cfg.classification.*`). The package loads a classification bundle
(`classification_manifest.json`) after verifying its checksums. For each
particle and each model family (`knn`, `rf`, `hgb`), it predicts probabilities
for the synthetic source categories `drops`, `columns` and `ice`, and derives a
source class and a liquid/ice phase from them. It writes these as Level-1
variables and attributes. The probabilities are diagnostic unless
`phase_method` is `ml_knn`, `ml_rf` or `ml_hgb`, in which case the ML phase is
used for bulk products.

Predictors, eligibility, population routing, instrument routing, checksums and
thread limits come from the shared parent modules (`cops.ml.features`,
`cops.ml.schema`, `cops.ml.routing`, `cops.ml.utils`). They are documented in
[`../README.md`](../README.md). When sizing is also enabled,
`cops.ml.combined.add_level1_ml_outputs` builds the predictors once and passes
precomputed predictions into this package.

## Interface

**INI keys** (`[ml_classification]`) [../../config.py:MLClassificationConfig.from_parser]:

| Key | Fallback | Effect |
| --- | --- | --- |
| `ml_families` | empty | Comma- or semicolon-separated families; empty disables classification |
| `ml_bundle_path` | unset | Bundle directory; falls back to `COPS_ML_CLASSIFICATION_BUNDLE` |
| `ml_model_probe` | unset | Must match the routed probe; required for an ML `phase_method` |
| `ml_n_threads` | 1 | Thread limit; not part of the output identity |
| `ml_batch_size` | 20000 | Particles per batch; not part of the output identity |

**Package exports** (resolved lazily, so importing the package does not import
scikit-learn): `load_classification_manifest`, `ProbeMLClassifier`,
`predict_classification_particles` [__init__.py:_EXPORTS, __init__.py:__getattr__]

**Variable names and codes** (`schema.py`, which has no dependencies on the rest
of the package):

- `CLASS_NAMES = ("drops", "columns", "ice")` [schema.py:CLASS_NAMES]
- Per-family Level-1 variables:
  - `ml_p_{drops,columns,ice}_<family>` [schema.py:PROBABILITY_VARIABLE]
  - `ml_p_ice_phase_<family>` [schema.py:ICE_PHASE_PROBABILITY_VARIABLE]
  - `ml_source_class_<family>` [schema.py:CLASS_VARIABLE]
  - `ml_phase_<family>` [schema.py:PHASE_VARIABLE]
  - `ml_class_status_<family>` [schema.py:STATUS_VARIABLE]
  - `ml_class_population` (one variable, shared by all families) [schema.py:POPULATION_VARIABLE]
- Class codes: `CLASS_UNKNOWN=0`, `CLASS_DROPS=1`, `CLASS_COLUMNS=2`, `CLASS_ICE=3`;
  `CLASS_MEANINGS = "unknown drops columns ice"` [schema.py:CLASS_CODE]
- Phase codes: `PHASE_UNKNOWN=0`, `PHASE_LIQUID=1`, `PHASE_ICE=2`;
  `PHASE_MEANINGS = "unknown liquid ice"` [schema.py:PHASE_CODE]
- `FAMILIES` and the `STATUS_*` and `POPULATION_*` codes are re-exported
  unchanged from `cops.ml.schema` [schema.py:FAMILIES, schema.py:STATUS_PREDICTED]

**Bundle** (`bundle.py`):

- Constants:
  - `MANIFEST_NAME = "classification_manifest.json"`
  - `BUNDLE_FORMAT = "cops-ml-classification-bundle"`
  - `BUNDLE_FORMAT_VERSION = 1`
  - `KNN_FORMAT = "weighted_knn_classifier_npz_v1"`
  - `JOBLIB_FORMAT = "sklearn_joblib"`
  - `FITTED_SKLEARN = "1.8.0"`

  [bundle.py:MANIFEST_NAME, bundle.py:FITTED_SKLEARN]
- `ClassificationModelEntry`: a frozen dataclass with the fields `name`,
  `population`, `family`, `probe`, `path`, `sha256`, `format`, `params` and
  `record` [bundle.py:ClassificationModelEntry]
- `ClassificationManifest(root, data, manifest_sha256)`: provides `.name`,
  `.instruments`, and `.model(family, probe, population)`, which looks up the key
  `"<population>/<family>_<probe>"` [bundle.py:ClassificationManifest]
- `load_classification_manifest(path) -> ClassificationManifest`: validates the
  manifest structure without unpickling any model [bundle.py:load_classification_manifest]
- `verify_classification_models(manifest, probe, families)`: runs the runtime and
  checksum checks for both populations [bundle.py:verify_classification_models]
- `load_model(entry, manifest, n_threads)`: loads a portable kNN from `.npz` or
  an RF/HGB model from joblib [bundle.py:load_model]

**Runtime**:

- `PortableWeightedKNNClassifier(X_unique_scaled, unique_counts, unique_class_weight_sums, scaler_mean, scaler_scale, classes, *, n_neighbors, weights, chunk_size=128, deduplicate_queries=True)`
  provides `.n_features_in_` and `.predict_proba(X)` [knn.py:PortableWeightedKNNClassifier]
- `DEFAULT_BATCH_SIZE = 20000` [inference.py:DEFAULT_BATCH_SIZE]
- `ProbeMLClassifier(manifest, probe, families, n_threads=1)`: its
  `.predict_proba(X, population="entire_in")` returns a dict mapping each family
  to an `(m, 3)` array [inference.py:ProbeMLClassifier]
- `ClassificationPredictions` holds the per-family dicts `probabilities`,
  `source_class`, `phase` and `status`, plus a `population` array
  [inference.py:ClassificationPredictions]
- Prediction functions:
  - `new_classification_predictions(classifier, n)` [inference.py:new_classification_predictions]
  - `predict_classification_batch(classifier, out, batch)` [inference.py:predict_classification_batch]
  - `predict_classification_particles(classifier, level1, image2d, image_len, particle_mask=0, batch_size=DEFAULT_BATCH_SIZE)` [inference.py:predict_classification_particles]

**Pipeline hook and provenance** (`pipeline.py`):

- Dataset attributes:
  - `ml_classification_outputs` and `ml_classification_outputs_signature` [pipeline.py:OUTPUTS_ATTR, pipeline.py:OUTPUTS_SIGNATURE_ATTR]
  - `phase_selection` and `phase_selection_signature` [pipeline.py:PHASE_ATTR, pipeline.py:PHASE_SIGNATURE_ATTR]
- `ML_PHASE_METHODS = {"ml_knn": "knn", "ml_rf": "rf", "ml_hgb": "hgb"}` [pipeline.py:ML_PHASE_METHODS]
- Context and preflight:
  - `resolve_ml_classification_context(cfg, instrument) -> (manifest, probe)` [pipeline.py:resolve_ml_classification_context]
  - `preflight_ml_classification(cfg, instrument)`, called by
    `cops/analysis.py` before
    any output is written [pipeline.py:preflight_ml_classification]
- Level-1 hook:
  - `check_level1_ml_classification_output_target(ds)` [pipeline.py:check_level1_ml_classification_output_target]
  - `add_level1_ml_classification_outputs(ds, images, cfg, instrument, *, predictions=None)`
    [pipeline.py:add_level1_ml_classification_outputs]
- Phase records:
  - `phase_record(image, outputs)` [pipeline.py:phase_record]
  - `phase_record_from_attrs(attrs)` [pipeline.py:phase_record_from_attrs]
  - `phase_attrs(record)` [pipeline.py:phase_attrs]
  - `requested_ml_classification_records(cfg, instrument, level) -> (outputs, phase)` [pipeline.py:requested_ml_classification_records]
- Phase use and reuse guards:
  - `selected_ml_phase(ds, method) -> int8 array` [pipeline.py:selected_ml_phase]
  - `has_ml_classification_provenance(attrs)` [pipeline.py:has_ml_classification_provenance]
  - `check_existing_ml_classification(attrs, outputs, phase, where, diameter_selection=None)` [pipeline.py:check_existing_ml_classification]
  - `check_ml_classification_level2_inputs(attrs, has_cached_phase, outputs, phase, where)` [pipeline.py:check_ml_classification_level2_inputs]
  - `check_cached_phase(ds, where="dataset")` [pipeline.py:check_cached_phase]

**Export CLI**:

- `python -m cops.ml.classification.export --entire-run DIR --edge-run DIR --out DIR`
  [export.py:main]
- `export_classification_bundle(entire_run, edge_run, out) -> Path`
  [export.py:export_classification_bundle]
- `PROBES = ("2DS", "CIP", "HVPS", "PIP")` [export.py:PROBES]

**Subdirectories**: None

## Invariants

**Imports**

- The package imports lazily. Importing the package imports neither `bundle` nor
  `inference`. `pipeline.py` imports both only inside functions, and
  `bundle.load_model` imports `joblib` and `knn` only when called
  [__init__.py:__getattr__, pipeline.py:resolve_ml_classification_context, bundle.py:load_model]

**Manifest validation** (failures raise `BundleIntegrityError` unless noted)

- Required manifest keys: `bundle_format`, `bundle_format_version`,
  `bundle_name`, `task`, `classes`, `phase`, `runtime`, `feature_schemas`,
  `instruments` and `models`. A missing path, a missing file or invalid JSON
  also raises `BundleIntegrityError` [bundle.py:load_classification_manifest]
- Required values:
  - `bundle_format == "cops-ml-classification-bundle"`, `bundle_format_version == 1`
    and `task == "synthetic_source_category"`
  - `classes.names == ["drops","columns","ice"]` and `classes.labels == [0,1,2]`
  - the phase map has `liquid_classes == ["drops"]`,
    `ice_classes == ["columns","ice"]` and `tie == "liquid"`

  [bundle.py:load_classification_manifest]
- `feature_schemas` must cover exactly `POPULATIONS`. Each schema's id, ordered
  names and digest must match `POPULATION_SCHEMA` and `feature_schema_digest`,
  otherwise `FeatureSchemaError` [bundle.py:_check_feature_schema]
- The model inventory must be exactly `{population}/{family}_{probe}` for every
  population, family and instrument. kNN models use `KNN_FORMAT` and the others
  use `JOBLIB_FORMAT`, and every `sha256` is 64 characters
  [bundle.py:load_classification_manifest]
- Model paths must be relative, contain no `..`, and resolve inside the bundle
  root [bundle.py:_safe_file]
- `instruments` must be non-empty, each instrument must list non-empty `channels`,
  and each model entry's key must agree with its `population`, `family` and `probe`
  [bundle.py:load_classification_manifest]

**Model loading**

- RF and HGB models require `runtime.required.sklearn == "1.8.0"` and an exactly
  matching installed scikit-learn (`require_tree_runtime`). kNN models have no
  scikit-learn requirement [bundle.py:_check_runtime]
- The model file's SHA-256 is verified before the file is opened
  [bundle.py:verify_classification_models, bundle.py:load_model]
- Loaded models must have integer `classes_ == [0,1,2]` (otherwise
  `BundleIntegrityError`) and `n_features_in_` equal to the population schema
  length (otherwise `FeatureSchemaError`)
  [bundle.py:_validate_classes, bundle.py:load_model]
- For kNN models, the `params` JSON stored in the `.npz` must equal the manifest
  `params` [bundle.py:load_model]

**kNN runtime**

- The kNN state is validated on load: counts are greater than 0, class sums are
  finite and non-negative, the scale is greater than 0,
  `0 < n_neighbors <= sum(counts)`, and `weights` is `uniform` or `distance`
  [knn.py:PortableWeightedKNNClassifier._validate_state]
- The kNN includes ties: every reference row at a distance no greater than the
  k-th distance votes. With `distance` weights, exact-zero-distance rows vote
  alone. A row whose vote total is zero gets NaN probabilities
  [knn.py:PortableWeightedKNNClassifier._probabilities]

**Prediction**

- Only rows with `status == STATUS_PREDICTED` are predicted. A probability row
  that is non-finite, negative, or does not sum to 1 gets
  `STATUS_NONFINITE_PREDICTION` and NaN probabilities
  [inference.py:predict_classification_batch]
- Source class is `argmax(p) + 1`. Phase is liquid (1) if
  `p_drops >= p_columns + p_ice` and ice (2) otherwise, so a tie counts as
  liquid. Ineligible rows keep code 0 [inference.py:predict_classification_batch]
- The particle count from `image_len` must equal the Level-1 count, and
  `batch_size` must be greater than 0. Otherwise `MLConfigurationError` is raised
  [inference.py:predict_classification_particles]

**Level-1 hook**

- Level-1 classification must run before the bulk calculations. A dataset that
  already contains `particle_phase`, `particle_mass` or `particle_mass_liquid`
  raises `MLConfigurationError`
  [pipeline.py:check_level1_ml_classification_output_target]
- Core images must be binary 0/1. The guard only rejects values outside
  [0, 1] (`MLConfigurationError`); values such as 0.5 or NaN pass it, so the
  binary requirement is a precondition on the input, not something the guard
  fully checks [pipeline.py:add_level1_ml_classification_outputs]

**Phase records and reuse guards**

- An unknown `phase_method` raises `MLConfigurationError`. An ML phase method
  requires an outputs record whose families include the chosen family
  [pipeline.py:phase_record]
- `requested_ml_classification_records` returns no phase record at Level-1 when
  `applyLevel1BulkAndQC != 1`, because that run computes no phase
  [pipeline.py:requested_ml_classification_records]
- `selected_ml_phase` checks that `ml_classification_outputs` provenance includes
  the chosen family, that the phase and status variables exist with shape
  `(n_particle,)`, that phase is in {0,1,2}, that status is finite, and that no
  row has status 0 with phase 0. It returns the phase where status is 0 and 0
  elsewhere [pipeline.py:selected_ml_phase]
- The reuse guards return early when no ML classification is involved. Otherwise
  each raises `StaleOutputError` on a mismatch with the request:
  - `check_existing_ml_classification` compares outputs, phase and
    `diameter_selection_signature`
  - `check_ml_classification_level2_inputs` compares outputs, and phase only when
    Level-1 holds cached phase products
  - `check_cached_phase` compares phase, when cached

  Invalid JSON in a provenance attribute raises `StaleOutputError` only where it
  is parsed, in `check_cached_phase` and `selected_ml_phase`
  [pipeline.py:check_existing_ml_classification, pipeline.py:check_ml_classification_level2_inputs, pipeline.py:check_cached_phase, pipeline.py:_load]

**Export**

- The export refuses a non-directory output path or an existing non-empty output
  directory [export.py:export_classification_bundle]. It checks the run's
  `schema_version` and `population`, the uncalibrated-model record, the recorded
  scikit-learn version (`1.8.0`), the probe order `PROBES`, the feature names and
  the target/class order [export.py:_load_run].
- Re-hashed against the source run's `manifest.json`: every recorded model
  file, the `code_snapshot/` source files, `effective_config.json` and
  `data_audit.json` [export.py:_load_run, export.py:_verify_recorded_file].
  Tree models are copied byte-identically, and the copy's SHA-256 is re-checked
  [export.py:export_classification_bundle].
- Trusted, not recomputed: the `independent_verification.json` pass flags
  (input/output and runtime hash matches, row parity) are read and required to
  be true, and the recorded input/cache `source_hashes` are carried into the
  bundle provenance without re-hashing the original inputs
  [export.py:_load_run, export.py:_cache_specs]. A successful export therefore
  proves the files above are unchanged, not that the training inputs were
  re-verified.
- Each exported instrument accepts only its training channel, so 2DS-H raises
  `UnsupportedInstrumentError` here even though the sizing bundle accepts it
  [export.py:_instrument_specs, ../routing.py:route_instrument].
- The source kNN becomes numeric `.npz` state. `collapsed_exact` state is used
  directly, `brute` state is collapsed with `np.unique`, and any other algorithm raises
  `BundleIntegrityError` [export.py:_portable_knn_state].

## Side Effects

- Reads and hashes `<bundle>/classification_manifest.json` and verifies model
  file checksums with `cops.ml.utils`
  [bundle.py:load_classification_manifest, bundle.py:verify_classification_models]
- Loads model files: `.npz` with `np.load(allow_pickle=False)`, and RF/HGB with
  `joblib.load` (unpickling). Sets `model.n_jobs = n_threads` on loaded models
  [bundle.py:load_model]
- Model loading and prediction run inside `cops.ml.utils.thread_limit(n_threads)`,
  which caps BLAS/OpenMP threadpools [inference.py:ProbeMLClassifier]
- Mutates the Level-1 dataset in place. It writes the `ml_p_*`,
  `ml_p_ice_phase_*`, `ml_source_class_*`, `ml_phase_*`, `ml_class_status_*` and
  `ml_class_population` variables, and adds the attributes
  `ml_classification_outputs`, `ml_classification_outputs_signature`,
  `ml_classification_training_note` and `cfg.classification.attrs_for_dataset()`
  [pipeline.py:add_level1_ml_classification_outputs]
- The export CLI reads the source-run JSON records. It temporarily prepends
  `<run>/code_snapshot/src` to `sys.path` to unpickle the trusted source kNN,
  then writes the bundle tree (`models/`, `provenance/`, kNN `.npz` via
  `np.savez_compressed`, and `classification_manifest.json`)
  [export.py:_load_trusted_joblib, export.py:export_classification_bundle]
- No network access, and this package reads no environment variables
  [pipeline.py:resolve_ml_classification_context]. The bundle path comes from
  `cfg.classification.bundle_path`, which `cops/config.py` fills from
  `COPS_ML_CLASSIFICATION_BUNDLE` when `ml_bundle_path` is unset
  [../../config.py:MLClassificationConfig.from_parser]

## Verification

- Environment: the `ml` extra and Python ≥ 3.11 (scikit-learn `1.8.0`); see the test-environment table in [`../../README.md`](../../README.md#system-verification). Without scikit-learn, `tests/test_ml_classification_runtime.py` fails rather than skips. Run with `-rs`, since skipped ML tests verify nothing.
- Run: `pytest`
- Targeted, from the repository root:
  `pytest tests/test_ml_classification_config.py tests/test_ml_classification_pipeline.py tests/test_ml_classification_runtime.py tests/test_ml_shared_features.py`
