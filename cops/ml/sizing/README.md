# cops.ml.sizing

## Overview

Optional ML size correction of the COPS diameter `D_s`, configured by the
`[ml_sizing]` INI section (read as `cfg.ml.*`). The package reads a sizing
bundle (`bundle_manifest.json`), which is either v1 (entire-in only) or v2
(split into `entire_in` and `edge` populations). For each particle and each
model family (`knn`, `rf`, `hgb`), it predicts `y_hat = log(D_true / D_s)` and
reconstructs the diameter as `D_s * exp(y_hat)`.

Level-1 stores `D_s_<family>`. With `diameter_choice` 8-11 the selected ML
diameter (`D_selected`, with a fallback to `D_s`) drives the bulk/QC
calculations and the Level-2 PSDs. `selection.py` records that choice as
provenance signatures and refuses to reuse stale outputs.

Predictors, eligibility, population routing, instrument routing, checksums and
thread limits come from the shared parent modules. See
[`../README.md`](../README.md).

## Interface

The package `__init__.py` has a module docstring only and exports nothing
[__init__.py]. Import the submodules directly.

**INI keys** (`[ml_sizing]`) [../../config.py:MLSizingConfig.from_parser]:

| Key | Fallback | Effect |
| --- | --- | --- |
| `ml_families` | empty | Comma- or semicolon-separated families; empty disables sizing |
| `ml_bundle_path` | unset | Bundle directory; falls back to `COPS_ML_SIZING_BUNDLE` |
| `ml_model_probe` | unset | Must match the routed probe; required for `diameter_choice` 8-11 |
| `ml_population_mode` | `split` | `split` needs a v2 bundle; `entire_only` is the legacy mode |
| `ml_entire_family`, `ml_edge_family` | unset | Define `D_s_ml` for choice 11; set both or neither, split mode only |
| `ml_fallback` | `D_s` | Per-particle fallback; `D_s` is the only allowed value |
| `ml_min_n_s` | 0.0 | `N_s` cutoff in pixels for active sizing; 0 disables it |
| `ml_n_threads` | 1 | Thread limit; does not change results |
| `ml_batch_size` | 20000 | Particles per batch; does not change results |

**Bundle** (`bundle.py`):

- Constants:
  - `MANIFEST_NAME = "bundle_manifest.json"`
  - `BUNDLE_FORMAT = "cops-ml-size-bundle"`
  - `BUNDLE_FORMAT_VERSION = 1` (entire-in only)
  - `SPLIT_BUNDLE_FORMAT_VERSION = 2` (entire_in plus edge)
  - `SUPPORTED_FORMAT_VERSIONS = (1, 2)`
  - `KNN_FORMAT = "weighted_knn_npz_v1"`
  - `JOBLIB_FORMAT = "sklearn_joblib"`

  [bundle.py:MANIFEST_NAME, bundle.py:SUPPORTED_FORMAT_VERSIONS, bundle.py:KNN_FORMAT]
- `ModelEntry(name, family, probe, path, sha256, format, params, record, population="entire_in")` [bundle.py:ModelEntry]
- `model_key(family, probe, population, version)` returns `"<family>_<probe>"`
  for v1 and `"<population>/<family>_<probe>"` for v2 [bundle.py:model_key]
- `BundleManifest(root, data, manifest_sha256)` [bundle.py:BundleManifest]:
  - properties: `.name`, `.instruments`, `.version`, `.populations`
  - methods: `.model(family, probe, population="entire_in")`,
    `.support(probe, population="entire_in")`, `.require_population_mode(mode)`
- `load_bundle_manifest(bundle_path) -> BundleManifest`: validates the manifest
  without opening any model [bundle.py:load_bundle_manifest]
- `check_runtime(manifest, family)` [bundle.py:check_runtime]
- `load_model(entry, manifest, n_threads=1)` [bundle.py:load_model]

**kNN runtime** (`knn.py`):

- `WeightedKNNRegressor(X_scaled, y, w, scaler_mean, scaler_scale, n_neighbors, weights, n_jobs=1)`
  provides `.n_features`, `.transform(X)` and `.predict(X)` [knn.py:WeightedKNNRegressor]
- Constants `CANDIDATE_MARGIN = 8`, `TIE_TOL = 1e-4` and `QUERY_BLOCK = 2000`
  [knn.py:CANDIDATE_MARGIN, knn.py:TIE_TOL, knn.py:QUERY_BLOCK]

**Inference** (`inference.py`):

- `DEFAULT_BATCH_SIZE = 20000` [inference.py:DEFAULT_BATCH_SIZE]
- `ProbeMLSizer(manifest, probe, families, n_threads=1, population_mode=DEFAULT_POPULATION_MODE)`:
  its `.predict_log_correction(X, population="entire_in")` returns
  `{family: y_hat}` [inference.py:ProbeMLSizer]
- `ParticlePredictions(y_hat, diameter_um, status, support_flag, population)`
  [inference.py:ParticlePredictions]
- Prediction functions:
  - `new_particle_predictions(sizer, n)` [inference.py:new_particle_predictions]
  - `predict_particle_batch(sizer, out, batch)` [inference.py:predict_particle_batch]
  - `finalize_particle_predictions(sizer, out, stored)` [inference.py:finalize_particle_predictions]
  - `predict_particles(sizer, level1, image2d, image_len, particle_mask=0, batch_size=DEFAULT_BATCH_SIZE)` [inference.py:predict_particles]
- `mixed_predictions(pred, entire_family, edge_family) -> (y_hat, diameter_um, status)`
  [inference.py:mixed_predictions]
- `support_flags(n_s, manifest, probe, population="entire_in") -> uint8`
  [inference.py:support_flags]

**Selection and provenance** (`selection.py`):

- Dataset attributes:
  - `diameter_selection` and `diameter_selection_signature` (`SELECTION_ATTR`, `SELECTION_SIGNATURE_ATTR`) [selection.py:SELECTION_ATTR]
  - `ml_sizing_outputs` and `ml_sizing_outputs_signature` (`ML_OUTPUTS_ATTR`, `ML_OUTPUTS_SIGNATURE_ATTR`) [selection.py:ML_OUTPUTS_ATTR]
  - `selected_diameter_selection` and `selected_diameter_selection_signature` (`SELECTED_DIAMETER_ATTR`, `SELECTED_DIAMETER_SIGNATURE_ATTR`) [selection.py:SELECTED_DIAMETER_ATTR]
- `ml_selection_key(diameter_choice)` returns `"knn"`, `"rf"` or `"hgb"` for
  choices 8, 9 and 10, and `"ml"` (`MIXED_KEY`) for choice 11. The mapping comes
  from `ML_DIAMETER_FAMILIES` and `ML_MIXED_DIAMETER_CHOICE` in
  `cops/constants.py`
  [selection.py:ml_selection_key]
- `selected_ml_diameter(ds, family, fallback="D_s", min_n_s=0.0) -> (float32 diameter, uint8 source)`
  [selection.py:selected_ml_diameter]
- `resolve_particle_diameter_um(ds, diameter_choice, fallback="D_s", min_n_s=0.0) -> xr.DataArray`
  [selection.py:resolve_particle_diameter_um]
- Record builders:
  - `ml_outputs_record(manifest, probe, families, particle_mask, population_mode="entire_only", mixed_families=None)` [selection.py:ml_outputs_record]
  - `diameter_selection_record(diameter_choice, fallback="D_s", min_n_s=0.0, ml_outputs=None)` [selection.py:diameter_selection_record]
  - `bulk_selection_record(ds, ...)` [selection.py:bulk_selection_record]
  - `selected_diameter_record(...)` [selection.py:selected_diameter_record]
- Attribute builders: `selected_diameter_attrs(record)` and
  `provenance_attrs(selection, ml_outputs)` [selection.py:selected_diameter_attrs, selection.py:provenance_attrs]
- `has_ml_provenance(attrs)` [selection.py:has_ml_provenance]
- Reuse guards: `check_persisted_selected_diameter`, `check_cached_bulk`,
  `check_existing_level1`, `check_level2_inputs` and `check_existing_level2`
  [selection.py:check_persisted_selected_diameter, selection.py:check_cached_bulk, selection.py:check_existing_level1, selection.py:check_level2_inputs, selection.py:check_existing_level2]

**Pipeline hook** (`pipeline.py`):

- `resolve_ml_sizing_context(cfg, instrument) -> (manifest, probe)` [pipeline.py:resolve_ml_sizing_context]
- `preflight_ml_sizing(cfg, instrument)`, called by
  `cops/analysis.py`
  [pipeline.py:preflight_ml_sizing]
- `requested_ml_sizing_records(cfg, instrument, level) -> (diameter_selection, ml_outputs, selected_diameter)`
  [pipeline.py:requested_ml_sizing_records]
- `check_level1_ml_sizing_output_target(ds_out)` [pipeline.py:check_level1_ml_sizing_output_target]
- `add_level1_ml_sizing_outputs(ds_out, ds_images, cfg, instrument, *, predictions=None) -> xr.Dataset`
  [pipeline.py:add_level1_ml_sizing_outputs]

**Export CLI**:

- `python -m cops.ml.sizing.export --study-dir DIR [--edge-study-dir DIR] --out DIR [--bundle-name NAME]`
  [export.py:main]
- `export(study_dir, out, bundle_name, edge_study_dir=None) -> Path` writes a v1
  bundle, or a v2 split bundle when `edge_study_dir` is given
  [export.py:export, export.py:_export_split]

**Subdirectories**: None

## Invariants

**Manifest validation** (failures raise `BundleIntegrityError` unless noted)

- Required manifest keys: `bundle_format`, `bundle_format_version`,
  `bundle_name`, `target`, `runtime`, `instruments` and `models`.
  `bundle_format` must equal `"cops-ml-size-bundle"` and the version must be 1
  or 2 [bundle.py:_REQUIRED_KEYS, bundle.py:load_bundle_manifest]
- `target.prediction == "log(D_truth / D_s)"` and
  `target.reconstruction == "D_s * exp(y_hat)"` [bundle.py:load_bundle_manifest]
- Feature schemas: the id, ordered names and digest must match
  `POPULATION_SCHEMA[population]` and `feature_schema_digest(population)`,
  otherwise `FeatureSchemaError` [bundle.py:_check_schema]
- A v2 bundle must have `populations == POPULATIONS`, support data for each
  instrument, and every family x instrument x population model. Extra model entries
  pass this check, and v1 inventories are not checked for completeness
  [bundle.py:load_bundle_manifest]
- A v1 bundle must have `feature_schema`. Every instrument must list non-empty
  `channels`, and each model entry must agree with its key and name a known
  instrument. `format` is checked only when a model is loaded
  [bundle.py:load_bundle_manifest, bundle.py:load_model]

**Population mode**

- `require_population_mode("split")` requires a v2 bundle. Otherwise it raises
  `MLConfigurationError` and never switches mode automatically
  [bundle.py:BundleManifest.require_population_mode]

**Model loading**

- scikit-learn must be importable. RF and HGB models require the exact
  scikit-learn version given in `runtime.required.sklearn`
  (`MLDependencyError`) [bundle.py:check_runtime]
- The model file's SHA-256 is verified before the file is opened. The `.npz`
  files are loaded with `allow_pickle=False`. Feature counts must match the
  population schema (47 features for entire_in, 55 for edge) and the kNN
  `params` must equal the manifest `params` [bundle.py:load_model]

**kNN runtime**

- The kNN collapses duplicate scaled rows. It includes ties: every point at a
  distance no greater than the distance at which the cumulative training count
  reaches k is a neighbor. With `distance` weights, zero-distance points are used
  alone. Category weights affect only the target average, not which neighbors
  are selected
  [knn.py:WeightedKNNRegressor._neighbors_block, knn.py:WeightedKNNRegressor._average]

**Prediction**

- Only rows with `status == STATUS_PREDICTED` are predicted. A non-finite
  `y_hat`, or a float32 `D_s*exp(y_hat)` that is non-finite or <= 0, gets
  `STATUS_NONFINITE_PREDICTION` and NaN. Predictions are not clipped
  [inference.py:predict_particle_batch, inference.py:finalize_particle_predictions]
- Support flags never change predictions. Rows that belong to no population get
  flag 0 [inference.py:support_flags, inference.py:finalize_particle_predictions]
- `mixed_predictions` requires split-mode predictions [inference.py:mixed_predictions]
- The particle count from `image_len` must equal the Level-1 count
  (`MLConfigurationError`) [inference.py:predict_particles]

**Level-1 hook**

- Level-1 ML sizing must run before bulk/QC. A target that already holds
  `particle_mass`, `area_ratio`, `particle_phase` or
  `diameter_selection_signature` raises `MLConfigurationError`
  [pipeline.py:check_level1_ml_sizing_output_target]
- Core images must be binary 0/1. The guard only rejects values outside
  [0, 1] (`FeatureSchemaError`); values such as 0.5 or NaN pass it, so the
  binary requirement is a precondition on the input, not something the guard
  fully checks [pipeline.py:add_level1_ml_sizing_outputs]
- Preflight checks the runtime and checksum of every requested family in every
  active population [pipeline.py:preflight_ml_sizing]

**Selected diameter and selection records**

- The selected diameter uses the ML value only where the status is
  `STATUS_PREDICTED`, the value is finite and > 0, and `N_s >= min_n_s`.
  Everywhere else it falls back to `D_s` and records the reason in a `SOURCE_*`
  code. The only allowed fallback is `"D_s"` (`FALLBACK_POLICIES`)
  [selection.py:selected_ml_diameter]
- `diameter_selection_record` raises `MLConfigurationError` when ML choices 8-10
  are used without matching `ml_outputs`, or when choice 11 is used without
  split `ml_outputs` that carry `mixed_families`
  [selection.py:diameter_selection_record]

**Reuse guards**

- Each reuse guard compares stored signatures with the requested record and raises
  `StaleOutputError` on a mismatch:
  - `check_persisted_selected_diameter`: selected diameter, when one is stored
  - `check_cached_bulk`: selection
  - `check_existing_level1`: selection, ML outputs and selected diameter
  - `check_existing_level2`: selection and ML outputs
  - `check_level2_inputs`: selected diameter, ML outputs for ML choices, and
    selection when Level-1 holds bulk fields

  `check_existing_level1` and `check_existing_level2` return without comparing when
  neither the group nor the request involves ML. Unsigned legacy bulk output is
  refused for ML choices and accepted for choices 1-7
  [selection.py:check_persisted_selected_diameter, selection.py:check_cached_bulk, selection.py:check_existing_level1, selection.py:check_level2_inputs, selection.py:check_existing_level2, selection.py:_check_persisted_selected_diameter]

**Export**

- The export refuses a non-empty output directory. It requires exactly the
  `FAMILIES x PROBES` models, with `PROBES = ("2DS", "HVPS", "CIP", "PIP")`, checks
  each artefact's SHA-256 before and after the copy, and requires one shared fit
  runtime. In split mode it also checks the recipe-source hashes and that both
  studies have the same instrument headers. It re-validates the written manifest
  with `load_bundle_manifest`. Its own checks raise `SystemExit`, and the
  re-validation raises `BundleIntegrityError` or `FeatureSchemaError`. Models are
  copied as they are read, so a failed export can leave partial output
  [export.py:PROBES, export.py:export, export.py:_read_population, export.py:_export_split]
- Each per-model record must equal the study's `model_manifest.json`. `--bundle-name`
  defaults to `jeju_gmd_tabular_v1`, or `jeju_split_tabular_v2` with
  `--edge-study-dir` [export.py:_read_population, export.py:main]
- `EXTRA_CHANNELS` lets the 2DS models, trained and evaluated on 2DS-V only, run on
  2DS-H. The manifest records this as a user decision of 2026-10-16, not as held-out
  evidence. Classification bundles accept the training channel only
  [export.py:EXTRA_CHANNELS, export.py:_instrument_headers]
- Support regimes come from held-out rows over `N_S_BINS`
  (0, 2, 5, 10, 25, 50, ∞ pixels) and `CATEGORIES` (`drops`, `columns`, `ice`). The
  first bin is `untested_tiny_n_s`. Any other bin with fewer than `MIN_TEST_GROUPS`
  (10) distinct mask groups in some category is `low_support_n_s`
  [export.py:N_S_BINS, export.py:CATEGORIES, export.py:MIN_TEST_GROUPS, export.py:_regimes]
- Export needs pandas with a parquet engine such as pyarrow, plus netCDF4. No
  `pyproject.toml` extra installs a parquet engine, and inference does not need one
  [export.py:_support_tables, export.py:_instrument_headers]

## Side Effects

- Reads and hashes `<bundle>/bundle_manifest.json`. Loads models with
  `np.load` (kNN) or `joblib.load` (RF/HGB, which unpickles them) after checksum
  verification. Sets `n_jobs` to `n_threads`
  [bundle.py:load_bundle_manifest, bundle.py:load_model]
- Fits a brute-force sklearn `NearestNeighbors` on the collapsed reference set
  when it is constructed [knn.py:WeightedKNNRegressor.__init__]
- Runs inside `thread_limit(n_threads)` and logs the loaded models at INFO level
  [inference.py:ProbeMLSizer]. For ML choices 8-11, the Level-1 hook also logs
  "Active ML sizing with …" at INFO level [pipeline.py:add_level1_ml_sizing_outputs]
- Mutates `ds_out` in place.
  - Variables: `D_s_<f>`, `ml_y_hat_<f>`, `ml_status_<f>`, `ml_support_flag`;
    in split mode also `ml_population`; when `cfg.ml.mixed_families` is set also
    `D_s_ml`, `ml_y_hat_ml` and `ml_status_ml`; for ML choices 8-11 also
    `D_selected` and `D_selected_source`.
  - Attributes: `ml_sizing_*` count, checksum and bundle-identity attributes,
    the diagnostic-interval attributes `ml_sizing_diagnostic_halfwidth_log_*` and
    `ml_sizing_diagnostic_interval_note`, `ml_sizing_training_data_note`,
    `selected_diameter_source_counts`, the provenance attributes, and
    `cfg.ml.attrs_for_dataset()`.

  Returns `ds_out` unchanged when ML sizing is disabled
  [pipeline.py:add_level1_ml_sizing_outputs]
- `selection.py` performs no file I/O and does not mutate datasets
  [selection.py:selected_ml_diameter, selection.py:provenance_attrs]
- The export CLI reads the study's JSON, parquet, `.npz` and SPIF Level-1
  NetCDF headers. It creates `models/` and `provenance/` with `shutil.copy2`,
  writes `bundle_manifest.json`, and prints the written path and its SHA-256
  [export.py:_read_population, export.py:_instrument_headers, export.py:_support_tables, export.py:main]
- This package reads no environment variables. The bundle path comes from
  `cfg.ml.bundle_path` [pipeline.py:resolve_ml_sizing_context], which
  `cops/config.py` fills from `COPS_ML_SIZING_BUNDLE` when `ml_bundle_path` is unset
  [../../config.py:MLSizingConfig.from_parser]

## Verification

- Environment: the `ml` extra and Python ≥ 3.11 (scikit-learn `1.8.0`); see the test-environment table in [`../../README.md`](../../README.md#system-verification). Run with `-rs`, since skipped ML tests verify nothing.
- Run: `pytest`
- Targeted, from the repository root:
  `pytest tests/test_ml_runtime.py tests/test_ml_selection.py tests/test_ml_pipeline.py tests/test_ml_shared_features.py`
