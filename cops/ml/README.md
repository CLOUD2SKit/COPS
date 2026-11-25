# cops.ml

## Overview

`cops.ml` is the optional machine-learning layer of COPS. It has two products:

- **ML size correction** of `D_s` ([`./sizing/README.md`](./sizing/README.md),
  configured by `cfg.ml.*`)
- **ML source-category classification and liquid/ice phase**
  ([`./classification/README.md`](./classification/README.md), configured by
  `cfg.classification.*`)

The top-level modules hold what both products share:

- `schema.py`: the frozen predictor schema and the status, population, support
  and source codes
- `errors.py`: the exception hierarchy
- `features.py`: eligibility checks and the design matrices (47 predictors for
  entire-in particles, 55 for edge particles)
- `routing.py`: exact instrument-to-bundled-probe routing
- `utils.py`: checksum, runtime-version, thread-limit, signature and Level-1
  variable helpers
- `metadata.py`: translation of legacy ML attribute names
- `combined.py`: the single Level-1 hook. When both products are enabled it
  builds the predictors once and passes them to both.

`cops/analysis.py` calls `add_level1_ml_outputs`, `preflight_ml_sizing`,
`preflight_ml_classification`, `read_ml_attribute` and
`canonical_ml_attributes`. It also uses `InstrumentIdentity`, `StaleOutputError`,
`SOURCE_MEANINGS`, and the record builders, reuse guards, and diameter and phase
selection helpers of both subpackages.

## Interface

**Subpackages**:

- [`./sizing/README.md`](./sizing/README.md): bundle `bundle_manifest.json`
  (`cops-ml-size-bundle`, v1 or v2 split), `ProbeMLSizer`,
  `add_level1_ml_sizing_outputs`, `diameter_choice` selection, and stale-output
  guards
- [`./classification/README.md`](./classification/README.md): bundle
  `classification_manifest.json` (`cops-ml-classification-bundle` v1),
  `ProbeMLClassifier`, `add_level1_ml_classification_outputs`, ML phase
  selection, and stale-output guards

**Lazy package exports** (each name resolves on first access through
`__getattr__`; any other name raises `AttributeError`) [__init__.py:_EXPORTS, __init__.py:__getattr__]:

| Name | Resolves from |
| --- | --- |
| `DIAMETER_VARIABLE`, `FAMILIES`, `FEATURE_NAMES` | `schema` |
| `InstrumentIdentity`, `route_instrument` | `routing` |
| `build_design`, `cast_stored_fields`, `describe_mask` | `features` |
| `ProbeMLSizer`, `predict_particles` | `sizing.inference` |
| `load_bundle_manifest` | `sizing.bundle` |
| `resolve_particle_diameter_um` | `sizing.selection` |
| `ProbeMLClassifier`, `predict_classification_particles` | `classification.inference` |
| `load_classification_manifest` | `classification.bundle` |

**Schema** (`schema.py`):

- `FAMILIES = ("knn", "rf", "hgb")` [schema.py:FAMILIES]
- Per-family sizing variables: `D_s_<f>`, `ml_y_hat_<f>`, `ml_status_<f>`.
  Shared sizing variable: `ml_support_flag`
  [schema.py:DIAMETER_VARIABLE, schema.py:LOG_CORRECTION_VARIABLE, schema.py:STATUS_VARIABLE, schema.py:SUPPORT_FLAG_VARIABLE]
- Mixed-family variables (diameter choice 11): `D_s_ml`, `ml_y_hat_ml`,
  `ml_status_ml` (`MIXED_DIAMETER_VARIABLE`, `MIXED_LOG_CORRECTION_VARIABLE`,
  `MIXED_STATUS_VARIABLE`) [schema.py:MIXED_DIAMETER_VARIABLE]
- Other variables: `ml_population`, `D_selected`, `D_selected_source`
  [schema.py:POPULATION_VARIABLE, schema.py:SELECTED_DIAMETER_VARIABLE, schema.py:SELECTED_SOURCE_VARIABLE]
- Entire-in predictor schema: `FEATURE_SCHEMA_ID = "jgmd-47-v1"`, where
  `FEATURE_NAMES` = 13 stored (`STORED_FEATURE_NAMES`) + 32 mask
  (`MASK_FEATURE_NAMES`) + 2 N_s-ratio (`NS_RATIO_FEATURE_NAMES`) predictors
  (`N_FEATURES = 47`) [schema.py:FEATURE_SCHEMA_ID, schema.py:FEATURE_NAMES, schema.py:N_FEATURES]
- Edge predictor schema: `EDGE_FEATURE_SCHEMA_ID = "jedge-55-v1"`, where
  `EDGE_ALL_FEATURE_NAMES` = `FEATURE_NAMES` + 8 edge predictors
  (`EDGE_FEATURE_NAMES`, `N_EDGE_FEATURES = 55`) [schema.py:EDGE_FEATURE_SCHEMA_ID, schema.py:N_EDGE_FEATURES]
- `STORED_FIELD_DTYPES` (14 Level-1 fields) and
  `SPLIT_ROUTING_FIELD_DTYPES = {"center_in": int8}`
  [schema.py:STORED_FIELD_DTYPES, schema.py:SPLIT_ROUTING_FIELD_DTYPES]
- `POPULATION_SCHEMA` maps each population to its schema id, names and dtypes
  [schema.py:POPULATION_SCHEMA]
- Population settings:
  - `POPULATION_MODES = ("entire_only", "split")`, with
    `DEFAULT_POPULATION_MODE = "split"`
  - `POPULATIONS = ("entire_in", "edge")`
  - population codes: `POPULATION_UNSUPPORTED = 0`, `POPULATION_ENTIRE_IN = 1`,
    `POPULATION_EDGE = 2`, with
    `POPULATION_MEANINGS = "unsupported entire_in center_in_edge"`

  [schema.py:POPULATION_MODES, schema.py:POPULATIONS, schema.py:POPULATION_CODE]
- Status codes (numeric values, not check order; see Invariants for the order):

  | Code | Constant | `STATUS_MEANINGS` entry |
  | --- | --- | --- |
  | 0 | `STATUS_PREDICTED` | `predicted` |
  | 1 | `STATUS_INCOMPLETE_IMAGE` | `incomplete_image` |
  | 2 | `STATUS_TOUCHING_EDGE` | `touching_edge` |
  | 3 | `STATUS_INVALID_STORED_SIZE` | `invalid_stored_size` |
  | 4 | `STATUS_EMPTY_MASK` | `empty_shadow_mask` |
  | 5 | `STATUS_NONFINITE_PREDICTOR` | `nonfinite_predictor` |
  | 6 | `STATUS_NONFINITE_PREDICTION` | `invalid_prediction` |
  | 7 | `STATUS_UNSUPPORTED_POPULATION` (split only) | `unsupported_population` |
  | 8 | `STATUS_CONTRADICTORY_FLAGS` (split only) | `contradictory_edge_flags` |

  [schema.py:STATUS_PREDICTED, schema.py:STATUS_MEANINGS]
- Support bits: `SUPPORT_BIT_UNTESTED_TINY=1`, `SUPPORT_BIT_LOW_SUPPORT=2`,
  `SUPPORT_BIT_OUTSIDE_TRAINING=4`, with
  `SUPPORT_FLAG_MEANINGS = "untested_tiny_n_s low_support_n_s outside_training_n_s_range"`
  [schema.py:SUPPORT_BIT_UNTESTED_TINY, schema.py:SUPPORT_FLAG_MASKS, schema.py:SUPPORT_FLAG_MEANINGS]
- Selected-diameter source codes: `SOURCE_ML=0`,
  `SOURCE_FALLBACK_UNAVAILABLE=1`, `SOURCE_FALLBACK_BELOW_MIN_N_S=2`. The only
  fallback policy is `FALLBACK_POLICIES = ("D_s",)`
  [schema.py:SOURCE_MEANINGS, schema.py:FALLBACK_POLICIES]
- `feature_schema_digest(population="entire_in") -> str` [schema.py:feature_schema_digest]

**Errors** (`errors.py`): all derive from `MLError(RuntimeError)`
[errors.py:MLError]:

| Class | Additional base |
| --- | --- |
| `MLConfigurationError` | `ValueError` |
| `MLDependencyError` | `ImportError` |
| `BundleIntegrityError` | none |
| `FeatureSchemaError` | `ValueError` |
| `UnsupportedInstrumentError` | `ValueError` |
| `StaleOutputError` | none |

**Features** (`features.py`):

- Stored fields and routing:
  - `ROUTING_FLAG_FIELDS = ("all_in", "ParticleTouchingEdge")` [features.py:ROUTING_FLAG_FIELDS]
  - `cast_stored_fields(level1, missing_routing_flags=False)` [features.py:cast_stored_fields]
  - `cast_routing_fields(level1, n)` [features.py:cast_routing_fields]
  - `stored_eligibility_status(stored)` [features.py:stored_eligibility_status]
  - `route_populations(stored, routing) -> (population, status)` [features.py:route_populations]
- Predictor columns:
  - `stored_feature_columns(stored)` [features.py:stored_feature_columns]
  - `ns_ratio_columns(n_s, area_px, bbox_max_px)` [features.py:ns_ratio_columns]
- Mask descriptors:
  - `crop_mask(mask)` [features.py:crop_mask]
  - `MaskDescriptor` [features.py:MaskDescriptor]
  - `describe_mask(mask)` [features.py:describe_mask]
  - `DescriptorMemo(max_entries=200_000)` [features.py:DescriptorMemo]
- Edge predictors:
  - `edge_info(mask)` [features.py:edge_info]
  - `edge_feature_values(info, n_s)` [features.py:edge_feature_values]
  - `edge_mask_consistent(info, touching_edge)` [features.py:edge_mask_consistent]
- Design batches:
  - `DesignBatch` with `X` of shape `(m, 47)` [features.py:DesignBatch]
  - `build_design(stored, image2d, slice_starts, slice_ends, rows, particle_mask=0, memo=None)` [features.py:build_design]
  - `SplitDesignBatch` with `X_entire` of shape `(m, 47)` and `X_edge` of shape `(m, 55)` [features.py:SplitDesignBatch]
  - `build_split_design(stored, routing, image2d, slice_starts, slice_ends, rows, particle_mask=0, memo=None)` [features.py:build_split_design]
  - `particle_slice_bounds(image_len) -> (starts, ends)` [features.py:particle_slice_bounds]

**Routing** (`routing.py`):

- `InstrumentIdentity(instrument_name, resolution_um, n_diodes, channel)`, with
  the constructor `.from_header(im_header, group)` [routing.py:InstrumentIdentity]
- `route_instrument(identity, manifest, requested_probe=None) -> str` accepts a
  `BundleManifest` or a `ClassificationManifest` [routing.py:route_instrument]

**Utilities** (`utils.py`):

- `sha256_file(path, chunk=1<<22)` [utils.py:sha256_file]
- `verify_model_file(entry)` [utils.py:verify_model_file]
- `require_tree_runtime(family, required)` [utils.py:require_tree_runtime]
- `thread_limit(n_threads)` [utils.py:thread_limit]
- `signature(record)` [utils.py:signature]
- `put_level1_variable(ds, name, values)` [utils.py:put_level1_variable]

**Metadata compatibility** (`metadata.py`):

- `read_ml_attribute(attrs, name, default=None)` [metadata.py:read_ml_attribute]
- `canonical_ml_attributes(attrs)` [metadata.py:canonical_ml_attributes]

**Combined hook** (`combined.py`):

- `add_level1_ml_outputs(ds, images, cfg, instrument)` [combined.py:add_level1_ml_outputs]
- `predict_sizing_and_classification(sizer, classifier, level1, image2d, image_len, particle_mask=0, batch_size=DEFAULT_BATCH_SIZE)`
  returns `(ParticlePredictions, ClassificationPredictions)`
  [combined.py:predict_sizing_and_classification]

## Invariants

**Feature schema**

- The schema digest is the SHA-256 of `json.dumps({id, names, stored_dtypes}, sort_keys=True)`.
  The edge-only `center_in` dtype is kept out of `STORED_FIELD_DTYPES` so the
  entire-in digest stays at its frozen v1 value
  [schema.py:feature_schema_digest, schema.py:SPLIT_ROUTING_FIELD_DTYPES]

**Stored-field casting**

- Every `STORED_FIELD_DTYPES` field must be present, 1-D and of equal length.
  Integer fields must round-trip exactly through their dtype, otherwise
  `FeatureSchemaError`. The exception is `missing_routing_flags=True`, used in
  split routing, where NaN in `all_in` or `ParticleTouchingEdge` becomes -1 and
  the row gets status 8. Float fields are deliberately rounded to their storage
  dtype [features.py:cast_stored_fields]
- `center_in` is required for split routing. NaN becomes -1, and a finite value
  that is not an integer raises `FeatureSchemaError` [features.py:cast_routing_fields]

**Eligibility and population routing**

- The first failing check sets the status, and the checks do not run in numeric
  code order. Only rows with status 0 carry predictions; ineligible rows stay
  all-NaN in the design matrix.
  - `entire_only`: stored `all_in != 1` (1), stored edge touch (2), invalid
    stored `N_s`/`D_s`/`area_pixels` (3), empty mask (4), mask on an end
    diode (2), non-finite predictor (5), then non-finite prediction (6)
    [features.py:stored_eligibility_status, features.py:build_design]
  - `split`: flags first, so `all_in==0, center_in==0` rows get 7 and out-of-range
    or inconsistent flags get 8 even when their stored sizes are also invalid;
    then invalid stored size (3), empty mask (4), entire-in mask on an end diode
    or edge mask inconsistent with `ParticleTouchingEdge` (8), non-finite
    predictor (5), then non-finite prediction (6). Codes 1 and 2 are not used
    [features.py:route_populations, features.py:build_split_design]
- Split routing:
  - entire_in requires `all_in==1`, `ParticleTouchingEdge==0` and `center_in==1`
  - edge requires `all_in==0`, `center_in==1` and `ParticleTouchingEdge` in {1,2}
  - `all_in==0` and `center_in==0` with an in-range `ParticleTouchingEdge` gets
    status 7
  - every other combination gets status 8, including the center-out
    `all_in==1, center_in==0`

  [features.py:route_populations]
- An edge mask must match `ParticleTouchingEdge` and satisfy the center-in rule
  `slice_extent_px > run_max`, otherwise the row gets status 8. An entire-in mask
  on an end diode also gets status 8
  [features.py:edge_mask_consistent, features.py:build_split_design]
- A routed row keeps its population when a later size, empty-mask or predictor
  check fails, but a mask contradiction resets its population to 0
  [features.py:build_split_design]

**Combined hook**

- `add_level1_ml_outputs` runs sizing and then classification separately unless
  both `cfg.ml.enabled` and `cfg.classification.enabled` are true. In the shared
  path:
  - both output-target guards run before any model is loaded or the dataset is
    changed
  - core images must be binary 0/1; the guard only rejects values outside
    [0, 1] (`FeatureSchemaError`), so 0.5 or NaN pass it
  - the batch size is `min(cfg.ml.batch_size, cfg.classification.batch_size)`

  [combined.py:add_level1_ml_outputs]
- In sizing `entire_only` mode, the shared split batch is converted back to the
  legacy entire-only design so that the results stay identical
  [combined.py:_legacy_batch_from_split]

**Routing**

- An instrument matches when all of these hold: the name matches
  case-insensitively, the resolution is within a relative tolerance of 1e-6, the
  diode count is exact, and the channel is in `spec["channels"]`. Anything other
  than exactly one match raises `UnsupportedInstrumentError`. A configured probe
  that differs from the routed probe raises `MLConfigurationError` and never
  overrides the routed one
  [routing.py:_matches, routing.py:_RESOLUTION_RTOL, routing.py:route_instrument]

**Utilities**

- A missing model file or a SHA-256 mismatch raises `BundleIntegrityError`
  [utils.py:verify_model_file]
- Tree models require an exact scikit-learn version match, otherwise
  `MLDependencyError`. `required=None` skips the version check, and missing
  scikit-learn or joblib raises the same error [utils.py:require_tree_runtime]
- `signature(None)` is `None`. Otherwise the signature is the SHA-256 of
  `json.dumps(record, sort_keys=True)` [utils.py:signature]
- `put_level1_variable` uses the dtype, dims and attrs registered in
  `LEVEL_1_VARIABLES`. An unregistered name raises `KeyError`
  [utils.py:put_level1_variable]

**Metadata compatibility**

- Canonical `ml_sizing_<name>` and `ml_classification_{families,bundle_path,model_probe}`
  attributes map to legacy `ml_<name>` and `ml_class_*`. When the canonical and
  legacy values conflict, `StaleOutputError` is raised. Only dataset attributes
  are translated. `canonical_ml_attributes` also renames `ml_status_counts_*`,
  `ml_model_sha256_*` and `ml_diagnostic_halfwidth_log_*` and rewrites the
  interval-note text; `read_ml_attribute` does not resolve those prefixed names
  [metadata.py:_LEGACY_NAMES, metadata.py:_SIZING_PREFIXES, metadata.py:read_ml_attribute, metadata.py:canonical_ml_attributes]

## Side Effects

- Importing `cops.ml` loads no models. Each submodule is imported the first
  time one of its exported names is accessed [__init__.py:__getattr__]
- Reads files in 4 MiB chunks to hash them
  [utils.py:sha256_file, utils.py:verify_model_file]
- `thread_limit` returns `threadpoolctl.threadpool_limits(n_threads)`, or a
  no-op if threadpoolctl is missing. It does not modify environment variables
  [utils.py:thread_limit]
- `put_level1_variable` mutates the dataset in place [utils.py:put_level1_variable]
- `DescriptorMemo` clears its in-memory cache when it reaches `max_entries`
  [features.py:DescriptorMemo]
- The combined hook builds `ProbeMLSizer` and `ProbeMLClassifier`. All dataset
  mutation happens in the subpackage pipelines
  [combined.py:add_level1_ml_outputs]
- None of the top-level modules make logging calls or network calls
  [schema.py, errors.py, combined.py, features.py, metadata.py, routing.py, utils.py]

## Verification

- Environment: the `ml` extra and Python ≥ 3.11 (scikit-learn `1.8.0`); see the test-environment table in [`../README.md`](../README.md#system-verification). Run with `-rs`, since skipped ML tests verify nothing.
- Run: `pytest`
- Targeted, from the repository root:
  `pytest tests/test_ml_features.py tests/test_ml_shared_features.py tests/test_ml_runtime.py tests/test_ml_selection.py tests/test_ml_pipeline.py tests/test_ml_classification_config.py tests/test_ml_classification_pipeline.py tests/test_ml_classification_runtime.py`
