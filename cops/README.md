# cops Blueprint

## System Overview

`cops` processes optical array probe (OAP) particle images stored in SPIF
NetCDF files. The pipeline runs in three stages, each appending a subgroup to
every probe group in the file:

1. **Decode** raw probe data to SPIF (`<group>/core`) through `nrc_spifpy`
   [io.py:decode_OAP_raw_data, io.py:convert_instrument_raw_data_to_spif].
   `pyproject.toml` lists it as a required dependency; `io.py` imports it only
   when decoding runs, so the rest of COPS still imports without it.
2. **Level-1** per-particle geometry, habit, reject codes, bulk physics,
   inter-arrival-time (IAT) QC, phase, and optional ML outputs, written to
   `<group>/level-1` on dimension `particle`
   [analysis.py:process_spif_image_append_level1_data]. With
   `applyLevel1BulkAndQC=0`, Level-1 skips bulk physics, IAT QC and phase; Level-2
   then computes them per time group without writing them back, so the first
   particle of each group has no valid IAT edge
   [analysis.py:apply_level1_bulk_properties_and_qc,
   analysis.py:size_distribution_segment].
3. **Level-2** time-binned size distributions, concentrations, and water
   contents, written to `<group>/level-2` on dimension `time_sec`
   [analysis.py:process_spif_level1_append_level2_data].

Per-probe processing parameters come from an INI file parsed into frozen,
validated dataclasses [config.py:load_probe_config,
config.py:ProbeProcessingConfig]. NetCDF variable names, dims, dtypes, and
attributes come from one registry [variables.py:LEVEL_1_VARIABLES,
variables.py:LEVEL_2_VARIABLES]. The `ml/` subpackage supplies ML size
correction and source-class/phase classification used by both levels, and
`gui/` is a desktop browser for the processed files.

```mermaid
flowchart LR
  raw[raw OAP file] -->|io.decode_OAP_raw_data| core["&lt;group&gt;/core"]
  core -->|analysis.process_spif_image_append_level1_data| l1["&lt;group&gt;/level-1"]
  l1 -->|analysis.process_spif_level1_append_level2_data| l2["&lt;group&gt;/level-2"]
  ini[probe .ini] -->|config.load_probe_config| l1
  ini --> l2
  ml[cops.ml] --> l1
  ml --> l2
  l1 --> gui[cops.gui]
  l2 --> gui
```

## Local Interface & Invariants

### Package entry point — `__init__.py`

- `__all__ = ['__version__', 'configure_logging', 'io', 'variables',
  'analysis', 'plot', 'config', 'utils']` [__init__.py:__all__].
- The six submodules are imported lazily on first attribute access; any other
  name raises `AttributeError` [__init__.py:__getattr__]. `constants`, `gui`,
  and `ml` are not exposed this way and must be imported explicitly.
- `__version__` is `"1.0.0rc1"` [__version__.py:__version__]; pyproject reads the
  package version from it.
- Console script `cops-browser = cops.gui.main:main` [../pyproject.toml:project.scripts].
- The banner uses the module-level ANSI colour names `WHITE`, `RED`, `GREEN`,
  `YELLOW`, `BLUE` and `RESET`.

### `io.py` — SPIF and NetCDF I/O

- `copy_instrument_configuration`, `decode_OAP_raw_data`,
  `convert_instrument_raw_data_to_spif`: copy packaged
  `probe_config/<instrument>.ini` templates and decode raw files.
- `read_spif_header`, `read_spif_images` (reads `<group>/core`),
  `read_spif_group`, `get_ith_particle_image`, `get_multi_particle_image`
  (images on dims `('slice', 'diode')`).
- `append_xarrayDataset_to_existing_NetCDF_file`: the only NetCDF writer used
  by the pipeline.
- Invariants:
  - `copy_instrument_configuration` raises `FileExistsError` unless
    `overwrite=True` and `FileNotFoundError` if the packaged INI is missing.
  - `convert_instrument_raw_data_to_spif` raises `ImportError` without
    `nrc_spifpy`.
  - `decode_OAP_raw_data` skips a raw file whose `<out_dir>/<basename>.nc`
    already exists and raises `FileNotFoundError` when no probe config
    resolves. The config is resolved from `raw_file_list[0]` only, and an empty
    list logs a warning and returns.
  - `append_xarrayDataset_to_existing_NetCDF_file` validates all attributes in
    an in-memory dataset before touching the file, raises `KeyError` for a
    missing parent group and `ValueError` if the subgroup already exists,
    writes into `__cops_staging_<name>` and renames it at the end (an existing
    staging group is resumed), and stores datetimes as int64 nanoseconds.

### `analysis.py` — Level-1 and Level-2 processing

No `__all__`; public names are those without a leading underscore, reached as
`cops.analysis.<name>`.

- **Drivers:** `process_spif_image_append_level1_data`,
  `process_spif_level1_append_level2_data`.
- **Level-1 per-particle:** `calculate_particle_image_level1_variables_parallel`,
  `process_ith_particle_image`, `process_particle_chunk`,
  `parallel_processing_images`, `get_particle_parameters`,
  `correct_spherical_poisson_spot`, `holroyd`, `is_it_hollow`,
  `calculate_particle_morphology`, `particle_perimeter`, the enclosing-shape
  helpers (`min_enclosing_circle`, `max_interior_circle`,
  `get_circle_diameters`, `min_enclosing_rotated_rectangle`,
  `min_volume_ellipse`, `min_enclosing_ellipse`, `fit_ellipse`),
  `return_groups_with_specified_subgroup`.
- **Level-1 physics and QC:** `apply_level1_bulk_properties_and_qc`,
  `calculate_particle_bulk_properties`, `vectorized_single_mass`,
  `vectorized_single_area`, `vectorized_single_vt`,
  `apply_quality_control_InterArrivalTime`, `compute_adaptive_iat_threshold`,
  `compute_rolling_poisson_metrics`, `compute_probabilistic_shattering_clusters`,
  `compute_multifeature_edge_scores`, `compute_multifeature_shattering_clusters`,
  `classify_particle_phase`.
- **Level-2:** `size_distribution_segment`, `size_distribution_process_group`,
  `parallel_processing_DatasetGroupBy`, `get_particle_masks`,
  `compute_distributions`, `calculate_sample_area`,
  `estimate_active_sample_time`, `calculate_sample_volume`,
  `normalize_and_calculate_concentrations`, `create_bulk_output_dataset`.
- Inactive code: `calculate_reject_unified`,
  `calculate_particle_image_level1_variables`, `single_mass`, and
  `single_area` sit inside module-level string literals and are not defined
  at runtime.
- Unused helpers: `scan_slice` and `mask_start_end` are public, but only tests and
  the inactive code reference them.
- Invariants:
  - Both drivers run ML preflight before creating or copying the output file: on
    every group with `core` at Level-1, and at Level-2 only on groups that have
    Level-1 and no Level-2. Empty groups and groups with no resolved configuration
    are skipped, as are Level-1 groups with ML disabled
    [analysis.py:_preflight_ml_groups,
    analysis.py:process_spif_level1_append_level2_data].
  - A group that already has `level-1` (or `level-2`) is never rewritten; it is
    checked by `_guard_existing_group` and then skipped. The check raises
    `StaleOutputError` on an incompatible diameter selection or ML provenance
    only when the stored group or the request involves ML. When neither does,
    the comparison is skipped: re-running with a different non-ML
    `diameter_choice` (for example `D_s` → `D_t`) silently keeps the old group,
    so write to a fresh output file instead
    [ml/sizing/selection.py:check_existing_level1,
    ml/sizing/selection.py:check_existing_level2]. Groups with zero particles
    are skipped.
  - Both drivers read only from `input_spif_path`, and an existing output file is
    appended to without being recopied. After writing Level-1 to a separate output,
    pass that file as the Level-2 input; otherwise Level-2 logs "No Level-1 data"
    and returns [analysis.py:process_spif_level1_append_level2_data].
  - Level-1 keeps the core-group particle order (it is not time-sorted) so it
    stays aligned with core `tas`/`Pres`/`Temp`; the first particle's
    `InterArrivalTime` is 0
    [analysis.py:calculate_particle_image_level1_variables_parallel].
  - At Level-1, `chunking_method` must be `slice_count`, `particle_count`, or
    `legacy_one_particle`, and `num_workers >= 1`, else `ValueError`
    [analysis.py:calculate_particle_image_level1_variables_parallel].
  - With bulk/QC enabled, Level-1 raises `ValueError` when neither core `tas` nor
    the driver's `tas=` argument exists
    [analysis.py:apply_level1_bulk_properties_and_qc].
  - Level-2 needs `tas` in core or Level-1, else `ValueError`; results are
    concatenated on `time_sec`, shifted to the interval midpoint when
    `time_interval_sec > 1`
    [analysis.py:process_spif_level1_append_level2_data].
  - Reject codes are single characters (see `constants.REJECT_CODE_*`);
    accepted particles carry `0`, `H`, or `R` by default
    [constants.py:ACCEPTED_CODES]. The `accepted_codes` INI key overrides that
    set, and `['all']` returns before any IAT QC check runs. Otherwise IAT QC
    applies, in order: DMT depth-of-field `D` (probe types 5–7, when `dof_flag`
    exists), negative IAT `I` (then clamped to 0), area ratio below 0.2 `r`, and,
    when `applyIntArrThresh == 1`, shattering `S` followed by reacceptance `R`
    when `reaccptShatrs == 1`. Modes are `fixed`, `adaptive`, `probabilistic`,
    and `probabilistic_multifeature`; this function raises `ValueError` for any
    other mode only when `applyIntArrThresh == 1`, and configuration validation
    rejects it regardless [analysis.py:apply_quality_control_InterArrivalTime,
    config.py:SizeDistributionConfig].
  - Reacceptance to `R` needs `reaccptShatrs == 1`, a diameter above `reaccptD`, and
    an IAT below `reaccptMaxIAT`. In `fixed` mode and `adaptive` fallback windows
    that IAT is the particle's own. In `adaptive` clusters and both probabilistic
    modes it is an incoming or outgoing cluster edge. The probabilistic modes also
    require a diameter of at least 2 times (`probabilistic`) or
    `intArrMFParentRatio` times (`probabilistic_multifeature`) the median of the
    other cluster members [analysis.py:apply_quality_control_InterArrivalTime,
    analysis.py:compute_probabilistic_shattering_clusters,
    analysis.py:compute_multifeature_shattering_clusters].
  - Where `tas > tasMax`, `ParticleArea` is multiplied by `tas / tasMax`, in Level-1
    bulk/QC or, when bulk arrays are absent, in Level-2. Sample volume is not scaled,
    because air volume depends on true airspeed; `calculate_sample_volume` accepts
    `tasMax` but does not use it and returns `vol_scale_factor = 1.0`
    [analysis.py:apply_level1_bulk_properties_and_qc,
    analysis.py:size_distribution_segment, analysis.py:calculate_sample_volume].
  - Level-2 reuses Level-1 bulk/QC arrays when both `particle_mass` and `area_ratio`
    exist and recomputes them otherwise. `phase_processing_status` is `disabled` for
    `phase_method = none`, `missing_input_skipping` when a non-ML method finds
    neither `particle_phase` nor `AreaRatioFilled`, and `enabled` otherwise. Level-2
    omits `LWC`, `IWC`, `UWC`, `TWC` and the phase-specific distributions when it
    skips phase processing. With `soda2_roundness`, Level-2 uses `AreaRatioFilled`
    and the other classification inputs when `particle_phase` is absent. ML phase
    methods use stored classifier outputs. When phase processing is enabled,
    Level-2 recomputes liquid mass, fall speed and precipitation if any is absent
    [analysis.py:size_distribution_segment].
  - Bulk properties use `DEFAULT_PRESSURE` (500 hPa) when `Pres` is absent and
    `DEFAULT_TEMPERATURE` (−5 °C) when `Temp` is absent. SODA2 phase classification
    uses the available `Temp` regardless of pressure and falls back to morphology
    alone when the `Temp` variable is absent [analysis.py:calculate_particle_bulk_properties,
    analysis.py:classify_particle_phase].
  - `overload_flag` keeps an existing Level-1 value. Otherwise it comes from core
    `overload_flag` (`probe_overload_flag`), from counter steps in `particle_count` or
    `image_count` for probe types 5–8 (`inferred_from_<name>`), or from `buffer_index`
    changes for type 9 (`inferred_from_buffer_index`). With none of these, a known
    probe type gets all fill values (`unavailable`), and an unknown one gets no flag
    [analysis.py:_propagate_overload_flag].
  - Level-2 active sample time is `time_interval_sec` minus overload dead time, the
    sum of positive IATs with flag 1, clipped to the interval. A first-particle IAT
    crossing a group's left edge is split between that group and the preceding one.
    Non-chronological particles raise `ValueError` during this allocation, even
    though Level-1 is not time-sorted [analysis.py:_allocate_overload_dead_time,
    analysis.py:estimate_active_sample_time].
  - `SAmethod = 2` warns that concentrations are biased low by a factor of
    `N*res / (N*res + 0.72*D)`, because edge particles are not reconstructed and only
    center-in particles are counted [analysis.py:size_distribution_segment].
  - Phase codes are 0 unknown, 1 liquid, 2 ice; `classify_particle_phase`
    accepts only `none` or `soda2_roundness`. When an ML phase method is
    selected, a stored `particle_phase` that differs from the selected ML
    phase raises `StaleOutputError` [analysis.py:size_distribution_segment].
  - `missing_overload_policy` is `warn_nominal`, `invalidate`, or `error`;
    `error` raises `ValueError` when overload status is unavailable or
    incomplete [analysis.py:_validate_missing_overload_policy,
    analysis.py:_propagate_overload_flag].
  - Units: Level-1 `D_*` sizes in µm, `ParticleArea` in mm²; sample area in
    mm², sample volume in cm³, phase concentrations in #/L, LWC/IWC/UWC/TWC in
    g m⁻³ with `TWC = LWC + IWC + UWC`; bins with non-finite or non-positive
    sample volume yield NaN concentrations
    [analysis.py:calculate_sample_area, analysis.py:calculate_sample_volume,
    analysis.py:normalize_and_calculate_concentrations].
  - An unknown `parallel_method` logs a warning and runs serially
    [analysis.py:parallel_processing_images,
    analysis.py:parallel_processing_DatasetGroupBy].

### `config.py` — probe configuration

- `load_probe_config`, `resolve_probe_config_path`, `ensure_probe_config`,
  `resolve_probe_config_name`, `resolve_dof_constant`, and the frozen
  dataclasses `ProbeProcessingConfig`, `ImageProcessingConfig`
  (`[particle_image_processing]`), `SizeDistributionConfig`
  (`[particle_size_distribution]`, `[wavelength]`), `MLSizingConfig`
  (`[ml_sizing]`), `MLClassificationConfig` (`[ml_classification]`),
  `ConfigProvenance`.
- Dataclass helpers: `attrs_for_dataset()` on the image, size and both ML configs (ML
  sections return nothing when disabled);
  `SizeDistributionConfig.resolve_bin_edges(diode_size)`, which defaults to 256 bins
  of width `diode_size` starting at `diode_size/2`;
  `SizeDistributionConfig.resolved_dof_constant`; `MLSizingConfig.enabled` and
  `mixed_families`; `MLClassificationConfig.enabled`.
- Invariants:
  - Config path priority: explicit `config_path` (missing →
    `FileNotFoundError`), then one filename next to the SPIF file, then the
    same filename in the current directory only when `allow_cwd_fallback=True`.
    The filename is `{project}.{probe}.ini` when a project name is given and
    `{probe}.ini` otherwise; there is no fallback between the two, so with a
    project name a plain `{probe}.ini` is not found. Differing adjacent and CWD
    files raise `ValueError` even when CWD fallback is off
    [config.py:resolve_probe_config_path].
  - No config raises `FileNotFoundError` unless `allow_missing=True`, which
    records `DEGRADED` provenance [config.py:load_probe_config].
  - Every dataclass validates in `__post_init__` (`ValueError`, or
    `MLConfigurationError` for ML sections), except that the `bin_edges`
    expression is stored unparsed. It is parsed only when `resolve_bin_edges` runs
    at Level-2, with an AST whitelist, and must be finite and strictly increasing
    [config.py:SizeDistributionConfig.resolve_bin_edges,
    config.py:_safe_parse_bin_edges]. ML diameter choices and ML phase
    methods require the matching family and `model_probe`
    [config.py:ProbeProcessingConfig]. `[ml_classification]` rejects legacy
    unprefixed keys [config.py:MLClassificationConfig.from_parser], and
    `[ml_sizing]` rejects the pre-rename `COPS_ML_BUNDLE` when it would supply
    the bundle path [config.py:MLSizingConfig.from_parser].
  - DoF constant defaults to 8.12 for SPEC probe types 1–4 and 3.0 otherwise
    [config.py:resolve_dof_constant].

#### INI keys

The fallback applies when a key is absent [config.py:ImageProcessingConfig.from_parser,
config.py:SizeDistributionConfig.from_parser]. Packaged templates set their own values
and differ from these fallbacks: `applyIntArrThresh = 0` (shattering rejection off),
`intArrThreshMode = probabilistic`, `iCalcAllDiodeStats = 1`, `iCreateBad = 1`, and
probe-specific `probe_type`, `bin_edges` and `[wavelength]`. Their other processing keys
state the fallback values explicitly, except the omitted `DoFConstant`; both ML sections
are present but disabled by a blank `ml_families`. The remaining sections (`[root]`,
`[instrument]`, `[pixels]` and so on) are decoder settings.
`[ml_sizing]` and `[ml_classification]` keys are listed in
[./ml/sizing/README.md](./ml/sizing/README.md) and
[./ml/classification/README.md](./ml/classification/README.md).

`[particle_image_processing]`:

| Key | Fallback | Effect |
| --- | --- | --- |
| `particle_mask` | 0 | Pixel value that denotes shadow |
| `iRectEllipse` | 0 | 1 writes enclosing rectangle and ellipse variables |
| `iCalcAllDiodeStats` | 0 | 1 writes `ParticleDiodeStats`, which the GUI `dhist` needs |
| `applyLevel1BulkAndQC` | 1 | 0 skips Level-1 bulk physics, IAT QC and phase |
| `tasMax` | 170.0 | Airspeed (m/s) above which `ParticleArea` is stretched |
| `phase_method` | `soda2_roundness` | `none`, `soda2_roundness`, `ml_knn`, `ml_rf` or `ml_hgb` |
| `phase_roundness_mode` | `standard` | `AreaRatioFilled` threshold for large particles: 0.50 (`standard`) or 0.70 (`strict`) |
| `phase_area_ratio_floor` | 0.40 | Added floor; does not lower the fixed 0.40 tiny-particle threshold |
| `phase_max_liquid_diameter_mm` | 6.0 | Larger particles are classed as ice |
| `phase_size_rule_diodes` | 10 | Size in diodes separating tiny and large particle rules |

`[wavelength]`: `value`, fallback 680.0 nm, must lie in 100–2000 nm.

`[particle_size_distribution]`:

| Key | Fallback | Effect |
| --- | --- | --- |
| `probe_type` | 0 | 0 is resolved from the probe name when it matches `PROBE_CATEGORIES` |
| `DoFConstant` | unset | Coefficient `c` in `DoF = 2*c*r^2/lambda`; unset uses the probe default |
| `diameter_choice` | 6 | `DIAMETER_CATEGORIES` key (6 is `D_s`) |
| `time_interval_sec` | 1 | Level-2 output interval (s) |
| `SAmethod` | 0 | 0 center-in, 1 entire-in, 2 Heymsfield and Parrish (1978) |
| `iCreateBad` | 0 | 1 writes `REJ_*` spectra from rejected particles |
| `iCreateAspectRatio` | 0 | 1 writes aspect-ratio spectra; needs Level-1 run with `iRectEllipse = 1` |
| `missing_overload_policy` | `warn_nominal` | `warn_nominal`, `invalidate` or `error` |
| `accepted_codes` | `['0', 'H', 'R']` | Codes treated as accepted; `['all']` bypasses IAT QC |
| `bin_edges` | unset | Expression in mm; `np`, `diode_size` and arithmetic are allowed |
| `applyIntArrThresh` | 1 | 1 enables shattering detection |
| `intArrThreshMode` | `fixed` | `fixed`, `adaptive`, `probabilistic` or `probabilistic_multifeature` |
| `defaultIntArrThresh` | 1e-6 | Fixed threshold, and adaptive fallback (s) |
| `reaccptShatrs` | 1 | 1 enables reacceptance |
| `reaccptD` | 0.05 | Minimum diameter for reacceptance (mm) |
| `reaccptMaxIAT` | 1e-6 | Maximum IAT for reacceptance (s) |
| `intArrAdaptiveWindowSec` | 1 | Adaptive threshold window (s) |
| `intArrBins` | 35 | Log-spaced IAT histogram bins |
| `intArrMinCount` | 200 | Minimum valid IATs in a window before seeking a threshold |
| `intArrMaxSeconds` | 1.0 | Upper IAT histogram bound (s) |
| `intArrFallback` | `fixed` | Only allowed value |
| `intArrProbAlphaStart`, `intArrProbAlphaExtend` | 0.01, 0.05 | P-value thresholds that start and extend a cluster |
| `intArrProbRollingWindowSec` | 5 | Rolling Poisson rate window (s) |
| `intArrProbMinLambda` | 10.0 | Fallback natural arrival rate (s⁻¹). A window with at least 10 valid arrivals and a positive sum of their IATs uses the estimated rate, which can be below this value |
| `intArrMFScoreStart`, `intArrMFScoreExtend` | 0.75, 0.55 | `shatter_score` thresholds that start and extend a cluster |
| `intArrMFIatWeight`, `intArrMFDensityWeight`, `intArrMFSizeWeight`, `intArrMFFragmentWeight`, `intArrMFMorphWeight` | 0.50, 0.15, 0.20, 0.10, 0.05 | Score weights; must sum to 1 |
| `intArrMFSmallDiameterMm` | 0.20 | Small-particle diameter used by the edge scores (mm) |
| `intArrMFParentRatio` | 2.0 | Parent diameter ratio for reacceptance |
| `intArrMFDensityEdgeHalfWindow`, `intArrMFDensityMaxSeconds` | 5, 1e-3 | Edge half-window and IAT limit (s) of the burst density score |
| `intArrMFAreaRatioGood` | 0.6 | Area ratio used by the morphology score; must exceed `AREA_RATIO_MIN` |
| `intArrMFWriteComponentDiagnostics` | 0 | 1 writes `IAT_MF_COMPONENT_SCORES` |

### `variables.py` — NetCDF variable registry

- `VariableMeta` (dtype, dims, attrs), `LEVEL_1_VARIABLES`,
  `LEVEL_2_VARIABLES`, `DIM_*` dimension names (`DIM_PARTICLE`, `DIM_SLICE_POS`,
  `DIM_DIODE`, `DIM_COORDS`, `DIM_BINS`, `DIM_AR_BINS`, `DIM_BIN_EDGES`,
  `DIM_HABITS`), deprecated accessors
  `level_1_variables()` / `level_2_variables()`.
- `LEVEL_1_VARIABLES` merges the base particle variables, the ML sizing and
  ML classification outputs, and the IAT QC diagnostics
  [variables.py:_get_iat_qc_level_1_variables]: `tau_star`, `tau_star_source`
  (adaptive mode, written even with `applyIntArrThresh=0`); `iat_p_natural`,
  `poisson_lambda`, `shatter_cluster_id`, `shatter_confidence` (probabilistic
  modes with `applyIntArrThresh=1`); `shatter_score`, `shatter_role`
  (multifeature, same condition); and the optional component scores in
  `IAT_MF_COMPONENT_SCORES` [variables.py:IAT_MF_COMPONENT_SCORES].
- Invariants: flag encodings live here — `dof_flag`/`overload_flag` are uint8
  with fill 255; `particle_phase` is 0/1/2; Level-2
  `overload_correction_status` is 0–3. Level-1 `time` is seconds since
  1970-01-01; Level-2 `time` is HHMMSS.

### Supporting modules

- `constants.py`: `PROBE_CATEGORIES` (probe_choice 1–9),
  `DIAMETER_CATEGORIES` (diameter_choice 1–11, with 8–11 ML),
  `REJECT_CODE_*`, `ACCEPTED_CODES`, `SA_METHODS`, `HABITS`, physical
  constants (`ICE_DENSITY` 0.91 g cm⁻³) and unit conversions. `HABITS` and
  `ICE_DENSITY` are not imported anywhere; `analysis.py` hardcodes the same values
  [analysis.py:size_distribution_segment,
  analysis.py:normalize_and_calculate_concentrations]. Also defined:
  - Reject codes: accepted `REJECT_CODE_ACCEPTED` (`0`),
    `REJECT_CODE_HOLLOW_ACCEPTED` (`H`), `REJECT_CODE_REACCEPTED` (`R`); rejected
    `REJECT_CODE_HIGH_ASPECT_RATIO` (`a`, aspect ratio > 6),
    `REJECT_CODE_EDGE_TOUCH` (`t`, aspect ratio > 5 and touching an edge),
    `REJECT_CODE_LOW_SHADOWING` (`p`, < 25% shadowed diodes),
    `REJECT_CODE_HOLLOW` (`h`, no valid edge),
    `REJECT_CODE_HOLLOW_UNPHYSICAL` (`u`), `REJECT_CODE_SPLIT` (`s`),
    `REJECT_CODE_ZERO_AREA` (`z`, also `f`), `REJECT_CODE_DOF_FAILURE` (`D`),
    `REJECT_CODE_NEGATIVE_IAT` (`I`), `REJECT_CODE_LOW_AREA_RATIO` (`r`),
    `REJECT_CODE_SHATTERING` (`S`).
  - Processing values: `DEFAULT_PRESSURE`, `DEFAULT_TEMPERATURE`,
    `BAKER_LAWSON_COEFF` and `BAKER_LAWSON_EXP` (`particle_massbl`),
    `AREA_RATIO_MIN` (0.2), `SODA2_TINY_AREA_RATIO_THRESHOLD` (0.40),
    `PROBE_CONFIG_NAME_BY_HEADER`, `ML_DIAMETER_FAMILIES`,
    `ML_MIXED_DIAMETER_CHOICE`, and `HABIT_LABELS` (used by the GUI).
  - Not imported anywhere: `AREA_RATIO_MAX`, `UM_TO_MM`, `MM_TO_CM`, `M3_TO_CM3`,
    `G_TO_KG`.
- `utils.py`: `reconstruct_psd` (number-conserving rebinning),
  `combine_reconstructed_psd`, `calculate_effective_diameter`.
- `_logging.py`: `configure_logging` (handler `cops.console` on logger
  `cops`, `propagate=False`, never touches the root logger; with existing
  application handlers and no `force`, it changes nothing),
  `process_pool_logging` (raises `RuntimeError` if nested),
  `configure_worker_logging`, `environment_flag`, `environment_log_level`, plus
  `ProcessPoolLogging` (what `process_pool_logging` yields),
  `DEFAULT_CONSOLE_FORMAT` and `OFF_LOG_LEVEL`.
- `plot.py`: `quick_look_single_particle_image`,
  `plot_single_particle_image_with_enclosing_shape`. `plot.py` and `analysis.py`
  both import OpenCV (`cv2`) at module load.
- `probe_config/`: packaged per-probe INI templates (`2DC`, `2DS`, `CIP`,
  `CIP25`, `CIP_grey`, `Fast2DS`, `HVPS`, `HVPS4`, `PIP`, plus
  `aux_config.ini`), copied out by `io.copy_instrument_configuration`.

## Subdirectories & System Boundaries

- gui: [./gui/README.md](./gui/README.md) - PyQt6 COPS Browser (console
  script `cops-browser`). `DataManager` holds the open Level-2/Level-1/core
  datasets read-only and broadcasts `data_loaded`, `time_changed`, and
  `time_range_changed`; the tabs and `TimeNavigator` redraw from it. Its only
  writes are exported figures. Children:
  [./gui/tabs/README.md](./gui/tabs/README.md),
  [./gui/widgets/README.md](./gui/widgets/README.md).
- ml: [./ml/README.md](./ml/README.md) - optional ML layer. Shared feature
  schemas (`jgmd-47-v1`, `jedge-55-v1`), status codes, `MLError` hierarchy
  (including `StaleOutputError`), instrument routing, and the single Level-1
  hook `combined.add_level1_ml_outputs` called from `analysis.py`. Importing
  `cops.ml` loads no models. Children:
  [./ml/sizing/README.md](./ml/sizing/README.md) (ML `D_s` correction and
  `diameter_choice` 8–11 selection),
  [./ml/classification/README.md](./ml/classification/README.md)
  (drops/columns/ice source class and ML phase for `phase_method`
  `ml_knn`/`ml_rf`/`ml_hgb`).
- probe_config: no contract file - packaged per-probe INI templates (see
  Supporting modules above).

## Global Invariants

- SPIF layout: each probe group holds `core`, then `level-1`, then `level-2`;
  each stage requires the previous subgroup and never overwrites an existing
  one [analysis.py:process_spif_image_append_level1_data,
  analysis.py:process_spif_level1_append_level2_data,
  io.py:append_xarrayDataset_to_existing_NetCDF_file].
- Every data variable COPS computes takes its dims, dtype, and base attributes
  from `variables.LEVEL_1_VARIABLES` / `LEVEL_2_VARIABLES`, including the IAT QC
  diagnostics [analysis.py:apply_level1_bulk_properties_and_qc,
  analysis.py:create_bulk_output_dataset]. Four variables then gain or replace
  attributes: `time_sec` (`start_date`), `overload_flag` (`source`),
  `particle_phase` under ML phase methods, and `D_selected` (`source_variable`)
  [analysis.py:calculate_particle_image_level1_variables_parallel,
  analysis.py:_propagate_overload_flag,
  ml/sizing/pipeline.py:add_level1_ml_sizing_outputs]. Two cases are outside the
  registry:
  - Level-1 `tas` when the core group lacks it (core `tas` takes precedence): the
    user-supplied TAS is cast to float32 and resolved to particles. A scalar is
    broadcast, an untimed array is assumed to be in particle order, and a
    time-aware `DataArray` is linearly interpolated to particle time with
    nearest-endpoint extrapolation. It carries `source` and, where applicable,
    `alignment` attributes [analysis.py:_resolve_user_tas_for_particles].
  - Coordinates built in `analysis.py`: Level-1 `particle`, `diode`,
    `slice_pos`, `coords` [analysis.py:calculate_particle_image_level1_variables_parallel],
    the Level-2 `time_sec` index, and the Level-2 `bin_center`, `bin_edges`,
    `ar_bin_center`, `ar_bin_edges`, `habits` coordinates
    [analysis.py:create_bulk_output_dataset].
- When Level-2 reuses Level-1 bulk/QC arrays, the diameter selection and ML
  provenance recorded at Level-1 must match what Level-2 requests; mismatches
  raise `StaleOutputError` rather than reusing arrays. Legacy Level-1 groups with
  no recorded selection are accepted for `diameter_choice` 1–7
  [ml/sizing/selection.py:check_level2_inputs,
  ml/sizing/selection.py:check_cached_bulk]. This does not cover an existing
  output group being skipped (see the `analysis.py` invariants above).
- Configuration objects are frozen dataclasses validated on construction (the
  `bin_edges` expression is validated later; see the `config.py` invariants);
  `load_probe_config` fills `probe_type` from the probe name through
  `dataclasses.replace`, which re-runs validation [config.py:load_probe_config].

## Global Side Effects

- Importing `cops` installs a stdout handler on logger `cops` (level from
  `COPS_LOG_LEVEL`, default INFO) unless that logger already has an output
  handler and, in the main process outside pytest,
  prints a license banner unless `COPS_SHOW_BANNER` is false
  [__init__.py:_configure_default_logging, __init__.py:_show_banner,
  _logging.py:configure_default_logging].
- Both drivers modify the input SPIF in place when `output_spif_path` is
  `None`; otherwise they copy the input to the output path once
  (`shutil.copy2`) and append to the copy.
- `decode_OAP_raw_data` rewrites the probe INI's `[root] project` key in place
  when `project_name` is given and the INI has a `[root]` section, and writes one
  `.nc` per raw file. With `create_config_template=True` it writes a template INI
  and returns without decoding [io.py:decode_OAP_raw_data].
- Processing spawns worker pools (`concurrent_futures` by default; `loky`,
  `p_tqdm`, `pathos`, `dask`, `ray` optional; `serial` runs in-process). Only
  `concurrent_futures` uses queue-based logging [_logging.py:process_pool_logging].
- Environment variables read: `COPS_LOG_LEVEL`, `COPS_SHOW_BANNER`,
  `COPS_ML_SIZING_BUNDLE`, `COPS_ML_CLASSIFICATION_BUNDLE`, `COPS_ML_BUNDLE` (only
  to reject the pre-rename name), and `PYTEST_CURRENT_TEST` (banner suppression).

## System Verification

Test environments. Optional dependencies decide how much of the suite runs:
GUI and ML tests that need PyQt6 or scikit-learn skip when those are missing. A
skipped test verifies nothing, so run with `-rs` to list skips. `environment.yml`
does not include the `ml` extra; `environment-ml.yml` and the `all` extra do
(Python ≥ 3.11).

| Coverage | Install (editable checkout, from the repository root) |
| --- | --- |
| Core modules | `python -m pip install -e '.[dev]'` |
| Core + GUI | `python -m pip install -e '.[dev,gui]'` |
| Full suite (core, GUI, ML) | Python ≥ 3.11 (scikit-learn is pinned to `1.8.0`): `python -m pip install -e '.[dev,gui,ml]'` |

For GUI tests on a machine without a display, set `QT_QPA_PLATFORM=offscreen`.

- Run: `python -m pytest -rs` (from the repository root; `testpaths = ["tests"]`).
- Root modules: `pytest tests/test_analysis.py tests/test_chunking.py
  tests/test_cleanup.py tests/test_phase.py tests/test_synthetic_particle_cases.py
  tests/test_config.py tests/test_io.py tests/test_variables.py
  tests/test_utils.py tests/test_logging.py`
- Packaging: `pytest tests/test_packaging.py` builds a wheel and checks that it holds
  the runtime resources and license files.
