"""Frozen predictor schema shared by ML sizing and classification: names, dtypes, codes.

Both products use these predictor lists, eligibility status codes and population codes;
:mod:`cops.ml.classification.schema` adds only its output variables and class/phase codes.

The sizing models were fitted in the Jeju probe study (``jeju_probe_ml_gmd``) on 47 predictors
built from stored COPS Level-1 descriptors and the binary shadow mask.  Inference must
reproduce that design matrix exactly, so the order, names and input dtypes below are a
contract, not a convenience; the bundle manifest repeats them and the loader refuses a
bundle whose schema differs (:mod:`cops.ml.sizing.bundle`).

Target convention shared by all three families: a model predicts
``y_hat = log(D_truth / D_s)`` and the corrected diameter is ``D_s * exp(y_hat)``.  The
stored minimum-enclosing-circle diameter ``D_s`` is scaled, never recomputed.

Split-population sizing (``ml_population_mode = split``) adds a second, separately
fitted model per probe and family for **center-in edge-touching** images (source study
``jeju_probe_ml_edge``): ``all_in == 0``, ``center_in == 1``, ``ParticleTouchingEdge`` 1 or
2.  Those models use the 47 predictors above plus eight diode-edge descriptors computed on
the uncropped mask (:data:`EDGE_FEATURE_NAMES`, schema :data:`EDGE_FEATURE_SCHEMA_ID`).
Both populations share the target convention.

Nothing here imports scikit-learn.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

# --- model families and public output names -------------------------------------------
FAMILIES = ("knn", "rf", "hgb")

#: Public per-family diameter variable (micrometres).  The superseded ``D_ml_*`` names
#: are deliberately not used anywhere.
DIAMETER_VARIABLE = {family: f"D_s_{family}" for family in FAMILIES}
LOG_CORRECTION_VARIABLE = {family: f"ml_y_hat_{family}" for family in FAMILIES}
STATUS_VARIABLE = {family: f"ml_status_{family}" for family in FAMILIES}
SUPPORT_FLAG_VARIABLE = "ml_support_flag"
#: Mixed-family selection (``diameter_choice`` 11): entire-in particles from
#: ``ml_entire_family``, edge particles from ``ml_edge_family``.  Not a model family.
MIXED_DIAMETER_VARIABLE = "D_s_ml"
MIXED_LOG_CORRECTION_VARIABLE = "ml_y_hat_ml"
MIXED_STATUS_VARIABLE = "ml_status_ml"
POPULATION_VARIABLE = "ml_population"
SELECTED_DIAMETER_VARIABLE = "D_selected"
SELECTED_SOURCE_VARIABLE = "D_selected_source"
# Legacy Level-1 names, still accepted when reading stored products.
LEGACY_SELECTED_DIAMETER_VARIABLE = "D_effective"
LEGACY_SELECTED_SOURCE_VARIABLE = "D_effective_source"

# --- predictor schema ------------------------------------------------------------------
#: Identifier of the feature recipe implemented in :mod:`cops.ml.features`.  A bundle
#: must declare the same identifier and the same ordered names.
FEATURE_SCHEMA_ID = "jgmd-47-v1"

STORED_FEATURE_NAMES = (
    "log_n_s",
    "np_over_ns", "nt_over_ns",
    "perimeter_over_ns",
    "hole_px", "hole_over_ns", "edge_over_ns", "hole_over_edge",
    "area_ratio_filled", "shadow_fraction", "axis_ratio",
    "flag_hollow", "flag_split",
)
MASK_FEATURE_NAMES = (
    "m_log_height", "m_log_width", "m_log_area_diameter", "m_log_filled_diameter",
    "m_log_major_moment", "m_log_minor_moment", "m_log_largest_component_diameter",
    "m_log_max_hole_diameter", "m_log_hole_area_diameter",
    "m_extent", "m_hole_fraction", "m_largest_component_fraction",
    "m_log_components", "m_log_holes", "m_abs_correlation", "m_moment_aspect",
) + tuple(f"m_{axis}_profile_{i}" for axis in ("row", "column") for i in range(8))
NS_RATIO_FEATURE_NAMES = ("area_ns_ratio", "bbox_ns_ratio")
FEATURE_NAMES = STORED_FEATURE_NAMES + MASK_FEATURE_NAMES + NS_RATIO_FEATURE_NAMES
N_FEATURES = len(FEATURE_NAMES)  # 47

#: Storage dtypes of the Level-1 descriptors the models were trained on (the dtypes in
#: ``cops.variables.LEVEL_1_VARIABLES`` and in the frozen NetCDF files).  Training read
#: these stored values and only then promoted them to float64, so inference casts every
#: input to its storage dtype first: a float64 ``N_s`` would otherwise carry digits the
#: models never saw.  ``area_pixels``, ``D_s``, ``all_in`` and ``ParticleTouchingEdge``
#: enter only eligibility and the diameter reconstruction.
STORED_FIELD_DTYPES = {
    "N_s": np.float32,
    "D_s": np.float32,
    "N_p": np.float32,
    "N_t": np.float32,
    "perimeter": np.float32,
    "AreaRatioFilled": np.float32,
    "area_pixels": np.float32,
    "ParticleAxisRatio": np.float64,
    "PercentShadowArea": np.float64,
    "MaxHoleDiameter": np.int16,
    "EdgeAtMaxHole": np.int16,
    "ParticleIsHollow": np.int8,
    "all_in": np.int8,
    "ParticleTouchingEdge": np.int8,
}

# --- split-population routing --------------------------------------------------------------
#: ``ml_population_mode`` values.  ``split`` (default whenever ML is enabled) routes
#: entire-in and center-in edge particles to their own models and needs a version-2
#: bundle; ``entire_only`` is the explicit legacy mode (entire-in models only, v1 or v2).
POPULATION_MODES = ("entire_only", "split")
DEFAULT_POPULATION_MODE = "split"
#: Bundle population keys, in ``ml_population`` code order (codes 1 and 2).
POPULATIONS = ("entire_in", "edge")
POPULATION_UNSUPPORTED = 0
POPULATION_ENTIRE_IN = 1
POPULATION_EDGE = 2
POPULATION_CODE = {"entire_in": POPULATION_ENTIRE_IN, "edge": POPULATION_EDGE}
POPULATION_MEANINGS = "unsupported entire_in center_in_edge"

#: Stored Level-1 fields needed only for split routing.  Kept out of
#: :data:`STORED_FIELD_DTYPES` so the frozen entire-in schema digest (and every v1 bundle)
#: is unchanged and legacy entire-only inference never requires them.
SPLIT_ROUTING_FIELD_DTYPES = {"center_in": np.int8}

#: Eight diode-edge descriptors of the edge population, computed on the *uncropped*
#: (slices x diodes) shadow mask (source ``jeju_probe_ml_edge/src/jedge/edge_features.py``).
EDGE_FEATURE_NAMES = (
    "e_n_edges",              # end diodes touched (1 or 2)
    "e_contact_sum_over_ns",  # (span on first + span on last end diode) / N_s
    "e_contact_max_over_ns",  # longest end-diode span / N_s
    "e_contact_over_slices",  # longest end-diode span / slice extent
    "e_slices_over_ns",       # slice extent / N_s
    "e_diodes_over_ns",       # visible diode extent / N_s
    "e_margin_over_ns",       # (slice extent - longest end-diode span) / N_s  (> 0: center-in)
    "e_edge_pixel_fraction",  # shadowed pixels on the end diodes / shadow area
)
EDGE_FEATURE_SCHEMA_ID = "jedge-55-v1"
EDGE_ALL_FEATURE_NAMES = FEATURE_NAMES + EDGE_FEATURE_NAMES
N_EDGE_FEATURES = len(EDGE_ALL_FEATURE_NAMES)  # 55

#: Feature schema of each population: (id, ordered names, stored dtypes).
POPULATION_SCHEMA = {
    "entire_in": (FEATURE_SCHEMA_ID, FEATURE_NAMES, STORED_FIELD_DTYPES),
    "edge": (EDGE_FEATURE_SCHEMA_ID, EDGE_ALL_FEATURE_NAMES,
             {**STORED_FIELD_DTYPES, **SPLIT_ROUTING_FIELD_DTYPES}),
}

# --- per-particle status of a raw ML prediction -----------------------------------------
#: ``ml_status_<family>`` codes, assigned in this precedence order (the first failing
#: check wins).  Only status 0 carries a prediction; every other row keeps ``NaN`` in
#: ``D_s_<family>`` so ineligible particles are never given an ML size.
STATUS_PREDICTED = 0
STATUS_INCOMPLETE_IMAGE = 1      # all_in != 1: part of the particle lies outside the array
STATUS_TOUCHING_EDGE = 2         # stored edge-touch flag, or mask occupies the first/last diode
STATUS_INVALID_STORED_SIZE = 3   # N_s, D_s or area_pixels non-finite or <= 0
STATUS_EMPTY_MASK = 4            # no pixel equals the configured particle value
STATUS_NONFINITE_PREDICTOR = 5   # a predictor is NaN/inf (e.g. undefined stored ratio)
STATUS_NONFINITE_PREDICTION = 6  # y_hat NaN/inf, or D_s*exp(y_hat) not finite and > 0
# Split mode only (codes 1 and 2 are not produced there):
STATUS_UNSUPPORTED_POPULATION = 7  # consistent flags, neither entire-in nor center-in edge
                                   # (all_in == 0 and center_in == 0: center-out/zero-area)
STATUS_CONTRADICTORY_FLAGS = 8     # all_in/center_in/ParticleTouchingEdge inconsistent with
                                   # each other, out of range, missing (NaN), or
                                   # inconsistent with the shadow mask
STATUS_MEANINGS = (
    "predicted incomplete_image touching_edge invalid_stored_size empty_shadow_mask "
    "nonfinite_predictor invalid_prediction unsupported_population contradictory_edge_flags"
)

# --- support diagnostics ------------------------------------------------------------------
#: Bits of ``ml_support_flag``.  The pixel bounds of the first two regimes come from the
#: bundle (the source study's pre-registered N_s reporting bins), the training range from
#: the bundle's per-probe training metadata.  Flags are diagnostics: they never clip or
#: remove a prediction.
SUPPORT_BIT_UNTESTED_TINY = 1        # N_s below the smallest evaluated N_s bin
SUPPORT_BIT_LOW_SUPPORT = 2          # N_s bin with < 10 held-out mask groups in some category
SUPPORT_BIT_OUTSIDE_TRAINING = 4     # N_s outside the probe's training N_s range
SUPPORT_FLAG_MASKS = np.array([1, 2, 4], dtype=np.uint8)
SUPPORT_FLAG_MEANINGS = "untested_tiny_n_s low_support_n_s outside_training_n_s_range"

# --- effective (selected) diameter provenance --------------------------------------------
SOURCE_ML = 0                    # selected family's raw ML diameter
SOURCE_FALLBACK_UNAVAILABLE = 1  # raw D_s: no valid ML prediction (status != 0)
SOURCE_FALLBACK_BELOW_MIN_N_S = 2  # raw D_s: N_s below the configured ml_min_n_s cutoff
SOURCE_MEANINGS = "ml_prediction fallback_D_s_ml_unavailable fallback_D_s_below_min_n_s"

#: Per-particle fallback policies for active ML sizing.  Only the raw-``D_s`` policy is
#: implemented: substituting the stored minimum-enclosing-circle diameter keeps every
#: particle sized by a documented COPS quantity and is reported per particle.
FALLBACK_POLICIES = ("D_s",)


def feature_schema_digest(population: str = "entire_in") -> str:
    """SHA-256 of a population's schema id, ordered names and stored dtypes (recorded in outputs).

    The entire-in digest is the frozen version-1 digest (unchanged by split support).
    """
    schema_id, names, dtypes = POPULATION_SCHEMA[population]
    payload = {
        "id": schema_id,
        "names": list(names),
        "stored_dtypes": {k: np.dtype(v).str for k, v in dtypes.items()},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
