# COPS Machine Learning Module
"""Optional machine-learning products for OAP particle analysis.

Two independent, disabled-by-default products share one set of image predictors:

* **Size correction** (``[ml_sizing]``, :mod:`cops.ml.sizing`; see
  ``cops/ml/sizing/README.md``): per-family diameters ``D_s_knn``/``D_s_rf``/``D_s_hgb``
  (um) with status codes.  ``diameter_choice`` 8-10 selects one family (11, ``D_s_ml``,
  mixes an entire-in and an edge family) for Level-1 bulk/QC and Level-2 PSDs.
* **Source-category classification** (``[ml_classification]``,
  :mod:`cops.ml.classification`; see ``cops/ml/classification/README.md``): ``drops``/
  ``columns``/``ice`` probabilities and derived liquid/ice phase.  Diagnostic unless
  ``phase_method = ml_knn/ml_rf/ml_hgb`` selects ML phase for bulk products.

Data flow in Level-1 processing (:func:`cops.analysis.process_spif_image_append_level1_data`)::

    Level-1 morphology + binary masks
        -> features.build_split_design   47 entire-in / 55 center-in edge predictors
           (routing chooses the probe's models; combined builds features once if both on)
        -> sizing.inference              -> D_s_<family>, ml_status_<family>
        -> classification.inference      -> ml_p_<class>_<family>, ml_phase_<family>
        -> Level-1 bulk/QC, then Level-2 (sizing.selection / classification.pipeline
           choose the diameter and phase consistently at both levels)

Model bundles are local, versioned directories outside the package; their paths are set
in the probe INI (or ``COPS_ML_SIZING_BUNDLE`` / ``COPS_ML_CLASSIFICATION_BUNDLE``).  In a
development checkout they live under the git-ignored ``models/`` directory:
``models/sizing/<bundle>`` and ``models/classification/<bundle>``.

Layout
------
schema          shared predictor names/dtypes, status and population codes (no deps)
features        shared eligibility and 47/55-predictor design matrices (numpy/scipy)
routing         shared exact instrument -> bundled-probe matching
errors          shared exception types
utils           shared checksum, thread-limit and provenance-signature helpers
combined        one feature pass feeding both products when both are enabled
sizing/         bundle, knn, inference, selection, pipeline, export
classification/ schema, bundle, knn, inference, pipeline, export

The standalone depth-of-field CNN and simulator live in ``projects/dof_correction_model``
and are not part of this package.

Importing :mod:`cops.ml` never imports scikit-learn; it is loaded only with a model.
"""

from importlib import import_module

_EXPORTS = {
    "FEATURE_NAMES": "schema",
    "FAMILIES": "schema",
    "DIAMETER_VARIABLE": "schema",
    "load_bundle_manifest": "sizing.bundle",
    "InstrumentIdentity": "routing",
    "route_instrument": "routing",
    "ProbeMLSizer": "sizing.inference",
    "load_classification_manifest": "classification.bundle",
    "ProbeMLClassifier": "classification.inference",
    "predict_classification_particles": "classification.inference",
    "predict_particles": "sizing.inference",
    "build_design": "features",
    "cast_stored_fields": "features",
    "describe_mask": "features",
    "resolve_particle_diameter_um": "sizing.selection",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
