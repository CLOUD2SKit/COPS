"""Optional ML source-category classification and derived phase (``[ml_classification]``).

Reads a classification bundle (``classification_manifest.json``; local copies are kept
under ``models/classification/``, e.g. ``models/classification/jeju_phase_shape_entire_in_edge_v1``)
and predicts, per particle and family (kNN/RF/HGB), probabilities of the synthetic source
categories ``drops``/``columns``/``ice``.  Liquid/ice phase is derived from them.  Scores
are diagnostic unless ``phase_method = ml_knn/ml_rf/ml_hgb`` selects ML phase for bulk
products.  See ``cops/ml/classification/README.md``.

Modules
-------
schema      Level-1 variable names and class/phase codes (no dependencies)
bundle      manifest validation, checksums, runtime checks, model loading
knn         portable weighted-kNN classifier runtime (numeric ``.npz`` state)
inference   batch prediction: shared predictors -> class probabilities and phase
pipeline    COPS Level-1 hook, phase selection and output-reuse checks
export      ``python -m cops.ml.classification.export``: build a bundle from frozen runs

Classification uses the same predictors and routing as sizing (:mod:`cops.ml.features`,
:mod:`cops.ml.schema`, :mod:`cops.ml.routing`); :mod:`cops.ml.combined` builds them once
when both are enabled.  Importing this package does not import scikit-learn.
"""

from importlib import import_module

# Public API, resolved lazily so importing the package (e.g. for ``.schema``) stays cheap.
_EXPORTS = {
    "load_classification_manifest": "bundle",
    "ProbeMLClassifier": "inference",
    "predict_classification_particles": "inference",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
