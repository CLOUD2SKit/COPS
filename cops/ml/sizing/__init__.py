"""Optional ML size correction of the COPS diameter ``D_s`` (``[ml_sizing]``).

Reads a sizing bundle (``bundle_manifest.json``; local copies are kept under
``models/sizing/``, e.g. ``models/sizing/jeju_entire_in_edge_v1``) and predicts, per particle and
family (kNN/RF/HGB), ``log(D_true / D_s)``.  Level-1 stores ``D_s_<family>``; with
``diameter_choice`` 8-11 the selected ML diameter drives bulk/QC and Level-2 PSDs.
See ``cops/ml/sizing/README.md``.

Modules
-------
bundle      manifest (v1 entire-in / v2 split), checksums, runtime checks, model loading
knn         tie-inclusive category-weighted kNN regressor runtime
inference   batch prediction: shared predictors -> per-family corrections and diameters
selection   ``diameter_choice`` -> selected diameter, output provenance signatures
pipeline    COPS Level-1 hook (``add_level1_ml_sizing_outputs``) and preflight checks
export      ``python -m cops.ml.sizing.export``: build a bundle from the frozen studies

Predictors, eligibility and instrument routing are shared with classification and live
one level up (:mod:`cops.ml.features`, :mod:`cops.ml.schema`, :mod:`cops.ml.routing`).
"""
