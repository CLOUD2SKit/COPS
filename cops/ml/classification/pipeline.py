"""COPS integration of classification: Level-1 outputs, phase selection and reuse guards.

Level-1 calls :func:`add_level1_ml_classification_outputs` (via :mod:`cops.ml.combined`)
before bulk/phase calculations.  Bulk processing reads the selected family's phase with
:func:`selected_ml_phase`; the ``check_*`` functions refuse cached outputs whose bundle,
families, phase method or diameter selection differ from the request.

Bundle and model code is imported only for enabled inference, so selection and reuse
checks need no scikit-learn.  Unsupported images retain phase 0 (unknown); scores are
uncalibrated synthetic-model outputs.
"""
from __future__ import annotations

import json

import numpy as np

from ..errors import MLConfigurationError, StaleOutputError
# Cached liquid/ice mass and PSD products also depend on the selected diameter, so the
# reuse guards compare the sizing diameter-selection record (written by sizing.selection).
from ..sizing.selection import SELECTION_SIGNATURE_ATTR
from ..utils import put_level1_variable, signature
from .schema import (CLASS_NAMES, CLASS_VARIABLE, FAMILIES, ICE_PHASE_PROBABILITY_VARIABLE,
                     PHASE_VARIABLE, POPULATION_VARIABLE, PROBABILITY_VARIABLE,
                     STATUS_VARIABLE)

OUTPUTS_ATTR = "ml_classification_outputs"
OUTPUTS_SIGNATURE_ATTR = "ml_classification_outputs_signature"
PHASE_ATTR = "phase_selection"
PHASE_SIGNATURE_ATTR = "phase_selection_signature"
ML_PHASE_METHODS = {f"ml_{f}": f for f in FAMILIES}  # phase_method -> classifier family


def _load(attrs, key):
    value = attrs.get(key)
    try:
        return json.loads(value) if value else None
    except (TypeError, ValueError) as exc:
        raise StaleOutputError(f"invalid {key} provenance") from exc


def has_ml_classification_provenance(attrs):
    """Whether ``attrs`` record classification outputs or an ML phase selection."""
    return (OUTPUTS_ATTR in attrs or PHASE_SIGNATURE_ATTR in attrs
            or attrs.get("phase_method") in ML_PHASE_METHODS)


def resolve_ml_classification_context(cfg, instrument):
    """Load the configured classification bundle and route ``instrument`` to its probe."""
    from .bundle import load_classification_manifest
    from ..routing import route_instrument
    manifest = load_classification_manifest(cfg.classification.bundle_path)
    probe = route_instrument(instrument, manifest, cfg.classification.model_probe)
    return manifest, probe


def _outputs_record(cfg, manifest, probe):
    """What determines the stored classification outputs (thread/batch settings excluded)."""
    return {"bundle_manifest_sha256": manifest.manifest_sha256,
            "probe": probe, "families": list(cfg.classification.families),
            "particle_mask": cfg.image.particle_mask,
            "target": "synthetic_source_category", "class_order": list(CLASS_NAMES),
            "phase_rule": "liquid if p_drops >= p_columns + p_ice else ice"}


def phase_record(image, outputs):
    """Scientific identity of selected phase, excluding execution-only settings."""
    method = image.phase_method
    record = {"method": method}
    if method in ML_PHASE_METHODS:
        family = ML_PHASE_METHODS[method]
        if outputs is None or family not in outputs.get("families", ()):
            raise MLConfigurationError(f"{method} needs matching Level-1 classification outputs")
        record.update({"classification": outputs, "family": family,
                       "unsupported_phase": "unknown", "temperature_policy": "not_used"})
    elif method == "soda2_roundness":
        record.update({"roundness_mode": image.phase_roundness_mode,
                       "area_ratio_floor": float(image.phase_area_ratio_floor),
                       "max_liquid_diameter_mm": float(image.phase_max_liquid_diameter_mm),
                       "size_rule_diodes": int(image.phase_size_rule_diodes)})
    elif method != "none":
        raise MLConfigurationError(f"unknown phase method {method!r}")
    return record


def phase_record_from_attrs(attrs):
    """Rebuild the phase record from Level-1 attributes (defaults match the INI defaults)."""
    from types import SimpleNamespace
    image = SimpleNamespace(
        phase_method=attrs.get("phase_method", "soda2_roundness"),
        phase_roundness_mode=attrs.get("phase_roundness_mode", "standard"),
        phase_area_ratio_floor=attrs.get("phase_area_ratio_floor", 0.40),
        phase_max_liquid_diameter_mm=attrs.get("phase_max_liquid_diameter_mm", 6.0),
        phase_size_rule_diodes=attrs.get("phase_size_rule_diodes", 10))
    return phase_record(image, _load(attrs, OUTPUTS_ATTR))


def phase_attrs(record):
    """Dataset attributes storing a phase record and its signature."""
    return {PHASE_ATTR: json.dumps(record, sort_keys=True), PHASE_SIGNATURE_ATTR: signature(record)}


def requested_ml_classification_records(cfg, instrument, level):
    """Return ``(outputs, phase)`` records this request would write at ``level``."""
    outputs = None
    if cfg.classification.enabled:
        manifest, probe = resolve_ml_classification_context(cfg, instrument)
        outputs = _outputs_record(cfg, manifest, probe)
    record = phase_record(cfg.image, outputs)
    if level == "level-1" and cfg.image.applyLevel1BulkAndQC != 1:
        record = None
    return outputs, record


def preflight_ml_classification(cfg, instrument):
    """Load, route and checksum-verify enabled classifiers before any output is written."""
    if not cfg.classification.enabled:
        return
    from .bundle import verify_classification_models
    manifest, probe = resolve_ml_classification_context(cfg, instrument)
    verify_classification_models(manifest, probe, cfg.classification.families)


def check_level1_ml_classification_output_target(ds):
    """Reject datasets whose existing bulk/phase arrays would become stale."""
    if any(v in ds for v in ("particle_phase", "particle_mass", "particle_mass_liquid")):
        raise MLConfigurationError("classification must run before Level-1 bulk/phase calculations")


def add_level1_ml_classification_outputs(ds, images, cfg, instrument,
                                         *, predictions=None):
    """Add per-family class probabilities, class, phase and status to Level-1 ``ds``.

    Must run before Level-1 bulk/phase calculations.  ``predictions`` is an optional
    ``(manifest, probe, classifier, ClassificationPredictions)`` tuple already computed by
    :func:`cops.ml.combined.add_level1_ml_outputs`; when given, no
    bundle is loaded and no features are built here.
    """
    if not cfg.classification.enabled:
        return ds
    check_level1_ml_classification_output_target(ds)
    if predictions is None:
        from .inference import ProbeMLClassifier, predict_classification_particles
        manifest, probe = resolve_ml_classification_context(cfg, instrument)
        classifier = ProbeMLClassifier(manifest, probe, cfg.classification.families,
                                       n_threads=cfg.classification.n_threads)
        image2d = np.asarray(images["image"].values).reshape(-1, int(instrument.n_diodes))
        if image2d.size and (image2d.min() < 0 or image2d.max() > 1):
            raise MLConfigurationError("ML classification requires binary 0/1 core images")
        pred = predict_classification_particles(
            classifier, ds, image2d, images["image_len"].values,
            particle_mask=cfg.image.particle_mask, batch_size=cfg.classification.batch_size)
    else:
        manifest, probe, classifier, pred = predictions
    for family in cfg.classification.families:
        proba = pred.probabilities[family]
        for i, category in enumerate(CLASS_NAMES):
            put_level1_variable(ds, PROBABILITY_VARIABLE[family][category], proba[:, i])
        put_level1_variable(ds, ICE_PHASE_PROBABILITY_VARIABLE[family], proba[:, 1] + proba[:, 2])
        put_level1_variable(ds, CLASS_VARIABLE[family], pred.source_class[family])
        put_level1_variable(ds, PHASE_VARIABLE[family], pred.phase[family])
        put_level1_variable(ds, STATUS_VARIABLE[family], pred.status[family])
    put_level1_variable(ds, POPULATION_VARIABLE, pred.population)
    record = _outputs_record(cfg, manifest, probe)
    ds.attrs.update({OUTPUTS_ATTR: json.dumps(record, sort_keys=True),
                     OUTPUTS_SIGNATURE_ATTR: signature(record),
                     "ml_classification_training_note": "Synthetic workshop source categories; "
                     "uncalibrated scores; no natural-cloud phase or detailed-habit validation."})
    ds.attrs.update(cfg.classification.attrs_for_dataset())
    return ds


def selected_ml_phase(ds, method):
    """Read selected phase without refitting, loading a model, or requiring core images."""
    family = ML_PHASE_METHODS.get(method)
    if family is None:
        raise MLConfigurationError(f"not an ML phase method: {method!r}")
    produced = _load(ds.attrs, OUTPUTS_ATTR)
    if produced is None or family not in produced.get("families", ()):
        raise MLConfigurationError(f"{method} needs matching Level-1 classification provenance; reprocess Level-1")
    names = (PHASE_VARIABLE[family], STATUS_VARIABLE[family])
    if any(name not in ds for name in names):
        raise MLConfigurationError(f"{method} needs {names}; reprocess Level-1 with classification enabled")
    phase = np.asarray(ds[names[0]].values)
    status = np.asarray(ds[names[1]].values)
    n = ds.sizes.get("particle", 0)
    if phase.shape != (n,) or status.shape != (n,) or not np.isin(phase, [0, 1, 2]).all():
        raise MLConfigurationError("ML phase/status must be valid particle-aligned arrays")
    if not np.isfinite(status).all() or np.any((status == 0) & (phase == 0)):
        raise MLConfigurationError("invalid successful ML phase prediction")
    return np.where(status == 0, phase, 0).astype(np.int8)


def check_existing_ml_classification(attrs, outputs, phase, where, diameter_selection=None):
    """Refuse to skip a Level-1 group whose classification/phase/diameter records differ."""
    if not (outputs is not None or has_ml_classification_provenance(attrs)
            or (phase and phase.get("method") in ML_PHASE_METHODS)):
        return
    if attrs.get(OUTPUTS_SIGNATURE_ATTR) != signature(outputs) \
            or attrs.get(PHASE_SIGNATURE_ATTR) != signature(phase):
        raise StaleOutputError(f"{where}: classification outputs or phase selection differ; write a fresh output file")
    # Classifier phase is morphology-only, but cached mass/velocity/PSD products also
    # depend on diameter. The sizing guard deliberately keeps legacy native skips;
    # classifier-enabled output must enforce this dependency even for choices 1-7.
    if attrs.get(SELECTION_SIGNATURE_ATTR) != signature(diameter_selection):
        raise StaleOutputError(f"{where}: classification bulk products use a different diameter selection; write a fresh output file")


def check_ml_classification_level2_inputs(attrs, has_cached_phase, outputs, phase, where):
    """Refuse Level-2 processing of Level-1 data classified or phased differently."""
    involved = outputs is not None or has_ml_classification_provenance(attrs) or phase.get("method") in ML_PHASE_METHODS
    if not involved:
        return
    if attrs.get(OUTPUTS_SIGNATURE_ATTR) != signature(outputs):
        raise StaleOutputError(f"{where}: Level-1 classification bundle/families/schema differ; reprocess Level-1")
    if has_cached_phase and attrs.get(PHASE_SIGNATURE_ATTR) != signature(phase):
        raise StaleOutputError(f"{where}: cached phase/liquid products use a different phase selection; reprocess Level-1")


def check_cached_phase(ds, where="dataset"):
    """Protect direct Level-2 callers as well as the SPIF processing entrypoint."""
    if not has_ml_classification_provenance(ds.attrs):
        return
    requested = phase_record_from_attrs(ds.attrs)
    cached = any(v in ds for v in ("particle_phase", "particle_mass_liquid", "particle_vt_liquid", "particle_pr_liquid"))
    recorded = ds.attrs.get(PHASE_SIGNATURE_ATTR)
    if cached and recorded != signature(requested):
        raise StaleOutputError(f"{where}: cached phase/liquid products do not match the requested phase selection")
