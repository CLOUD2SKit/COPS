"""Level-1 entry point for both ML products, with one shared feature pass.

:func:`add_level1_ml_outputs` is the single hook COPS Level-1
processing calls.  With only one product enabled it delegates to that product's own
pipeline (:mod:`cops.ml.sizing.pipeline` or :mod:`cops.ml.classification.pipeline`).
With both enabled, one split-population feature batch is built and sent unchanged to the
sizing and classification models.  They keep independent models, scalers, prediction
validation and output reconstruction.  Standalone inference remains available from
:mod:`cops.ml.sizing.inference` and :mod:`cops.ml.classification.inference`.
"""

from __future__ import annotations

import numpy as np

from .classification.inference import (
    ClassificationPredictions,
    ProbeMLClassifier,
    new_classification_predictions,
    predict_classification_batch,
)
from .classification.pipeline import (
    add_level1_ml_classification_outputs,
    check_level1_ml_classification_output_target,
    resolve_ml_classification_context,
)
from .errors import FeatureSchemaError, MLConfigurationError
from .features import (
    DesignBatch,
    DescriptorMemo,
    build_design,
    build_split_design,
    cast_routing_fields,
    cast_stored_fields,
    particle_slice_bounds,
    stored_eligibility_status,
)
from .schema import N_FEATURES, POPULATION_CODE
from .sizing.inference import (
    DEFAULT_BATCH_SIZE,
    ParticlePredictions,
    ProbeMLSizer,
    finalize_particle_predictions,
    new_particle_predictions,
    predict_particle_batch,
)
from .sizing.pipeline import (
    add_level1_ml_sizing_outputs,
    check_level1_ml_sizing_output_target,
    resolve_ml_sizing_context,
)


def _legacy_batch_from_split(stored, split_batch, image2d, starts, ends,
                             particle_mask, memo) -> DesignBatch:
    """Reproduce an entire-only design batch, reusing valid split entire-in rows.

    Legacy sizing predates ``center_in`` routing.  Therefore classifier-unsupported or
    contradictory split rows may still be valid legacy entire-only images.  Only those
    extra legacy-eligible rows are passed to :func:`build_design`; initially ineligible
    legacy rows retain their original stored-field status without reading their masks.
    """
    rows = np.asarray(split_batch.rows, dtype=np.int64)
    sub = {name: np.asarray(values)[rows] for name, values in stored.items()}
    status = stored_eligibility_status(sub)
    initially_eligible = status == 0
    X = np.full((rows.size, N_FEATURES), np.nan, dtype=np.float64)

    # A split batch keeps the entire-in population for empty masks and non-finite
    # predictors.  Reusing those rows preserves those post-feature statuses exactly.
    reuse = initially_eligible & (
        split_batch.population == POPULATION_CODE["entire_in"])
    status[reuse] = split_batch.status[reuse]
    X[reuse] = split_batch.X_entire[reuse]

    extra = initially_eligible & ~reuse
    if extra.any():
        extra_positions = np.flatnonzero(extra)
        built = build_design(stored, image2d, starts, ends, rows[extra_positions],
                             particle_mask, memo)
        status[extra_positions] = built.status
        X[extra_positions] = built.X
    return DesignBatch(rows=rows, X=X, status=status)


def predict_sizing_and_classification(
        sizer: ProbeMLSizer, classifier: ProbeMLClassifier, level1,
        image2d: np.ndarray, image_len, particle_mask: int = 0,
        batch_size: int = DEFAULT_BATCH_SIZE,
        ) -> tuple[ParticlePredictions, ClassificationPredictions]:
    """Predict sizing and classification from one bounded feature-building stream.

    Split-population sizing and classification consume the same 47/55-column matrices.
    In legacy ``entire_only`` sizing mode, the classifier still uses split routing while
    sizing preserves its original strict casts and eligibility independent of
    ``center_in``.  No full-particle feature matrix is retained.
    """
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise MLConfigurationError("batch_size must be positive")

    # Entire-only sizing historically fails on missing routing flag values before the
    # classifier runs.  A successful strict cast is also exactly the classifier's cast,
    # so one stored-field cast serves both consumers.  Split mode retains missing-value
    # routing semantics.
    split_sizing = sizer.population_mode == "split"
    stored = cast_stored_fields(level1, missing_routing_flags=split_sizing)
    n = stored["N_s"].size
    routing = cast_routing_fields(level1, n)
    starts, ends = particle_slice_bounds(image_len)
    if starts.size != n:
        raise MLConfigurationError(
            f"image_len has {starts.size} particles, Level-1 has {n}")

    sizing = new_particle_predictions(sizer, n)
    classification = new_classification_predictions(classifier, n)
    memo = DescriptorMemo()
    for start in range(0, n, batch_size):
        rows = np.arange(start, min(n, start + batch_size), dtype=np.int64)
        split_batch = build_split_design(
            stored, routing, image2d, starts, ends, rows, particle_mask, memo)
        predict_classification_batch(classifier, classification, split_batch)
        if split_sizing:
            sizing_batch = split_batch
        else:
            sizing_batch = _legacy_batch_from_split(
                stored, split_batch, image2d, starts, ends, particle_mask, memo)
        predict_particle_batch(sizer, sizing, sizing_batch)
    return (finalize_particle_predictions(sizer, sizing, stored), classification)


def add_level1_ml_outputs(ds, images, cfg, instrument):
    """Add optional sizing/classification outputs, sharing features when both are on."""
    if not (cfg.ml.enabled and cfg.classification.enabled):
        ds = add_level1_ml_sizing_outputs(ds, images, cfg, instrument)
        return add_level1_ml_classification_outputs(ds, images, cfg, instrument)

    # Preserve both existing stale-output guards before loading models, building
    # features or mutating the dataset.
    check_level1_ml_sizing_output_target(ds)
    check_level1_ml_classification_output_target(ds)

    sizing_manifest, sizing_probe = resolve_ml_sizing_context(cfg, instrument)
    classification_manifest, classification_probe = resolve_ml_classification_context(cfg, instrument)
    image2d = np.asarray(images["image"].values).reshape(-1, int(instrument.n_diodes))
    # Sizing ran first before this shared path existed, so retain its exception type and
    # message for a grey-level core buffer.
    if image2d.size and (image2d.min() < 0 or image2d.max() > 1):
        raise FeatureSchemaError("ML size correction requires binary (0/1) core images")

    sizer = ProbeMLSizer(
        sizing_manifest, sizing_probe, cfg.ml.families,
        n_threads=cfg.ml.n_threads, population_mode=cfg.ml.population_mode)
    classifier = ProbeMLClassifier(
        classification_manifest, classification_probe, cfg.classification.families,
        n_threads=cfg.classification.n_threads)
    sizing, classification = predict_sizing_and_classification(
        sizer, classifier, ds, image2d, images["image_len"].values,
        particle_mask=cfg.image.particle_mask,
        batch_size=min(int(cfg.ml.batch_size), int(cfg.classification.batch_size)))

    ds = add_level1_ml_sizing_outputs(
        ds, images, cfg, instrument,
        predictions=(sizing_manifest, sizing_probe, sizer, sizing))
    return add_level1_ml_classification_outputs(
        ds, images, cfg, instrument,
        predictions=(classification_manifest, classification_probe, classifier,
                     classification))
