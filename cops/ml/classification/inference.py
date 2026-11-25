"""Per-particle batch classification: Level-1 + masks -> source probabilities and phase.

Classification is separate from ML size correction.  It reuses the shared 47/55-feature
builders and split-population routing (:mod:`cops.ml.features`), reads its own manifest
(:mod:`cops.ml.classification.bundle`) and returns three-class source probabilities
(``drops``/``columns``/``ice``) plus derived liquid/ice phase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..errors import FeatureSchemaError, MLConfigurationError
from ..features import (DescriptorMemo, build_split_design, cast_routing_fields,
                        cast_stored_fields, particle_slice_bounds)
from ..schema import (POPULATION_CODE, POPULATION_SCHEMA, POPULATIONS,
                      STATUS_NONFINITE_PREDICTION, STATUS_PREDICTED)
from ..utils import thread_limit
from .bundle import ClassificationManifest, load_model, verify_classification_models

DEFAULT_BATCH_SIZE = 20000


class ProbeMLClassifier:
    """All requested classification families for one probe and both populations."""

    def __init__(self, manifest: ClassificationManifest, probe: str, families,
                 n_threads: int = 1):
        if int(n_threads) <= 0:
            raise MLConfigurationError("n_threads must be positive")
        self.manifest = manifest
        self.probe = probe
        self.families = tuple(families)
        self.n_threads = int(n_threads)
        verify_classification_models(manifest, probe, self.families)
        self.entries = {(population, family): manifest.model(family, probe, population)
                        for population in POPULATIONS for family in self.families}
        with thread_limit(self.n_threads):
            self.models = {key: load_model(entry, manifest, self.n_threads)
                           for key, entry in self.entries.items()}

    def predict_proba(self, X, population: str = "entire_in") -> dict[str, np.ndarray]:
        if population not in POPULATIONS:
            raise MLConfigurationError(f"unknown classification population {population!r}")
        n_features = len(POPULATION_SCHEMA[population][1])
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != n_features:
            raise MLConfigurationError(
                f"{population} classification matrix must have shape (m, {n_features}), got {X.shape}")
        if not np.isfinite(X).all():
            raise FeatureSchemaError("classification design matrix must be finite")
        with thread_limit(self.n_threads):
            return {family: (np.asarray(self.models[(population, family)].predict_proba(X),
                                        dtype=np.float64)
                             if len(X) else np.empty((0, 3), dtype=np.float64))
                    for family in self.families}


@dataclass
class ClassificationPredictions:
    """Particle-aligned outputs per family: probabilities (n, 3), class, phase, status."""

    probabilities: dict = field(default_factory=dict)
    source_class: dict = field(default_factory=dict)
    phase: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    population: np.ndarray | None = None


def new_classification_predictions(classifier: ProbeMLClassifier,
                                   n: int) -> ClassificationPredictions:
    """Allocate particle-aligned classification outputs for batched inference."""
    out = ClassificationPredictions(population=np.zeros(n, dtype=np.uint8))
    for family in classifier.families:
        out.probabilities[family] = np.full((n, 3), np.nan, dtype=np.float64)
        out.source_class[family] = np.zeros(n, dtype=np.uint8)
        out.phase[family] = np.zeros(n, dtype=np.int8)
        out.status[family] = np.zeros(n, dtype=np.uint8)
    return out


def predict_classification_batch(classifier: ProbeMLClassifier,
                                 out: ClassificationPredictions, batch) -> None:
    """Predict and store one pre-built split-population feature batch."""
    rows = np.asarray(batch.rows, dtype=np.int64)
    out.population[rows] = batch.population
    predicted = {family: np.full((rows.size, 3), np.nan, dtype=np.float64)
                 for family in classifier.families}
    for population, code, X in (
            ("entire_in", POPULATION_CODE["entire_in"], batch.X_entire),
            ("edge", POPULATION_CODE["edge"], batch.X_edge)):
        use = (batch.status == STATUS_PREDICTED) & (batch.population == code)
        values = classifier.predict_proba(X[use], population)
        for family in classifier.families:
            predicted[family][use] = values[family]
    eligible = batch.status == STATUS_PREDICTED
    for family in classifier.families:
        probabilities = predicted[family]
        valid = (np.isfinite(probabilities).all(axis=1)
                 & (probabilities >= 0).all(axis=1)
                 & np.isclose(probabilities.sum(axis=1), 1.0,
                              rtol=1e-7, atol=1e-10))
        bad = eligible & ~valid
        status = batch.status.copy()
        status[bad] = STATUS_NONFINITE_PREDICTION
        probabilities[bad] = np.nan
        good = eligible & valid
        out.probabilities[family][rows] = probabilities
        out.status[family][rows] = status
        out.source_class[family][rows[good]] = (
            np.argmax(probabilities[good], axis=1).astype(np.uint8) + 1)
        liquid = probabilities[good, 0] >= probabilities[good, 1] + probabilities[good, 2]
        out.phase[family][rows[good]] = np.where(liquid, 1, 2).astype(np.int8)


def predict_classification_particles(classifier: ProbeMLClassifier, level1,
                                     image2d: np.ndarray, image_len,
                                     particle_mask: int = 0,
                                     batch_size: int = DEFAULT_BATCH_SIZE
                                     ) -> ClassificationPredictions:
    """Classify particles in bounded batches with the shared routing, eligibility and features."""
    if int(batch_size) <= 0:
        raise MLConfigurationError("batch_size must be positive")
    stored = cast_stored_fields(level1, missing_routing_flags=True)
    n = stored["N_s"].size
    routing = cast_routing_fields(level1, n)
    starts, ends = particle_slice_bounds(image_len)
    if starts.size != n:
        raise MLConfigurationError(f"image_len has {starts.size} particles, Level-1 has {n}")
    out = new_classification_predictions(classifier, n)
    memo = DescriptorMemo()
    for start in range(0, n, int(batch_size)):
        rows = np.arange(start, min(n, start + int(batch_size)), dtype=np.int64)
        batch = build_split_design(stored, routing, image2d, starts, ends, rows,
                                   particle_mask, memo)
        predict_classification_batch(classifier, out, batch)
    return out

