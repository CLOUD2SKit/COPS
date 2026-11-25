"""Public batch inference: frozen predictors -> per-family log corrections and diameters.

Typical use (outside the COPS pipeline)::

    from cops.ml import load_bundle_manifest, ProbeMLSizer, predict_particles
    manifest = load_bundle_manifest("/path/to/bundle")          # v2 split bundle
    sizer = ProbeMLSizer(manifest, probe="2DS", families=("knn", "rf", "hgb"))
    result = predict_particles(sizer, level1_dataset, image2d, image_len, particle_mask=0)
    result.diameter_um["knn"]       # D_s * exp(y_hat), NaN where status != 0
    result.population               # 0 unsupported, 1 entire-in, 2 center-in edge

``population_mode="split"`` (default) predicts each particle with the model of its
population (entire-in or center-in edge) of the same family; ``"entire_only"`` is the
legacy entire-in-only inference (version-1 or version-2 bundles).

Models are loaded once per :class:`ProbeMLSizer`; batches stream through them in the
calling process, so worker processes never receive the kNN reference sets.  Thread
counts of BLAS/OpenMP (via ``threadpoolctl``) and of random-forest prediction are bounded
by ``n_threads``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .bundle import BundleManifest, load_model
from ..errors import MLConfigurationError
from ..features import (
    DescriptorMemo,
    build_design,
    build_split_design,
    cast_routing_fields,
    cast_stored_fields,
    particle_slice_bounds,
)
from ..schema import (
    DEFAULT_POPULATION_MODE,
    FAMILIES,
    POPULATION_CODE,
    POPULATION_MODES,
    POPULATION_SCHEMA,
    STATUS_NONFINITE_PREDICTION,
    STATUS_PREDICTED,
    SUPPORT_BIT_LOW_SUPPORT,
    SUPPORT_BIT_OUTSIDE_TRAINING,
    SUPPORT_BIT_UNTESTED_TINY,
)
from ..utils import thread_limit

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 20000


class ProbeMLSizer:
    """The requested families of one bundled probe, verified and loaded once.

    Parameters
    ----------
    manifest : BundleManifest
    probe : str
        Bundled probe key (normally from :func:`cops.ml.routing.route_instrument`).
    families : sequence of {"knn", "rf", "hgb"}
    n_threads : int
        Upper bound for BLAS/OpenMP threads and random-forest ``n_jobs``.
    population_mode : {"split", "entire_only"}
        ``split`` loads the entire-in and edge model of every family (a version-2 bundle
        is required; both are loaded and verified even if a file has no edge particles);
        ``entire_only`` loads entire-in models only.

    Raises
    ------
    BundleIntegrityError, MLDependencyError, FeatureSchemaError, MLConfigurationError
        On a missing/corrupt file, checksum mismatch, incompatible runtime, or a bundle
        that cannot serve ``population_mode``.
    """

    def __init__(self, manifest: BundleManifest, probe: str, families, n_threads: int = 1,
                 population_mode: str = DEFAULT_POPULATION_MODE):
        families = tuple(families)
        unknown = [f for f in families if f not in FAMILIES]
        if not families or unknown:
            raise MLConfigurationError(f"families must be a non-empty subset of {FAMILIES}, got {families}")
        if probe not in manifest.instruments:
            raise MLConfigurationError(f"bundle {manifest.name!r} has no instrument {probe!r}")
        if population_mode not in POPULATION_MODES:
            raise MLConfigurationError(f"population_mode must be one of {POPULATION_MODES}, got {population_mode!r}")
        manifest.require_population_mode(population_mode)
        self.manifest = manifest
        self.probe = probe
        self.families = families
        self.population_mode = population_mode
        self.populations = ("entire_in",) if population_mode == "entire_only" else tuple(POPULATION_CODE)
        self.n_threads = int(n_threads)
        self.entries = {(pop, f): manifest.model(f, probe, pop)
                        for pop in self.populations for f in families}
        with thread_limit(self.n_threads):
            self.models = {key: load_model(e, manifest, n_threads=self.n_threads)
                           for key, e in self.entries.items()}
        logger.info("Loaded ML models %s for probe %s from bundle %s (%s)",
                    ", ".join(e.name for e in self.entries.values()), probe, manifest.name,
                    population_mode)

    def predict_log_correction(self, X: np.ndarray, population: str = "entire_in") -> dict[str, np.ndarray]:
        """``y_hat`` per family for a finite design matrix of ``population`` (float64).

        ``X`` has shape ``(m, 47)`` for ``entire_in`` and ``(m, 55)`` for ``edge``.
        """
        if population not in self.populations:
            raise MLConfigurationError(f"population {population!r} is not loaded ({self.population_mode} mode)")
        n_features = len(POPULATION_SCHEMA[population][1])
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != n_features:
            raise MLConfigurationError(f"{population} design matrix must have shape (m, {n_features}), got {X.shape}")
        out = {}
        with thread_limit(self.n_threads):
            for f in self.families:
                model = self.models[(population, f)]
                out[f] = (np.asarray(model.predict(X), dtype=np.float64) if X.shape[0]
                          else np.empty(0, dtype=np.float64))
        return out


@dataclass
class ParticlePredictions:
    """Per-particle ML outputs for all ``n`` particles of a probe group.

    ``y_hat[f]`` (float64) and ``diameter_um[f] = D_s * exp(y_hat)`` (float64, um) are NaN
    unless ``status[f] == 0``; ``status[f]`` is a uint8 code from :mod:`cops.ml.schema`;
    ``support_flag`` (uint8 bit field) marks tiny/low-support/out-of-training ``N_s``.
    ``population`` (uint8 ``ml_population`` code) is set in split mode only (``None`` in
    entire-only mode).
    """
    y_hat: dict = field(default_factory=dict)
    diameter_um: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    support_flag: np.ndarray | None = None
    population: np.ndarray | None = None


def mixed_predictions(pred: ParticlePredictions, entire_family: str, edge_family: str
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(y_hat, diameter_um, status)`` of the mixed selection (split mode).

    Entire-in rows take ``entire_family``'s values, edge rows ``edge_family``'s.  Rows of
    no population carry a status that precedes any model (identical for every family).
    """
    if pred.population is None:
        raise MLConfigurationError("mixed-family selection requires split-population predictions")
    edge = pred.population == POPULATION_CODE["edge"]
    y = np.where(edge, pred.y_hat[edge_family], pred.y_hat[entire_family])
    d = np.where(edge, pred.diameter_um[edge_family], pred.diameter_um[entire_family])
    st = np.where(edge, pred.status[edge_family], pred.status[entire_family]).astype(np.uint8)
    return y, d, st


def support_flags(n_s: np.ndarray, manifest: BundleManifest, probe: str,
                  population: str = "entire_in") -> np.ndarray:
    """``ml_support_flag`` bits for stored ``N_s`` (pixels); never alters predictions.

    The probe's regimes are read from the bundle: ``N_s`` reporting bins of the source
    study without held-out evaluation (single-pixel images) or with fewer held-out
    mask groups than the study's own interval criterion in some category; plus the
    probe's training ``N_s`` range.  See :data:`cops.ml.schema.SUPPORT_FLAG_MEANINGS`.
    """
    n_s = np.asarray(n_s, dtype=np.float64)
    flag = np.zeros(n_s.size, dtype=np.uint8)
    bits = {"untested_tiny_n_s": SUPPORT_BIT_UNTESTED_TINY,
            "low_support_n_s": SUPPORT_BIT_LOW_SUPPORT}
    spec = manifest.support(probe, population)
    with np.errstate(invalid="ignore"):
        for regime in spec.get("support_regimes", []):
            bit = bits[regime["name"]]
            sel = (n_s >= regime["n_s_min_px"]) & (n_s < regime["n_s_max_px"])
            flag[sel] |= bit
        lo, hi = spec["training_n_s_range_px"]
        flag[(n_s < lo) | (n_s > hi)] |= SUPPORT_BIT_OUTSIDE_TRAINING
    return flag


def new_particle_predictions(sizer: ProbeMLSizer, n: int) -> ParticlePredictions:
    """Allocate particle-aligned sizing outputs for batched inference."""
    out = ParticlePredictions()
    for family in sizer.families:
        out.y_hat[family] = np.full(n, np.nan, dtype=np.float64)
        out.status[family] = np.zeros(n, dtype=np.uint8)
    if sizer.population_mode == "split":
        out.population = np.zeros(n, dtype=np.uint8)
    return out


def predict_particle_batch(sizer: ProbeMLSizer, out: ParticlePredictions, batch) -> None:
    """Predict and store one pre-built :mod:`cops.ml.features` design batch."""
    rows = np.asarray(batch.rows, dtype=np.int64)
    split = sizer.population_mode == "split"
    if split:
        out.population[rows] = batch.population
        parts = [(population,
                  (batch.status == STATUS_PREDICTED) & (batch.population == code), X)
                 for (population, code), X in zip(
                     POPULATION_CODE.items(), (batch.X_entire, batch.X_edge))]
    else:
        parts = [("entire_in", batch.status == STATUS_PREDICTED, batch.X)]
    predicted = {family: np.full(rows.size, np.nan) for family in sizer.families}
    for population, use, X in parts:
        values = sizer.predict_log_correction(X[use], population)
        for family in sizer.families:
            predicted[family][use] = values[family]
    eligible = batch.status == STATUS_PREDICTED
    for family in sizer.families:
        status = batch.status.copy()
        values = predicted[family]
        bad = eligible & ~np.isfinite(values)
        status[bad] = STATUS_NONFINITE_PREDICTION
        values[bad] = np.nan
        out.y_hat[family][rows] = values
        out.status[family][rows] = status


def finalize_particle_predictions(sizer: ProbeMLSizer, out: ParticlePredictions,
                                  stored) -> ParticlePredictions:
    """Reconstruct diameters and support flags after all feature batches are consumed."""
    d_s = np.asarray(stored["D_s"], dtype=np.float64)
    for family in sizer.families:
        # A finite y_hat can still give an unusable diameter (exp overflow -> inf,
        # underflow -> 0), also after the float32 storage cast of D_s_<family>.  Such
        # rows get the invalid-prediction status and NaN, exactly like a non-finite
        # y_hat; nothing is clipped.
        with np.errstate(over="ignore", under="ignore"):
            diameter = d_s * np.exp(out.y_hat[family])
            diameter32 = diameter.astype(np.float32)
        bad = ((out.status[family] == STATUS_PREDICTED)
               & ~(np.isfinite(diameter32) & (diameter32 > 0)))
        out.status[family][bad] = STATUS_NONFINITE_PREDICTION
        out.y_hat[family][bad] = np.nan
        diameter[bad] = np.nan
        out.diameter_um[family] = diameter
    if sizer.population_mode == "split":
        # Each population's own support metadata; rows of no population get no flag.
        out.support_flag = np.zeros(d_s.size, dtype=np.uint8)
        for population, code in POPULATION_CODE.items():
            selected = out.population == code
            out.support_flag[selected] = support_flags(
                stored["N_s"][selected], sizer.manifest, sizer.probe, population)
    else:
        out.support_flag = support_flags(stored["N_s"], sizer.manifest, sizer.probe)
    return out


def predict_particles(sizer: ProbeMLSizer, level1, image2d: np.ndarray, image_len,
                      particle_mask: int = 0, batch_size: int = DEFAULT_BATCH_SIZE
                      ) -> ParticlePredictions:
    """Predict every particle of one probe group, streaming fixed-size batches.

    Parameters
    ----------
    sizer : ProbeMLSizer
    level1 : mapping / xarray.Dataset
        Typed Level-1 variables, one row per core image in core order.
    image2d : ndarray, shape ``(total_slices, n_diodes)``
        Core image buffer, reshaped as for Level-1 morphology.
    image_len : array-like of int, shape ``(n_particles,)``
        Slices per particle (core ``image_len``).
    particle_mask : int
        Shadow pixel value.
    batch_size : int
        Particles per feature/prediction batch (bounds memory, not results).

    Returns
    -------
    ParticlePredictions
        Arrays aligned with the input particle order (order is never changed).
    """
    split = sizer.population_mode == "split"
    stored = cast_stored_fields(level1, missing_routing_flags=split)
    n = stored["N_s"].size
    routing = cast_routing_fields(level1, n) if split else None
    starts, ends = particle_slice_bounds(image_len)
    if starts.size != n:
        raise MLConfigurationError(f"image_len has {starts.size} particles, Level-1 has {n}")
    out = new_particle_predictions(sizer, n)
    memo = DescriptorMemo()
    for s in range(0, n, int(batch_size)):
        rows = np.arange(s, min(n, s + int(batch_size)), dtype=np.int64)
        if split:
            batch = build_split_design(stored, routing, image2d, starts, ends, rows, particle_mask, memo)
        else:
            batch = build_design(stored, image2d, starts, ends, rows, particle_mask, memo)
        predict_particle_batch(sizer, out, batch)
    return finalize_particle_predictions(sizer, out, stored)
