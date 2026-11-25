"""Eligibility and the frozen 47/55-predictor design matrices from Level-1 data and masks.

Shared by ML sizing and classification: both consume the same matrices.  This module
reproduces, formula for formula, the predictors the bundled models were fitted on (source study ``jeju_probe_ml_gmd``: ``features.py`` and ``masks.py``).  It
depends only on numpy and scipy; nothing here touches a model.

Conventions
-----------
* **Mask.** A particle image is the ``(n_slices, n_diodes)`` block of the core image
  buffer (rows = slices along the flight direction, columns = diodes).  The shadow mask
  is ``image == particle_mask`` (COPS writes shadowed pixels as ``0``).  Axes are kept as
  stored -- never transposed -- because the row/column profiles, moment correlation and
  height/width predictors are orientation dependent.
* **Crop.** Mask descriptors are computed on the bounding-box crop of the shadow pixels,
  exactly as in training; they are therefore translation invariant.
* **Stored descriptors.** Level-1 values are first cast to their storage dtype
  (:data:`cops.ml.schema.STORED_FIELD_DTYPES`, the dtype written to NetCDF and read during
  training) and only then promoted to float64; all arithmetic is float64.  ``N_s`` and
  ``D_s`` are the stored minimum-enclosing-circle values and are never recomputed.
* **No switches.** The recipe needs no rectangle/ellipse option (``iRectEllipse``) and no
  Korolev, habit or reject-code input.

Split populations
-----------------
:func:`build_split_design` routes every particle to the entire-in or the center-in edge
population from its stored ``all_in``/``center_in``/``ParticleTouchingEdge`` flags and
builds the 47 entire-in predictors or the 55 edge predictors (the 47 plus
:data:`~cops.ml.schema.EDGE_FEATURE_NAMES` from source ``jeju_probe_ml_edge``
``edge_features.py``).  The edge descriptors use the *uncropped* mask, because cropping
loses where the image meets the array edge.  An end-diode span is first-to-last shadow
position on that diode (COPS ``calculate_length_for_each_diode``), not the longest
contiguous run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import FeatureSchemaError
from .schema import (
    EDGE_ALL_FEATURE_NAMES,
    EDGE_FEATURE_NAMES,
    FEATURE_NAMES,
    MASK_FEATURE_NAMES,
    N_EDGE_FEATURES,
    N_FEATURES,
    POPULATION_EDGE,
    POPULATION_ENTIRE_IN,
    POPULATION_UNSUPPORTED,
    SPLIT_ROUTING_FIELD_DTYPES,
    STATUS_CONTRADICTORY_FLAGS,
    STATUS_EMPTY_MASK,
    STATUS_INCOMPLETE_IMAGE,
    STATUS_INVALID_STORED_SIZE,
    STATUS_NONFINITE_PREDICTOR,
    STATUS_PREDICTED,
    STATUS_TOUCHING_EDGE,
    STATUS_UNSUPPORTED_POPULATION,
    STORED_FIELD_DTYPES,
)

_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
_N_PROFILE_POINTS = 8


# ----------------------------------------------------------------------------------------
# Stored Level-1 descriptors
# ----------------------------------------------------------------------------------------
#: Stored flags whose *missing* row values (NaN) split routing reports per particle.
ROUTING_FLAG_FIELDS = ("all_in", "ParticleTouchingEdge")


def cast_stored_fields(level1: Mapping, missing_routing_flags: bool = False) -> dict[str, np.ndarray]:
    """Return the Level-1 fields the recipe needs, cast to their frozen storage dtypes.

    Parameters
    ----------
    level1 : mapping of name -> array-like, shape ``(n_particles,)``
        Typed COPS Level-1 variables (an ``xarray.Dataset`` works).  Every key of
        :data:`~cops.ml.schema.STORED_FIELD_DTYPES` must be present.
    missing_routing_flags : bool
        Split mode only: a missing (non-finite) ``all_in``/``ParticleTouchingEdge`` row
        value becomes ``-1``, which :func:`route_populations` reports as contradictory
        flags for that particle instead of failing the whole group.  Finite values that
        the storage dtype cannot represent still raise.  Entire-only (legacy) inference
        keeps the strict cast.

    Returns
    -------
    dict of name -> ndarray, shape ``(n_particles,)``, in the storage dtype.

    Raises
    ------
    FeatureSchemaError
        A field is missing, has the wrong length, or an integer field holds values that
        its storage dtype cannot represent exactly (a lossy cast would invent data).
    """
    out: dict[str, np.ndarray] = {}
    n = None
    for name, dtype in STORED_FIELD_DTYPES.items():
        if name not in level1:
            raise FeatureSchemaError(f"Level-1 field {name!r} required by the ML recipe is missing")
        raw = np.asarray(getattr(level1[name], "values", level1[name]))
        if raw.ndim != 1:
            raise FeatureSchemaError(f"Level-1 field {name!r} must be 1-D, got shape {raw.shape}")
        n = raw.size if n is None else n
        if raw.size != n:
            raise FeatureSchemaError(f"Level-1 field {name!r} has {raw.size} values, expected {n}")
        if np.issubdtype(np.dtype(dtype), np.integer):
            if missing_routing_flags and name in ROUTING_FLAG_FIELDS and raw.dtype.kind == "f":
                raw = np.where(np.isfinite(raw), raw, -1.0)
            cast = raw.astype(dtype)
            same = np.asarray(cast, dtype=np.float64) == np.asarray(raw, dtype=np.float64)
            if not np.all(same):
                raise FeatureSchemaError(
                    f"Level-1 field {name!r} is not representable as {np.dtype(dtype)}")
        else:
            # Rounding a float64 value to float32 here is intended: it reproduces the
            # value the training pipeline read back from the NetCDF file.
            cast = raw.astype(dtype)
        out[name] = cast
    return out


def cast_routing_fields(level1: Mapping, n: int) -> dict[str, np.ndarray]:
    """Split-mode routing fields (``center_in``) cast to their storage dtype.

    A missing *variable* is a schema error.  A missing *value* (NaN, e.g. a decoded fill
    value) becomes ``-1``, which routing reports as contradictory flags for that particle.
    Finite non-integer values are a schema error, as for the integer fields above.
    """
    out: dict[str, np.ndarray] = {}
    for name, dtype in SPLIT_ROUTING_FIELD_DTYPES.items():
        if name not in level1:
            raise FeatureSchemaError(
                f"Level-1 field {name!r} is required by split-population ML routing "
                "(ml_population_mode = split) but is missing")
        raw = np.asarray(getattr(level1[name], "values", level1[name]))
        if raw.ndim != 1 or raw.size != n:
            raise FeatureSchemaError(f"Level-1 field {name!r} must be 1-D with {n} values, got {raw.shape}")
        val = np.asarray(raw, dtype=np.float64)
        missing = ~np.isfinite(val)
        val = np.where(missing, -1.0, val)
        cast = val.astype(dtype)
        if not np.all(np.asarray(cast, dtype=np.float64) == val):
            raise FeatureSchemaError(f"Level-1 field {name!r} is not representable as {np.dtype(dtype)}")
        out[name] = cast
    return out


def _ratio(num, den) -> np.ndarray:
    """``num / den`` with 0 where the denominator is zero or either term is non-finite.

    Training used this convention (e.g. ``hole_over_edge`` is 0 for a solid particle with
    ``EdgeAtMaxHole == 0``); returning NaN instead would mark valid particles ineligible.
    """
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.zeros(num.shape, dtype=np.float64)
    ok = np.isfinite(num) & np.isfinite(den) & (den != 0)
    out[ok] = num[ok] / den[ok]
    return out


def stored_feature_columns(stored: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The 13 predictors computed from stored descriptors (float64, one value per row).

    ``stored`` must come from :func:`cast_stored_fields` (possibly row-subset).  ``N_s``
    must be positive (guaranteed for eligible rows) because ``log_n_s = log(N_s)``.
    """
    f = {k: np.asarray(stored[k], dtype=np.float64) for k in (
        "N_s", "N_p", "N_t", "MaxHoleDiameter", "EdgeAtMaxHole", "perimeter",
        "PercentShadowArea", "AreaRatioFilled", "ParticleAxisRatio", "ParticleIsHollow")}
    n_s = f["N_s"]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_n_s = np.log(n_s)
    return {
        "log_n_s": log_n_s,
        "np_over_ns": _ratio(f["N_p"], n_s),
        "nt_over_ns": _ratio(f["N_t"], n_s),
        "perimeter_over_ns": _ratio(f["perimeter"], n_s),
        "hole_px": f["MaxHoleDiameter"],
        "hole_over_ns": _ratio(f["MaxHoleDiameter"], n_s),
        "edge_over_ns": _ratio(f["EdgeAtMaxHole"], n_s),
        "hole_over_edge": _ratio(f["MaxHoleDiameter"], f["EdgeAtMaxHole"]),
        "area_ratio_filled": f["AreaRatioFilled"],
        "shadow_fraction": f["PercentShadowArea"] / 100.0,   # stored as a percentage
        "axis_ratio": f["ParticleAxisRatio"],
        # ParticleIsHollow: 0 solid, 1 hollow, 2 split (see cops.variables)
        "flag_hollow": (f["ParticleIsHollow"] == 1).astype(np.float64),
        "flag_split": (f["ParticleIsHollow"] == 2).astype(np.float64),
    }


def ns_ratio_columns(n_s, area_px, bbox_max_px) -> dict[str, np.ndarray]:
    """Mask area and bounding-box size relative to the stored circle diameter ``N_s``.

    ``area_px`` and ``bbox_max_px`` are mask pixel counts (not the stored
    ``area_pixels``); the circle of diameter ``N_s`` has area ``pi (N_s/2)^2``.
    """
    n_s = np.asarray(n_s, dtype=np.float64)
    return {
        "area_ns_ratio": np.asarray(area_px, dtype=np.float64) / (np.pi * (n_s / 2.0) ** 2),
        "bbox_ns_ratio": np.asarray(bbox_max_px, dtype=np.float64) / n_s,
    }


# ----------------------------------------------------------------------------------------
# Mask descriptors
# ----------------------------------------------------------------------------------------
def crop_mask(mask: np.ndarray) -> np.ndarray:
    """Bounding-box crop of a boolean mask; raises ``ValueError`` for an empty mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        raise ValueError("empty mask")
    return mask[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


@dataclass(frozen=True)
class MaskDescriptor:
    """Translation-invariant mask descriptors of one particle.

    ``values`` holds the 32 mask predictors in :data:`~cops.ml.schema.MASK_FEATURE_NAMES`
    order (float64); the integer fields are pixel counts used by the ``N_s`` ratios.
    """
    values: np.ndarray
    area_px: int
    bbox_max_px: int
    n_components: int
    n_holes: int


def describe_mask(mask: np.ndarray) -> MaskDescriptor:
    """32 mask predictors of a non-empty boolean shadow mask (pixel units / dimensionless).

    Reference-simulator conventions reproduced exactly: 8-connected components and holes
    (holes = background enclosed after hole filling), moment lengths
    ``sqrt(12 * eigenvalue + 1)`` (the side of a uniform bar with that variance, so a
    single pixel has length 1), area-equivalent diameters ``sqrt(4 A / pi)``, ``log1p`` of
    lengths and counts, and 8-point linearly interpolated mean row/column occupancy
    profiles of the crop.  Coordinates are crop-relative: identical moments to absolute
    coordinates, and bitwise translation invariant.
    """
    sub = crop_mask(np.asarray(mask, dtype=bool))
    rows, cols = np.nonzero(sub)
    h, w = sub.shape
    area = int(sub.sum())
    filled = ndimage.binary_fill_holes(sub)
    holes = filled & ~sub
    labels, n_comp = ndimage.label(sub, structure=_EIGHT_CONNECTED)
    sizes = np.bincount(labels.ravel())[1:]
    hole_labels, n_holes = ndimage.label(holes, structure=_EIGHT_CONNECTED)
    hole_sizes = np.bincount(hole_labels.ravel())[1:]
    # Population (bias=True) covariance of pixel coordinates; a single pixel has none.
    cov = np.cov(np.vstack((rows, cols)), bias=True) if area > 1 else np.zeros((2, 2))
    minor, major = np.sqrt(12 * np.maximum(np.linalg.eigvalsh(cov), 0) + 1)
    # The 1e-12 floor is the reference implementation's guard for a one-row or
    # one-column mask, whose variance product is exactly zero (correlation -> 0).
    corr = abs(cov[0, 1]) / np.sqrt(max(cov[0, 0] * cov[1, 1], 1e-12))

    def diam(a):
        return np.sqrt(4.0 * a / np.pi)

    lengths = [h, w, diam(area), diam(filled.sum()), major, minor, diam(sizes.max()),
               diam(hole_sizes.max()) if n_holes else 0.0, diam(holes.sum())]
    profiles = []
    for prof in (sub.mean(axis=1), sub.mean(axis=0)):
        profiles.extend(np.interp(np.linspace(0, 1, _N_PROFILE_POINTS),
                                  np.linspace(0, 1, len(prof)), prof))
    values = np.r_[np.log1p(lengths), area / (h * w), holes.sum() / filled.sum(),
                   sizes.max() / area, np.log1p(n_comp), np.log1p(n_holes),
                   corr, minor / major, profiles].astype(np.float64)
    return MaskDescriptor(values=values, area_px=area, bbox_max_px=int(max(h, w)),
                          n_components=int(n_comp), n_holes=int(n_holes))


class DescriptorMemo:
    """Bounded memo of :func:`describe_mask` keyed by the exact cropped mask.

    Descriptors depend only on the cropped mask, so identical silhouettes (very common
    for small OAP images) are computed once.  Results are bit-identical with or without
    the memo; the memo is simply cleared when it reaches ``max_entries``.
    """

    def __init__(self, max_entries: int = 200_000):
        self.max_entries = int(max_entries)
        self._store: dict[tuple, MaskDescriptor] = {}

    def __call__(self, mask: np.ndarray) -> MaskDescriptor:
        sub = crop_mask(mask)
        key = (sub.shape, np.packbits(sub, axis=None).tobytes())
        hit = self._store.get(key)
        if hit is None:
            if len(self._store) >= self.max_entries:
                self._store.clear()
            hit = self._store[key] = describe_mask(sub)
        return hit


# ----------------------------------------------------------------------------------------
# Eligibility and design matrix
# ----------------------------------------------------------------------------------------
def stored_eligibility_status(stored: Mapping[str, np.ndarray]) -> np.ndarray:
    """Per-particle status from stored flags and sizes alone (uint8, ``0`` = continue).

    Complete images only: ``all_in == 1`` and no edge touch.  Stored ``N_s``, ``D_s`` and
    ``area_pixels`` must be finite and positive.  No habit, truth-category or sphericity
    gate is applied: solid, hollow, split and fragmented complete images all remain.
    The first failing check sets the code (see :mod:`cops.ml.schema`).
    """
    n = stored["N_s"].size
    status = np.full(n, STATUS_PREDICTED, dtype=np.uint8)

    def mark(cond, code):
        status[(status == STATUS_PREDICTED) & cond] = code

    mark(np.asarray(stored["all_in"]) != 1, STATUS_INCOMPLETE_IMAGE)
    mark(np.asarray(stored["ParticleTouchingEdge"]) != 0, STATUS_TOUCHING_EDGE)
    sizes_ok = np.ones(n, dtype=bool)
    for name in ("N_s", "D_s", "area_pixels"):
        v = np.asarray(stored[name], dtype=np.float64)
        sizes_ok &= np.isfinite(v) & (v > 0)
    mark(~sizes_ok, STATUS_INVALID_STORED_SIZE)
    return status


@dataclass
class DesignBatch:
    """Design matrix of a batch of particles.

    Attributes
    ----------
    rows : ndarray of int64, shape ``(m,)``
        Particle indices (Level-1 ``particle`` positions) of the batch, in input order.
    X : ndarray of float64, shape ``(m, 47)``
        Predictors in :data:`~cops.ml.schema.FEATURE_NAMES` order; rows whose status is
        not ``0`` are all-NaN and must not be predicted.
    status : ndarray of uint8, shape ``(m,)``
        Eligibility status (``0`` = ready to predict).
    """
    rows: np.ndarray
    X: np.ndarray
    status: np.ndarray


def build_design(stored: Mapping[str, np.ndarray], image2d: np.ndarray,
                 slice_starts: np.ndarray, slice_ends: np.ndarray, rows: np.ndarray,
                 particle_mask: int = 0, memo: DescriptorMemo | None = None) -> DesignBatch:
    """Eligibility and the 47-column design matrix for the particles ``rows``.

    Parameters
    ----------
    stored : mapping
        Output of :func:`cast_stored_fields` for *all* particles (indexed by ``rows``).
    image2d : ndarray, shape ``(total_slices, n_diodes)``
        The core image buffer reshaped exactly as for Level-1 morphology.
    slice_starts, slice_ends : ndarray of int, shape ``(n_particles,)``
        Slice range ``[start, end)`` of every particle in ``image2d``.
    rows : ndarray of int
        Particle indices to process.
    particle_mask : int
        Pixel value that denotes shadow (``ImageProcessingConfig.particle_mask``).
    memo : DescriptorMemo, optional
        Shared descriptor memo (results are identical without it).

    Returns
    -------
    DesignBatch
    """
    rows = np.asarray(rows, dtype=np.int64)
    m = rows.size
    sub = {k: np.asarray(v)[rows] for k, v in stored.items()}
    status = stored_eligibility_status(sub)
    describe = memo if memo is not None else describe_mask
    n_diodes = image2d.shape[1]

    mask_values = np.full((m, len(MASK_FEATURE_NAMES)), np.nan, dtype=np.float64)
    area_px = np.zeros(m, dtype=np.int64)
    bbox_px = np.zeros(m, dtype=np.int64)
    for j in np.flatnonzero(status == STATUS_PREDICTED):
        i = rows[j]
        mask = image2d[slice_starts[i]: slice_ends[i], :] == particle_mask
        if not mask.any():
            status[j] = STATUS_EMPTY_MASK
            continue
        # A complete image cannot occupy the first or last diode; the stored flag should
        # already say so, and this mask check keeps the frozen population definition.
        if mask[:, 0].any() or mask[:, n_diodes - 1].any():
            status[j] = STATUS_TOUCHING_EDGE
            continue
        d = describe(mask)
        mask_values[j] = d.values
        area_px[j] = d.area_px
        bbox_px[j] = d.bbox_max_px

    ok = status == STATUS_PREDICTED
    X = np.full((m, N_FEATURES), np.nan, dtype=np.float64)
    if ok.any():
        okd = {k: v[ok] for k, v in sub.items()}
        cols = {**stored_feature_columns(okd),
                **dict(zip(MASK_FEATURE_NAMES, mask_values[ok].T)),
                **ns_ratio_columns(okd["N_s"], area_px[ok], bbox_px[ok])}
        X[ok] = np.column_stack([cols[name] for name in FEATURE_NAMES])
        bad = ok.copy()
        bad[ok] = ~np.isfinite(X[ok]).all(axis=1)
        status[bad] = STATUS_NONFINITE_PREDICTOR
        X[bad] = np.nan
    return DesignBatch(rows=rows, X=X, status=status)


def particle_slice_bounds(image_len) -> tuple[np.ndarray, np.ndarray]:
    """``[start, end)`` slice indices of each particle from core ``image_len``."""
    ends = np.cumsum(np.asarray(image_len, dtype=np.int64))
    starts = np.concatenate(([0], ends[:-1])).astype(np.int64)
    return starts, ends


# ----------------------------------------------------------------------------------------
# Split populations: routing, edge descriptors and the two design matrices
# ----------------------------------------------------------------------------------------
def route_populations(stored: Mapping[str, np.ndarray], routing: Mapping[str, np.ndarray]
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Population (uint8 ``ml_population`` code) and status from stored flags alone.

    =====================================================  ==========  ==================
    Stored flags                                           Population  Status
    =====================================================  ==========  ==================
    ``all_in == 1``, ``ParticleTouchingEdge == 0``,        entire-in   0 (continue)
    ``center_in == 1``
    ``all_in == 0``, ``center_in == 1``, touch 1 or 2      edge        0 (continue)
    ``all_in == 0``, ``center_in == 0`` (center-out;       unsupported unsupported_population
    COPS's zero-area marker)
    anything else (out-of-range or mutually inconsistent)  unsupported contradictory flags
    =====================================================  ==========  ==================

    Stored sizes are then checked as in :func:`stored_eligibility_status`.  The population
    of a routed row is kept when a later check fails, so the output shows which model
    would have applied; only flag contradictions leave it unsupported.
    """
    all_in = np.asarray(stored["all_in"]).astype(np.int64)
    touch = np.asarray(stored["ParticleTouchingEdge"]).astype(np.int64)
    center = np.asarray(routing["center_in"]).astype(np.int64)
    valid = np.isin(all_in, (0, 1)) & np.isin(center, (0, 1)) & np.isin(touch, (0, 1, 2))
    entire = valid & (all_in == 1) & (touch == 0) & (center == 1)
    edge = valid & (all_in == 0) & (center == 1) & np.isin(touch, (1, 2))
    outside = valid & (all_in == 0) & (center == 0)
    population = np.full(all_in.size, POPULATION_UNSUPPORTED, dtype=np.uint8)
    population[entire] = POPULATION_ENTIRE_IN
    population[edge] = POPULATION_EDGE
    status = np.full(all_in.size, STATUS_PREDICTED, dtype=np.uint8)
    status[~(entire | edge)] = STATUS_CONTRADICTORY_FLAGS
    status[outside] = STATUS_UNSUPPORTED_POPULATION
    sizes_ok = np.ones(all_in.size, dtype=bool)
    for name in ("N_s", "D_s", "area_pixels"):
        v = np.asarray(stored[name], dtype=np.float64)
        sizes_ok &= np.isfinite(v) & (v > 0)
    status[(status == STATUS_PREDICTED) & ~sizes_ok] = STATUS_INVALID_STORED_SIZE
    return population, status


def _end_diode_span(col: np.ndarray) -> int:
    """First-to-last shadow position on one diode (0 if unshadowed); gaps are included."""
    idx = np.flatnonzero(col)
    return 0 if idx.size == 0 else int(idx[-1] - idx[0] + 1)


def edge_info(mask: np.ndarray) -> dict:
    """COPS-equivalent edge quantities of an uncropped ``(slices, diodes)`` boolean mask.

    Raises ``ValueError`` for an empty mask.
    """
    mask = np.asarray(mask, dtype=bool)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        raise ValueError("empty mask")
    return {
        "touch_first": int(mask[:, 0].any()),
        "touch_last": int(mask[:, -1].any()),
        "run_first_px": _end_diode_span(mask[:, 0]),
        "run_last_px": _end_diode_span(mask[:, -1]),
        "slice_extent_px": int(rows[-1] - rows[0] + 1),
        "diode_extent_px": int(cols[-1] - cols[0] + 1),
        "edge_pixels": int(mask[:, 0].sum() + (mask[:, -1].sum() if mask.shape[1] > 1 else 0)),
        "area_px": int(mask.sum()),
    }


def edge_feature_values(info: dict, n_s) -> np.ndarray:
    """The eight :data:`~cops.ml.schema.EDGE_FEATURE_NAMES` (float64) of one particle.

    ``n_s`` is the stored ``N_s`` (float32 storage value promoted to float64).  The
    arithmetic is the source recipe's, term for term, so results are bit-identical.
    """
    n_s = np.float64(n_s)
    run_max = max(info["run_first_px"], info["run_last_px"])
    return np.array([
        info["touch_first"] + info["touch_last"],
        (info["run_first_px"] + info["run_last_px"]) / n_s,
        run_max / n_s,
        run_max / info["slice_extent_px"],
        info["slice_extent_px"] / n_s,
        info["diode_extent_px"] / n_s,
        (info["slice_extent_px"] - run_max) / n_s,
        info["edge_pixels"] / info["area_px"],
    ], dtype=np.float64)


def edge_mask_consistent(info: dict, touching_edge: int) -> bool:
    """The mask reproduces the stored edge-touch count and COPS's center-in rule."""
    run_max = max(info["run_first_px"], info["run_last_px"])
    return (info["touch_first"] + info["touch_last"] == int(touching_edge)
            and info["slice_extent_px"] > run_max)


@dataclass
class SplitDesignBatch:
    """Split-population design matrices of a batch of particles.

    Attributes
    ----------
    rows : ndarray of int64, shape ``(m,)``
    population : ndarray of uint8, shape ``(m,)``
        ``ml_population`` code (0 unsupported, 1 entire-in, 2 edge).
    status : ndarray of uint8, shape ``(m,)``
        ``0`` = ready to predict with the population's model.
    X_entire : ndarray of float64, shape ``(m, 47)``
        Finite only for entire-in rows with status 0.
    X_edge : ndarray of float64, shape ``(m, 55)``
        Finite only for edge rows with status 0.
    """
    rows: np.ndarray
    population: np.ndarray
    status: np.ndarray
    X_entire: np.ndarray
    X_edge: np.ndarray


def build_split_design(stored: Mapping[str, np.ndarray], routing: Mapping[str, np.ndarray],
                       image2d: np.ndarray, slice_starts: np.ndarray, slice_ends: np.ndarray,
                       rows: np.ndarray, particle_mask: int = 0,
                       memo: DescriptorMemo | None = None) -> SplitDesignBatch:
    """Routing, eligibility and both design matrices for the particles ``rows``.

    Parameters are those of :func:`build_design`, plus ``routing`` from
    :func:`cast_routing_fields` (all particles).  Order of ``rows`` is preserved.

    Per-row checks after flag routing and stored sizes: an empty mask
    (``empty_shadow_mask``); an entire-in mask on an end diode, or an edge mask whose
    end-diode contact differs from ``ParticleTouchingEdge`` or which fails COPS's
    center-in rule (``contradictory_edge_flags``; population reset to unsupported); and
    non-finite predictors (``nonfinite_predictor``).
    """
    rows = np.asarray(rows, dtype=np.int64)
    m = rows.size
    sub = {k: np.asarray(v)[rows] for k, v in stored.items()}
    population, status = route_populations(sub, {k: np.asarray(v)[rows] for k, v in routing.items()})
    describe = memo if memo is not None else describe_mask
    n_diodes = image2d.shape[1]
    touch = np.asarray(sub["ParticleTouchingEdge"])
    n_s = np.asarray(sub["N_s"], dtype=np.float64)

    mask_values = np.full((m, len(MASK_FEATURE_NAMES)), np.nan, dtype=np.float64)
    edge_values = np.full((m, len(EDGE_FEATURE_NAMES)), np.nan, dtype=np.float64)
    area_px = np.zeros(m, dtype=np.int64)
    bbox_px = np.zeros(m, dtype=np.int64)
    for j in np.flatnonzero(status == STATUS_PREDICTED):
        i = rows[j]
        mask = image2d[slice_starts[i]: slice_ends[i], :] == particle_mask
        if not mask.any():
            status[j] = STATUS_EMPTY_MASK
            continue
        if population[j] == POPULATION_ENTIRE_IN:
            if mask[:, 0].any() or mask[:, n_diodes - 1].any():
                status[j] = STATUS_CONTRADICTORY_FLAGS
                population[j] = POPULATION_UNSUPPORTED
                continue
        else:
            info = edge_info(mask)
            if not edge_mask_consistent(info, touch[j]):
                status[j] = STATUS_CONTRADICTORY_FLAGS
                population[j] = POPULATION_UNSUPPORTED
                continue
            edge_values[j] = edge_feature_values(info, n_s[j])
        d = describe(mask)
        mask_values[j] = d.values
        area_px[j] = d.area_px
        bbox_px[j] = d.bbox_max_px

    X_entire = np.full((m, N_FEATURES), np.nan, dtype=np.float64)
    X_edge = np.full((m, N_EDGE_FEATURES), np.nan, dtype=np.float64)
    ok = status == STATUS_PREDICTED
    if ok.any():
        okd = {k: v[ok] for k, v in sub.items()}
        cols = {**stored_feature_columns(okd),
                **dict(zip(MASK_FEATURE_NAMES, mask_values[ok].T)),
                **ns_ratio_columns(okd["N_s"], area_px[ok], bbox_px[ok]),
                **dict(zip(EDGE_FEATURE_NAMES, edge_values[ok].T))}
        for code, X, names in ((POPULATION_ENTIRE_IN, X_entire, FEATURE_NAMES),
                               (POPULATION_EDGE, X_edge, EDGE_ALL_FEATURE_NAMES)):
            sel = population[ok] == code
            if not sel.any():
                continue
            target = np.flatnonzero(ok)[sel]
            X[target] = np.column_stack([cols[name][sel] for name in names])
            bad = target[~np.isfinite(X[target]).all(axis=1)]
            status[bad] = STATUS_NONFINITE_PREDICTOR
            X[bad] = np.nan
    return SplitDesignBatch(rows=rows, population=population, status=status,
                            X_entire=X_entire, X_edge=X_edge)
