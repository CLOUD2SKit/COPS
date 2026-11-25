"""Portable exact weighted-kNN classifier used by classification bundles.

The source experiment's custom estimator is deliberately not imported here. Exported
``.npz`` files contain its fitted, duplicate-collapsed state as numeric arrays, and this
module reproduces raw-row multiplicity, sample weights, distance ties, zero-distance
handling, and query deduplication exactly.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from ..errors import BundleIntegrityError, FeatureSchemaError


class PortableWeightedKNNClassifier:
    """Exact three-class kNN over a duplicate-collapsed training reference set."""

    def __init__(self, X_unique_scaled, unique_counts, unique_class_weight_sums,
                 scaler_mean, scaler_scale, classes, *, n_neighbors: int,
                 weights: str, chunk_size: int = 128,
                 deduplicate_queries: bool = True):
        self.X_unique_scaled = np.asarray(X_unique_scaled, dtype=np.float64)
        self.unique_counts = np.asarray(unique_counts, dtype=np.int64)
        self.unique_class_weight_sums = np.asarray(unique_class_weight_sums, dtype=np.float64)
        self.mean_ = np.asarray(scaler_mean, dtype=np.float64)
        self.scale_ = np.asarray(scaler_scale, dtype=np.float64)
        self.classes_ = np.asarray(classes)
        self.n_neighbors = int(n_neighbors)
        self.weights = str(weights)
        self.chunk_size = int(chunk_size)
        self.deduplicate_queries = bool(deduplicate_queries)
        self._validate_state()

    def _validate_state(self) -> None:
        X = self.X_unique_scaled
        n, p = X.shape if X.ndim == 2 else (-1, -1)
        if n <= 0 or p <= 0:
            raise BundleIntegrityError("portable kNN reference matrix must be non-empty and 2-D")
        if self.unique_counts.shape != (n,) or np.any(self.unique_counts <= 0):
            raise BundleIntegrityError("portable kNN multiplicities are invalid")
        if self.unique_class_weight_sums.shape != (n, 3):
            raise BundleIntegrityError("portable kNN class-weight sums must have shape (n_unique, 3)")
        if self.mean_.shape != (p,) or self.scale_.shape != (p,):
            raise BundleIntegrityError("portable kNN scaler arrays have inconsistent shapes")
        if not (np.isfinite(X).all() and np.isfinite(self.mean_).all()
                and np.isfinite(self.scale_).all() and np.all(self.scale_ > 0)
                and np.isfinite(self.unique_class_weight_sums).all()
                and np.all(self.unique_class_weight_sums >= 0)):
            raise BundleIntegrityError("portable kNN fitted arrays contain invalid values")
        if self.classes_.dtype.kind not in "iu" or not np.array_equal(
                self.classes_.astype(np.int64), np.array([0, 1, 2], dtype=np.int64)):
            raise BundleIntegrityError("classification model classes must be integer [0, 1, 2]")
        if self.n_neighbors <= 0 or self.n_neighbors > int(self.unique_counts.sum()):
            raise BundleIntegrityError("portable kNN n_neighbors is outside the training-row range")
        if self.weights not in ("uniform", "distance"):
            raise BundleIntegrityError("portable kNN weights must be 'uniform' or 'distance'")
        if self.chunk_size <= 0:
            raise BundleIntegrityError("portable kNN chunk_size must be positive")

    @property
    def n_features_in_(self) -> int:
        return int(self.mean_.size)

    def _probabilities(self, X_scaled: np.ndarray) -> np.ndarray:
        out = np.empty((len(X_scaled), 3), dtype=np.float64)
        k = self.n_neighbors
        n_candidates = min(k, len(self.X_unique_scaled))
        for start in range(0, len(X_scaled), self.chunk_size):
            stop = min(start + self.chunk_size, len(X_scaled))
            distances = cdist(X_scaled[start:stop], self.X_unique_scaled, metric="euclidean")
            for local, d in enumerate(distances):
                candidates = np.argpartition(d, n_candidates - 1)[:n_candidates]
                ordered = candidates[np.argsort(d[candidates], kind="stable")]
                cumulative = np.cumsum(self.unique_counts[ordered])
                boundary = int(np.searchsorted(cumulative, k, side="left"))
                threshold = d[ordered[boundary]]
                use = d <= threshold
                if self.weights == "distance":
                    zero = d == 0.0
                    if zero.any():
                        votes = self.unique_class_weight_sums[zero].sum(axis=0)
                    else:
                        votes = (self.unique_class_weight_sums[use] / d[use, None]).sum(axis=0)
                else:
                    votes = self.unique_class_weight_sums[use].sum(axis=0)
                total = votes.sum()
                out[start + local] = votes / total if total > 0 else np.nan
        return out

    def predict_proba(self, X) -> np.ndarray:
        """Return probabilities in fixed ``drops, columns, ice`` class order."""
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise FeatureSchemaError(
                f"kNN design matrix must have shape (m, {self.n_features_in_}), got {X.shape}")
        if not np.isfinite(X).all():
            raise FeatureSchemaError("kNN design matrix must be finite")
        if not len(X):
            return np.empty((0, 3), dtype=np.float64)
        scaled = (X - self.mean_) / self.scale_
        if self.deduplicate_queries:
            queries, inverse = np.unique(scaled, axis=0, return_inverse=True)
            return self._probabilities(queries)[inverse]
        return self._probabilities(scaled)

