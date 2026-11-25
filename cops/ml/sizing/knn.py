"""Inference runtime of the frozen tie-inclusive, category-weighted kNN regressor.

The bundled kNN models store their *training* reference set: standardized training
predictors ``X_scaled``, targets ``y = log(D_truth / D_s)``, per-row category weights
``w = N_p / (3 N_pc)`` and the training-only ``StandardScaler`` mean/scale.  Prediction
semantics are those of the source study's ``WeightedKNN`` and are reproduced exactly:

* Identical scaled training vectors are collapsed to one point carrying its row count,
  total weight and weighted-target sum (masks repeat, so exact duplicates are common).
* The neighbourhood of a query is **every** training row whose exact distance is at most
  the distance of its k-th nearest *row* (row counts, ties at the boundary all included),
  so the result does not depend on how a tie is broken.
* ``uniform``: weighted mean of neighbourhood targets.  ``distance``: weights divided by
  the distance -- except that if any neighbourhood point is at distance exactly 0, only
  the zero-distance points are used (scikit-learn's rule; avoids 1/0).
* Category weights enter only the target average; they do not choose neighbours.

Candidates come from a brute-force scikit-learn search (BLAS distance identity, possibly
off by rounding); distances are then recomputed exactly and the candidate list is widened
per query until its farthest member lies beyond the k-th-row distance by more than
``TIE_TOL`` -- so every boundary point is provably included regardless of BLAS rounding.
"""

from __future__ import annotations

import numpy as np

from ..errors import BundleIntegrityError

#: Extra candidates requested beyond k before widening (performance only).
CANDIDATE_MARGIN = 8
#: Absolute slack in standardized units between the k-th-row distance and the farthest
#: candidate.  The BLAS ``|a|^2 + |b|^2 - 2ab`` distance error is orders of magnitude
#: smaller at these feature scales; the value is the source study's.
TIE_TOL = 1e-4
#: Query block of one exact-distance recomputation (bounds memory, not results).
QUERY_BLOCK = 2000


class WeightedKNNRegressor:
    """Tie-inclusive weighted kNN for a fixed, standardized reference set.

    Parameters
    ----------
    X_scaled : ndarray, shape ``(n_train, n_features)``
        Standardized training predictors (already ``(X - mean) / scale``).
    y : ndarray, shape ``(n_train,)``
        Training targets, log size correction.
    w : ndarray, shape ``(n_train,)``
        Per-row category balancing weights.
    scaler_mean, scaler_scale : ndarray, shape ``(n_features,)``
        Training-only standardization.
    n_neighbors : int
        k, counted in training rows.
    weights : {"uniform", "distance"}
    n_jobs : int
        Threads for the candidate search (results are independent of it).
    """

    def __init__(self, X_scaled, y, w, scaler_mean, scaler_scale, n_neighbors: int,
                 weights: str, n_jobs: int = 1):
        from sklearn.neighbors import NearestNeighbors  # optional dependency, lazy

        if weights not in ("uniform", "distance"):
            raise BundleIntegrityError(f"unknown kNN weighting {weights!r}")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.mean_ = np.asarray(scaler_mean, dtype=np.float64)
        self.scale_ = np.asarray(scaler_scale, dtype=np.float64)
        X_scaled = np.asarray(X_scaled, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        w = np.asarray(w, dtype=np.float64)
        if X_scaled.ndim != 2 or X_scaled.shape[1] != self.mean_.size or \
                y.shape != (X_scaled.shape[0],) or w.shape != y.shape:
            raise BundleIntegrityError("kNN reference arrays have inconsistent shapes")
        self.n_train_rows = int(y.size)
        # Collapse exact duplicates.  np.unique sorts rows lexicographically and bincount
        # sums in row order, both deterministic, so the collapsed sums are reproducible.
        self.U_, inv = np.unique(X_scaled, axis=0, return_inverse=True)
        inv = inv.ravel()
        n_u = self.U_.shape[0]
        self.count_ = np.bincount(inv, minlength=n_u).astype(np.int64)
        self.wsum_ = np.bincount(inv, weights=w, minlength=n_u)
        self.wysum_ = np.bincount(inv, weights=w * y, minlength=n_u)
        self._nn = NearestNeighbors(algorithm="brute", n_jobs=n_jobs).fit(self.U_)

    @property
    def n_features(self) -> int:
        return int(self.mean_.size)

    def transform(self, X) -> np.ndarray:
        """Standardize raw predictors exactly as ``StandardScaler.transform`` does."""
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def _exact_sorted(self, q, idx):
        # Exact Euclidean distances, sorted by (distance, unique-point index): a total
        # order, so equal distances never reorder arbitrarily.
        d = np.sqrt(((q[:, None, :] - self.U_[idx]) ** 2).sum(axis=2))
        o = np.lexsort((idx, d), axis=1)
        return np.take_along_axis(d, o, axis=1), np.take_along_axis(idx, o, axis=1)

    def _kth_distance(self, D, I, k):
        # Distance at which the cumulative training-row count first reaches k.
        cnt = np.where(np.isfinite(D), self.count_[I], 0)
        cum = np.cumsum(cnt, axis=1)
        reach = cum >= k
        j = np.where(reach[:, -1], np.argmax(reach, axis=1), cum.shape[1] - 1)
        return D[np.arange(D.shape[0]), j]

    def _neighbors_block(self, q, k):
        n_u = self.U_.shape[0]
        kq = min(k + CANDIDATE_MARGIN, n_u)
        _, idx = self._nn.kneighbors(q, n_neighbors=kq)
        D, I = self._exact_sorted(q, idx)
        rows_D, rows_I = list(D), list(I)
        dk = self._kth_distance(D, I, k)
        todo = np.flatnonzero((D[:, -1] <= dk + TIE_TOL) & (kq < n_u))
        while todo.size:
            kq = min(2 * kq, n_u)
            _, idx2 = self._nn.kneighbors(q[todo], n_neighbors=kq)
            D2, I2 = self._exact_sorted(q[todo], idx2)
            dk2 = self._kth_distance(D2, I2, k)
            for t, r in enumerate(todo):
                rows_D[r], rows_I[r] = D2[t], I2[t]
            todo = todo[(D2[:, -1] <= dk2 + TIE_TOL) & (kq < n_u)]
        width = max(len(r) for r in rows_D)
        Dp = np.full((len(rows_D), width), np.inf)
        Ip = np.zeros((len(rows_I), width), dtype=np.int64)
        for r, (d, i) in enumerate(zip(rows_D, rows_I)):
            Dp[r, :d.size], Ip[r, :i.size] = d, i
        return Dp, Ip

    def _average(self, D, I, k):
        dk = self._kth_distance(D, I, k)
        inside = D <= dk[:, None]
        ws, wys = self.wsum_[I] * inside, self.wysum_[I] * inside
        if self.weights == "distance":
            zero = (D == 0) & inside
            has_zero = zero.any(axis=1)
            positive = np.isfinite(D) & (D > 0)
            inv = np.where(positive, 1.0 / np.where(positive, D, 1.0), 0.0)
            factor = np.where(has_zero[:, None], zero.astype(float), inv)
            ws, wys = ws * factor, wys * factor
        return wys.sum(axis=1) / ws.sum(axis=1)

    def predict(self, X) -> np.ndarray:
        """Predicted log correction ``y_hat`` for raw (unscaled) predictors.

        ``X`` has shape ``(m, n_features)`` and must be finite; returns float64 ``(m,)``.
        """
        Xs = self.transform(X)
        out = np.empty(Xs.shape[0], dtype=np.float64)
        for s in range(0, Xs.shape[0], QUERY_BLOCK):
            e = min(Xs.shape[0], s + QUERY_BLOCK)
            D, I = self._neighbors_block(Xs[s:e], self.n_neighbors)
            out[s:e] = self._average(D, I, self.n_neighbors)
        return out
