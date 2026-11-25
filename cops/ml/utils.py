"""Small helpers shared by ML sizing and classification.

* :func:`sha256_file`          -- checksum of bundle artefacts and manifests
* :func:`verify_model_file`    -- refuse a missing or altered bundled model file
* :func:`require_tree_runtime` -- refuse a runtime that cannot load RF/HGB pickles exactly
* :func:`thread_limit`         -- cap BLAS/OpenMP threads while a model predicts
* :func:`signature`            -- stable hash of a JSON provenance record (output-reuse guards)
* :func:`put_level1_variable`  -- store one Level-1 output with its registered dtype/attrs
"""

from __future__ import annotations

import contextlib
import hashlib
import json

import numpy as np
import xarray as xr

from ..variables import LEVEL_1_VARIABLES
from .errors import BundleIntegrityError, MLDependencyError


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_model_file(entry) -> None:
    """Raise :class:`BundleIntegrityError` unless ``entry.path`` has ``entry.sha256``.

    ``entry`` is a sizing ``ModelEntry`` or a ``ClassificationModelEntry``.
    """
    if not entry.path.is_file():
        raise BundleIntegrityError(f"bundled model file missing: {entry.path}")
    actual = sha256_file(entry.path)
    if actual != entry.sha256:
        raise BundleIntegrityError(
            f"checksum mismatch for {entry.name}: manifest {entry.sha256}, file {actual}")


def require_tree_runtime(family: str, required: str | None) -> None:
    """Refuse a runtime that cannot reproduce a random-forest/gradient-boosting model.

    Those models are pickles, guaranteed loadable and numerically identical only with
    the scikit-learn release that wrote them (``required``, from the bundle manifest;
    ``None`` skips the version check).
    """
    try:
        import sklearn
        import joblib  # noqa: F401
    except ImportError as exc:
        raise MLDependencyError(
            f"bundled {family} models require scikit-learn and joblib; install the "
            "optional extra from the COPS checkout: `python -m pip install -e '.[ml]'` (Python >= 3.11)") from exc
    if required is not None and sklearn.__version__ != required:
        raise MLDependencyError(
            f"bundled {family} models require scikit-learn=={required}; found {sklearn.__version__}")


def thread_limit(n_threads: int):
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # scikit-learn depends on threadpoolctl; keep a safe no-op
        return contextlib.nullcontext()
    return threadpool_limits(limits=int(n_threads))


def signature(record) -> str | None:
    if record is None:
        return None
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def put_level1_variable(ds: xr.Dataset, name: str, values) -> None:
    """Store ``values`` as Level-1 variable ``name`` with its registered dtype, dims and attrs."""
    meta = LEVEL_1_VARIABLES[name]
    ds[name] = xr.DataArray(np.asarray(values).astype(meta["dtype"]), dims=(meta["dims"],),
                            attrs=dict(meta["attrs"]))
