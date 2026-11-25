"""Exception types shared by optional ML sizing and classification.

Every failure that concerns configuration, the model bundle, the feature schema, the
instrument or stale outputs raises one of these instead of degrading to a silent
all-particle fallback.  Per-particle problems (an incomplete image, an empty mask) are
not exceptions: they become status codes in the output (see :mod:`cops.ml.schema`).
"""


class MLError(RuntimeError):
    """Base class for ML size-correction failures."""


class MLConfigurationError(MLError, ValueError):
    """The ``[ml_sizing]`` configuration is invalid or inconsistent with the request."""


class MLDependencyError(MLError, ImportError):
    """An optional runtime dependency is missing or has an incompatible version."""


class BundleIntegrityError(MLError):
    """The model bundle is missing, malformed, or fails checksum verification."""


class FeatureSchemaError(MLError, ValueError):
    """Inputs cannot be mapped onto the frozen 47-predictor schema."""


class UnsupportedInstrumentError(MLError, ValueError):
    """No bundled model matches the probe identity, resolution, diode count and channel."""


class StaleOutputError(MLError):
    """An existing Level-1/Level-2 group was produced with an incompatible diameter selection."""
