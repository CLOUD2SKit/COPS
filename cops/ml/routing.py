"""Exact instrument routing: which bundled probe model may serve a SPIF probe group.

Used by both sizing and classification; each reads the ``instruments`` section of its own
bundle manifest.  A model is valid only for the instrument configuration it was trained
on.  The bundled models were trained on:

=====  ===============  ===============  =======  ===============  ====================
Model  instrument_name  resolution (um)  diodes   SPIF channels    COPS config name
=====  ===============  ===============  =======  ===============  ====================
2DS    2DS              10               128      2DS-V, 2DS-H     2DS
HVPS   HVPS             150              128      HVPS             HVPS
CIP    CIP              25               64       CIP              CIP25
PIP    PIP              100              64       PIP              PIP
=====  ===============  ===============  =======  ===============  ====================

Each manifest entry lists its accepted ``channels`` and separately the
``training_channel`` the model was fitted on.  The 2DS models were trained on ``2DS-V``
images only; the sizing bundle accepts ``2DS-H`` (same instrument, resolution and diode
count) by the user's decision of 2026-10-16, recorded in the manifest, not by held-out
evidence.  The classification bundle lists ``2DS-V`` only.

Routing requires name, resolution, diode count and channel to match one entry exactly.
The packaged 15-um ``CIP.ini`` configuration (CIP at 15 um), Fast2DS, HVPS4, CIP grey and
every other probe/resolution/diode count raise :class:`UnsupportedInstrumentError`
instead of receiving a similarly named model.  No extrapolation is attempted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .errors import MLConfigurationError, UnsupportedInstrumentError

if TYPE_CHECKING:  # only for annotations: routing serves both bundle kinds
    from .classification.bundle import ClassificationManifest
    from .sizing.bundle import BundleManifest

_RESOLUTION_RTOL = 1e-6


@dataclass(frozen=True)
class InstrumentIdentity:
    """Header identity of one SPIF probe group.

    ``channel`` is the last component of the SPIF group path (e.g. ``"2DS-V"``), which
    distinguishes the two 2DS arrays.
    """
    instrument_name: str
    resolution_um: float
    n_diodes: int
    channel: str

    @classmethod
    def from_header(cls, im_header, group: str) -> "InstrumentIdentity":
        """Build from a COPS SPIF group header dataset and its group path."""
        return cls(
            instrument_name=str(getattr(im_header, "instrument_name", "")).strip(),
            resolution_um=float(np.asarray(im_header.resolution.values).item()),
            n_diodes=int(np.asarray(im_header.pixels.values).item()),
            channel=str(group).strip("/").split("/")[-1],
        )


def _matches(identity: InstrumentIdentity, spec: dict) -> bool:
    return (identity.instrument_name.upper() == str(spec["instrument_name"]).upper()
            and abs(identity.resolution_um - float(spec["resolution_um"]))
            <= _RESOLUTION_RTOL * float(spec["resolution_um"])
            and identity.n_diodes == int(spec["n_diodes"])
            and identity.channel in spec["channels"])


def route_instrument(identity: InstrumentIdentity,
                     manifest: BundleManifest | ClassificationManifest,
                     requested_probe: str | None = None) -> str:
    """Return the bundled probe key whose training configuration matches ``identity``.

    Parameters
    ----------
    identity : InstrumentIdentity
    manifest : BundleManifest or ClassificationManifest
        Any loaded bundle manifest; only its ``instruments`` and ``name`` are used.
    requested_probe : str, optional
        Model probe named in the configuration (``ml_model_probe``).  When given it must
        equal the routed probe; a mismatch is a configuration error, never an override.

    Raises
    ------
    UnsupportedInstrumentError
        No (or more than one) bundled training configuration matches exactly.
    MLConfigurationError
        ``requested_probe`` disagrees with the header.
    """
    hits = [p for p, spec in manifest.instruments.items() if _matches(identity, spec)]
    if len(hits) != 1:
        supported = "; ".join(
            f"{p}: {s['instrument_name']} {s['resolution_um']:g} um {s['n_diodes']} diodes "
            f"channels {'/'.join(s['channels'])}" for p, s in manifest.instruments.items())
        raise UnsupportedInstrumentError(
            f"no bundled ML model for {identity.instrument_name!r} at "
            f"{identity.resolution_um:g} um, {identity.n_diodes} diodes, channel "
            f"{identity.channel!r} (bundle {manifest.name!r} supports: {supported})")
    probe = hits[0]
    if requested_probe is not None and requested_probe != probe:
        raise MLConfigurationError(
            f"ml_model_probe={requested_probe!r} but the SPIF header of channel "
            f"{identity.channel!r} matches bundled model {probe!r}")
    return probe
