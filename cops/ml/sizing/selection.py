"""Selected particle diameter and the provenance signatures that guard output reuse.

This is the single place where ``diameter_choice`` becomes a per-particle diameter, used
by Level-1 bulk/phase/QC and by Level-2 size distributions alike, so both levels apply
the same selection and fallback.  It imports neither scikit-learn nor model files.

Selection rule (``diameter_choice`` 8/9/10 -> family ``f``; 11 -> mixed ``ml``)::

    D_selected = D_s_f   where ml_status_f == 0, D_s_f finite and N_s >= ml_min_n_s
               = D_s     otherwise            (fallback policy "D_s", flagged per particle)

In split mode ``D_s_f`` already holds, per particle, the prediction of family ``f``'s
entire-in or edge model.  Choice 11 uses ``D_s_ml``/``ml_status_ml`` (entire-in particles
from ``ml_entire_family``, edge particles from ``ml_edge_family``).  Choices 1-7 return
the stored COPS variable unchanged.

Signatures
----------
``diameter_selection`` records what defines the selected diameter (choice, variable and,
for ML choices, family, probe, model checksum, bundle, schema, fallback and cutoff; in
split mode the population mode, the family and model checksum of each population and
both schema digests).  ``ml_sizing_outputs`` records what defines the stored raw predictions
(bundle, schema, probe, per-family model checksums, particle mask value; in split mode
also the bundle version, population mode, per-population checksums/digests and the
mixed-family mapping).  Entire-only records keep the version-1 layout, so existing
legacy outputs keep their identities.  Their SHA-256 digests are written to
Level-1/Level-2 attributes; reuse of an existing group, and Level-2 use of Level-1 bulk
fields, is refused when they differ (:class:`~cops.ml.errors.StaleOutputError`).
"""

from __future__ import annotations

import json

import numpy as np
import xarray as xr

from ...constants import DIAMETER_CATEGORIES, ML_DIAMETER_FAMILIES, ML_MIXED_DIAMETER_CHOICE
from ..errors import MLConfigurationError, StaleOutputError
from ..utils import signature
from ..metadata import read_ml_attribute
from ..schema import (
    DIAMETER_VARIABLE,
    FALLBACK_POLICIES,
    MIXED_DIAMETER_VARIABLE,
    MIXED_STATUS_VARIABLE,
    POPULATIONS,
    SOURCE_FALLBACK_BELOW_MIN_N_S,
    SOURCE_FALLBACK_UNAVAILABLE,
    SOURCE_ML,
    STATUS_PREDICTED,
    STATUS_VARIABLE,
    feature_schema_digest,
)

SELECTION_ATTR = "diameter_selection"
SELECTION_SIGNATURE_ATTR = "diameter_selection_signature"
ML_OUTPUTS_ATTR = "ml_sizing_outputs"
ML_OUTPUTS_SIGNATURE_ATTR = "ml_sizing_outputs_signature"
#: Identity of a persisted ``D_selected`` product.  Written whenever ``D_selected`` is
#: written (including geometry-only Level-1, where no bulk/QC is computed and therefore
#: no ``diameter_selection`` record exists), so stale selections are detected
#: independently of bulk/QC provenance. Earlier attribute names are read via metadata.py.
SELECTED_DIAMETER_ATTR = "selected_diameter_selection"
SELECTED_DIAMETER_SIGNATURE_ATTR = "selected_diameter_selection_signature"


#: Selection key of the mixed choice 11 (``D_s_ml``); not a model family.
MIXED_KEY = "ml"


def ml_selection_key(diameter_choice: int) -> str | None:
    """``"knn"``/``"rf"``/``"hgb"`` for choices 8-10, ``"ml"`` for 11, else ``None``."""
    if int(diameter_choice) == ML_MIXED_DIAMETER_CHOICE:
        return MIXED_KEY
    return ML_DIAMETER_FAMILIES.get(int(diameter_choice))


def _ml_variables(key: str) -> tuple[str, str]:
    if key == MIXED_KEY:
        return MIXED_DIAMETER_VARIABLE, MIXED_STATUS_VARIABLE
    return DIAMETER_VARIABLE[key], STATUS_VARIABLE[key]


# ----------------------------------------------------------------------------------------
# Selected diameter
# ----------------------------------------------------------------------------------------
def selected_ml_diameter(ds, family: str, fallback: str = "D_s", min_n_s: float = 0.0
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Selected diameter (um, float32) and its source code (uint8) for one ML selection.

    Parameters
    ----------
    ds : xarray.Dataset
        Level-1 particles with ``D_s``, ``N_s``, ``D_s_<family>`` and ``ml_status_<family>``
        (``D_s_ml``/``ml_status_ml`` for the mixed selection).
    family : {"knn", "rf", "hgb", "ml"}
    fallback : {"D_s"}
        Per-particle fallback policy.
    min_n_s : float
        Explicit active-sizing support cutoff in pixels (0 disables).

    Raises
    ------
    MLConfigurationError
        Unknown policy or the ML variables are absent (ML outputs were not materialized).
    """
    if fallback not in FALLBACK_POLICIES:
        raise MLConfigurationError(f"unsupported ML fallback policy {fallback!r}")
    d_var, s_var = _ml_variables(family)
    missing = [v for v in (d_var, s_var, "D_s", "N_s") if v not in ds.variables]
    if missing:
        need = ("ml_population_mode = split with ml_entire_family/ml_edge_family"
                if family == MIXED_KEY else f"ml_families={family}")
        raise MLConfigurationError(
            f"active ML sizing with {d_var} needs Level-1 variables {missing}; enable "
            f"{need} in [ml_sizing] and (re)process Level-1 into a fresh file")
    d_ml = np.asarray(ds[d_var].values)
    # Same validity rule as inference: only a finite, positive raw ML size is selectable.
    with np.errstate(invalid="ignore"):
        usable = (np.asarray(ds[s_var].values) == STATUS_PREDICTED) & np.isfinite(d_ml) & (d_ml > 0)
    below = usable & (np.asarray(ds["N_s"].values, dtype=np.float64) < float(min_n_s))
    source = np.full(d_ml.shape, SOURCE_FALLBACK_UNAVAILABLE, dtype=np.uint8)
    source[usable] = SOURCE_ML
    source[below] = SOURCE_FALLBACK_BELOW_MIN_N_S
    # Both inputs are stored as float32, so the result equals what a reader of the
    # NetCDF file would compute: Level-1 and Level-2 select identical values.
    selected = np.where(source == SOURCE_ML, d_ml, np.asarray(ds["D_s"].values)).astype(np.float32)
    return selected, source


def resolve_particle_diameter_um(ds, diameter_choice: int, fallback: str = "D_s",
                                 min_n_s: float = 0.0) -> xr.DataArray:
    """Per-particle diameter in micrometres for ``diameter_choice`` (1-11).

    Choices 1-7 return ``ds[name]`` itself (unchanged legacy behaviour); 8-11 return the
    selected ML diameter described in the module docstring.
    """
    if diameter_choice not in DIAMETER_CATEGORIES:
        raise MLConfigurationError(f"invalid diameter_choice {diameter_choice!r}")
    family = ml_selection_key(diameter_choice)
    if family is None:
        return ds[DIAMETER_CATEGORIES[diameter_choice][0]]
    selected, _ = selected_ml_diameter(ds, family, fallback, min_n_s)
    return xr.DataArray(selected, dims=ds["D_s"].dims, coords=ds["D_s"].coords,
                        attrs={"units": "um", "source_variable": _ml_variables(family)[0],
                               "fallback": fallback, "ml_min_n_s": float(min_n_s)})


# ----------------------------------------------------------------------------------------
# Provenance records and signatures
# ----------------------------------------------------------------------------------------
def ml_outputs_record(manifest, probe: str, families, particle_mask: int,
                      population_mode: str = "entire_only", mixed_families: dict | None = None) -> dict:
    """What determines the stored raw predictions (thread/batch settings excluded).

    ``entire_only`` keeps the version-1 record layout exactly (legacy identities are
    unchanged).  ``split`` adds the bundle version, the population mode, per-population
    schema digests and model checksums and the mixed mapping (``{"entire_in": f,
    "edge": g}`` or ``None``) that defines ``D_s_ml``.
    """
    if population_mode != "split":
        if mixed_families:
            raise MLConfigurationError("a mixed entire-in/edge family mapping requires split mode")
        return {
            "bundle_name": manifest.name,
            "bundle_manifest_sha256": manifest.manifest_sha256,
            "feature_schema_digest": feature_schema_digest(),
            "probe": probe,
            "particle_mask": int(particle_mask),
            "model_sha256": {f: manifest.model(f, probe).sha256 for f in families},
        }
    manifest.require_population_mode("split")
    if mixed_families is not None:
        mixed_families = {pop: mixed_families[pop] for pop in POPULATIONS}
        if any(f not in families for f in mixed_families.values()):
            raise MLConfigurationError(f"mixed families {mixed_families} must be enabled in {tuple(families)}")
    return {
        "bundle_name": manifest.name,
        "bundle_manifest_sha256": manifest.manifest_sha256,
        "bundle_format_version": int(manifest.version),
        "population_mode": "split",
        "feature_schema_digest": {pop: feature_schema_digest(pop) for pop in POPULATIONS},
        "probe": probe,
        "particle_mask": int(particle_mask),
        "model_sha256": {f: {pop: manifest.model(f, probe, pop).sha256 for pop in POPULATIONS}
                         for f in families},
        "mixed_families": mixed_families,
    }


def diameter_selection_record(diameter_choice: int, fallback: str = "D_s", min_n_s: float = 0.0,
                              ml_outputs: dict | None = None) -> dict:
    """What determines the selected diameter of ``diameter_choice``.

    For ML choices ``ml_outputs`` (see :func:`ml_outputs_record`) identifies the models
    whose predictions are selected; it must contain the selected family (choices 8-10)
    or, for choice 11, a split-mode mixed mapping.
    """
    record = {"diameter_choice": int(diameter_choice),
              "diameter_variable": DIAMETER_CATEGORIES[diameter_choice][0], "ml": None}
    family = ml_selection_key(diameter_choice)
    if family is not None and ml_outputs and ml_outputs.get("population_mode") == "split":
        if family == MIXED_KEY:
            families = ml_outputs.get("mixed_families")
            if not families:
                raise MLConfigurationError(
                    f"diameter_choice={diameter_choice} (D_s_ml) needs ml_entire_family and "
                    f"ml_edge_family; the ML outputs have no mixed mapping")
        else:
            families = {pop: family for pop in POPULATIONS}
        sha = ml_outputs.get("model_sha256", {})
        if any(f not in sha for f in families.values()):
            raise MLConfigurationError(
                f"diameter_choice={diameter_choice} needs ML outputs of families {families} "
                f"(available: {sorted(sha)})")
        record["ml"] = {
            "population_mode": "split", "families": dict(families), "probe": ml_outputs["probe"],
            "model_sha256": {pop: sha[families[pop]][pop] for pop in POPULATIONS},
            "bundle_manifest_sha256": ml_outputs["bundle_manifest_sha256"],
            "feature_schema_digest": ml_outputs["feature_schema_digest"],
            "fallback": fallback, "min_n_s": float(min_n_s),
        }
        return record
    if family == MIXED_KEY:
        raise MLConfigurationError(
            f"diameter_choice={diameter_choice} (D_s_ml) requires ml_population_mode = split "
            f"with ml_entire_family and ml_edge_family (ML outputs: {ml_outputs})")
    if family is not None:
        if not ml_outputs or family not in ml_outputs.get("model_sha256", {}):
            raise MLConfigurationError(
                f"diameter_choice={diameter_choice} needs ML outputs of family {family!r} "
                f"(available: {ml_outputs})")
        record["ml"] = {
            "family": family, "probe": ml_outputs["probe"],
            "model_sha256": ml_outputs["model_sha256"][family],
            "bundle_manifest_sha256": ml_outputs["bundle_manifest_sha256"],
            "feature_schema_digest": ml_outputs["feature_schema_digest"],
            "fallback": fallback, "min_n_s": float(min_n_s),
        }
    return record


def bulk_selection_record(ds, diameter_choice: int, fallback: str = "D_s", min_n_s: float = 0.0) -> dict:
    """Selection record for bulk/QC computed now on ``ds`` (ML identity from its attributes)."""
    return diameter_selection_record(diameter_choice, fallback, min_n_s,
                                     _load(ds.attrs, ML_OUTPUTS_ATTR))


def selected_diameter_record(diameter_choice: int, fallback: str, min_n_s: float,
                             ml_outputs: dict | None) -> dict | None:
    """Identity of the persisted ``D_selected`` (None unless an ML choice with ML enabled)."""
    if ml_selection_key(diameter_choice) is None or ml_outputs is None:
        return None
    return diameter_selection_record(diameter_choice, fallback, min_n_s, ml_outputs)


def selected_diameter_attrs(record: dict | None) -> dict:
    """NetCDF attributes for the ``D_selected`` identity (empty when there is none)."""
    if record is None:
        return {}
    return {SELECTED_DIAMETER_ATTR: json.dumps(record, sort_keys=True),
            SELECTED_DIAMETER_SIGNATURE_ATTR: signature(record)}


def provenance_attrs(selection: dict | None, ml_outputs: dict | None) -> dict:
    """NetCDF global attributes for the two records (JSON text + SHA-256)."""
    attrs = {}
    if selection is not None:
        attrs[SELECTION_ATTR] = json.dumps(selection, sort_keys=True)
        attrs[SELECTION_SIGNATURE_ATTR] = signature(selection)
    if ml_outputs is not None:
        attrs[ML_OUTPUTS_ATTR] = json.dumps(ml_outputs, sort_keys=True)
        attrs[ML_OUTPUTS_SIGNATURE_ATTR] = signature(ml_outputs)
    return attrs


def _is_ml(selection: dict | None) -> bool:
    return bool(selection) and selection.get("ml") is not None


def _load(attrs, key):
    text = read_ml_attribute(attrs, key)
    return json.loads(text) if text else None


def has_ml_provenance(attrs) -> bool:
    """True if a dataset/group records ML outputs or an ML diameter selection."""
    return read_ml_attribute(attrs, ML_OUTPUTS_ATTR) is not None or _is_ml(_load(attrs, SELECTION_ATTR))


def _persisted_selected_signature(attrs):
    """Check both record aliases before trusting the selected-diameter signature."""
    read_ml_attribute(attrs, SELECTED_DIAMETER_ATTR)
    return read_ml_attribute(attrs, SELECTED_DIAMETER_SIGNATURE_ATTR)


def _check_persisted_selected_diameter(attrs, selection: dict, where: str) -> None:
    persisted = _persisted_selected_signature(attrs)
    if persisted is None:
        return
    requested = signature(selection) if _is_ml(selection) else None
    if persisted != requested:
        raise StaleOutputError(
            f"{where}: Level-1 stores a selected diameter made with {_load(attrs, SELECTED_DIAMETER_ATTR)}, but "
            f"the request is {selection}. Re-run Level-1 with the same diameter configuration "
            "into a fresh file.")


def check_persisted_selected_diameter(ds, diameter_choice: int, fallback: str = "D_s",
                                      min_n_s: float = 0.0, where: str = "dataset") -> None:
    """Refuse using a dataset whose persisted ``D_selected`` identity differs from the request.

    Called by :func:`cops.analysis.size_distribution_segment` (also without cached bulk/QC).
    """
    if _persisted_selected_signature(ds.attrs) is None:
        return
    try:
        requested = bulk_selection_record(ds, diameter_choice, fallback, min_n_s)
    except MLConfigurationError as exc:
        raise StaleOutputError(f"{where}: persisted selected diameter cannot serve the request: {exc}") from exc
    _check_persisted_selected_diameter(ds.attrs, requested, where)


def check_cached_bulk(ds, diameter_choice: int, fallback: str = "D_s", min_n_s: float = 0.0,
                      where: str = "dataset") -> None:
    """Refuse reusing cached bulk/QC arrays computed with another diameter selection.

    Called by :func:`cops.analysis.size_distribution_segment` before it reuses Level-1
    ``particle_mass``/``area_ratio``/velocity/precipitation/QC.  The recorded selection is
    written only by the step that computed those arrays.  Legacy datasets without a
    record are accepted for choices 1-7 (previous behaviour) and refused for 8-10.
    """
    recorded = ds.attrs.get(SELECTION_SIGNATURE_ATTR)
    if recorded is None:
        if ml_selection_key(diameter_choice) is not None:
            raise StaleOutputError(
                f"{where}: cached bulk/QC arrays carry no diameter-selection record and cannot "
                f"serve active ML sizing ({DIAMETER_CATEGORIES[diameter_choice][0]}); recompute "
                "them (geometry-only Level-1 input or a fresh Level-1 run)")
        return
    requested = bulk_selection_record(ds, diameter_choice, fallback, min_n_s)
    if recorded != signature(requested):
        raise StaleOutputError(
            f"{where}: cached bulk/QC arrays were computed with diameter selection "
            f"{_load(ds.attrs, SELECTION_ATTR)}, not the requested {requested}")


# ----------------------------------------------------------------------------------------
# Reuse guards
# ----------------------------------------------------------------------------------------
def check_existing_level1(existing_attrs, selection: dict | None, ml_outputs: dict | None,
                          selected: dict | None, where: str) -> None:
    """Allow skipping an existing Level-1 group only if it matches the request.

    Three identities are compared: bulk/QC ``diameter_selection`` (None for geometry-only),
    raw ``ml_sizing_outputs`` and the persisted ``D_selected`` identity (None unless active ML).
    The last catches a geometry-only group whose selected diameter was made with another
    family/cutoff, and active -> diagnostic reuse that would keep a stale ``D_selected``.
    Legacy behaviour is kept when neither side involves ML (the group is skipped as before).
    """
    existing_ml = read_ml_attribute(existing_attrs, ML_OUTPUTS_SIGNATURE_ATTR)
    existing_sel = _load(existing_attrs, SELECTION_ATTR)
    existing_selected = _persisted_selected_signature(existing_attrs)
    involves_ml = (ml_outputs is not None or _is_ml(selection) or selected is not None
                   or existing_ml is not None or _is_ml(existing_sel) or existing_selected is not None)
    if not involves_ml:
        return
    if existing_attrs.get(SELECTION_SIGNATURE_ATTR) != signature(selection) \
            or existing_ml != signature(ml_outputs) or existing_selected != signature(selected):
        raise StaleOutputError(
            f"{where} already has Level-1 data made with diameter selection {existing_sel}, "
            f"selected diameter {_load(existing_attrs, SELECTED_DIAMETER_ATTR)} and ML outputs "
            f"{_load(existing_attrs, ML_OUTPUTS_ATTR)}; the request is {selection} / {selected} / "
            f"{ml_outputs}. Refusing incompatible reuse: write to a fresh output file.")


def check_level2_inputs(level1_attrs, level1_has_bulk: bool, selection: dict, where: str) -> None:
    """Refuse Level-2 processing that would mix diameter definitions.

    * An ML choice needs Level-1 ML outputs from the same bundle/schema/probe/model(s),
      population mode and (choice 11) mixed mapping: the selection derived from the
      Level-1 ``ml_sizing_outputs`` record must equal the requested one.
    * Level-1 bulk/QC fields (mass, area ratio, velocity, phase, QC codes) are reused by
      Level-2; they must have been computed with the same diameter selection.  Legacy
      Level-1 groups without a recorded selection are accepted only for choices 1-7.
    * A persisted ``D_selected`` identity (written whenever Level-1 stored a selected
      diameter, also geometry-only) must equal the requested identity: a
      different family, mixed mapping, cutoff, fallback or a non-ML request is refused
      rather than silently recomputed next to the stale Level-1 record.
    """
    _check_persisted_selected_diameter(level1_attrs, selection, where)
    if _is_ml(selection):
        ml = selection["ml"]
        produced = _load(level1_attrs, ML_OUTPUTS_ATTR)
        try:
            derived = diameter_selection_record(selection["diameter_choice"], ml["fallback"],
                                                ml["min_n_s"], produced) if produced else None
        except MLConfigurationError:
            derived = None
        if derived != selection:
            raise StaleOutputError(
                f"{where}: Level-2 selects {selection['diameter_variable']} with {ml} but the "
                f"Level-1 ML outputs are {produced}. Re-run Level-1 with the same [ml_sizing].")
    if not level1_has_bulk:
        return  # geometry-only Level-1: Level-2 computes bulk/QC with its own selection
    recorded = level1_attrs.get(SELECTION_SIGNATURE_ATTR)
    if recorded is None:
        if _is_ml(selection):
            raise StaleOutputError(f"{where}: legacy Level-1 bulk fields cannot serve active ML sizing")
        return
    if recorded != signature(selection):
        raise StaleOutputError(
            f"{where}: Level-1 bulk/QC fields were computed with diameter selection "
            f"{_load(level1_attrs, SELECTION_ATTR)}, but Level-2 requests {selection}. Re-run "
            "Level-1 with the same diameter configuration (or geometry-only) into a fresh file.")


def check_existing_level2(existing_attrs, selection: dict, ml_outputs: dict | None, where: str) -> None:
    """Allow skipping an existing Level-2 group only if its provenance matches the request.

    Level-2 carries its Level-1 ``ml_sizing_outputs`` record, so a changed bundle/model is caught
    even in diagnostic mode.  Groups and requests without any ML involvement keep the
    legacy skip.
    """
    existing = _load(existing_attrs, SELECTION_ATTR)
    existing_ml = read_ml_attribute(existing_attrs, ML_OUTPUTS_SIGNATURE_ATTR)
    _persisted_selected_signature(existing_attrs)
    if not (_is_ml(selection) or _is_ml(existing) or ml_outputs is not None or existing_ml is not None):
        return
    if existing_attrs.get(SELECTION_SIGNATURE_ATTR) != signature(selection) \
            or existing_ml != signature(ml_outputs):
        raise StaleOutputError(
            f"{where} already has Level-2 data made with diameter selection {existing}; the "
            f"request is {selection}. Refusing incompatible reuse: write to a fresh output file.")
