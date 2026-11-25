"""COPS integration: materialize ML outputs between Level-1 morphology and bulk/QC.

``cops.analysis.process_spif_image_append_level1_data`` calls
:func:`add_level1_ml_sizing_outputs` on the typed Level-1 dataset returned by the morphology
stage and before :func:`cops.analysis.apply_level1_bulk_properties_and_qc`, so ML outputs
exist for every Level-1 file -- including geometry-only processing
(``applyLevel1BulkAndQC=0``), which needs no TAS.

The models run in the coordinating process after the (possibly parallel) morphology
workers have returned, once per probe group: workers never receive model objects or kNN
reference sets, and particle order is the core order regardless of chunking.

:func:`preflight_ml_sizing` validates bundle, population mode, routing, runtime and the
checksums of every requested model before :mod:`cops.analysis` creates an output file.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import xarray as xr

from ...constants import DIAMETER_CATEGORIES
from ..errors import FeatureSchemaError, MLConfigurationError
from ..schema import (
    DIAMETER_VARIABLE,
    EDGE_FEATURE_SCHEMA_ID,
    FEATURE_SCHEMA_ID,
    LOG_CORRECTION_VARIABLE,
    MIXED_DIAMETER_VARIABLE,
    MIXED_LOG_CORRECTION_VARIABLE,
    MIXED_STATUS_VARIABLE,
    POPULATION_MEANINGS,
    POPULATION_VARIABLE,
    SELECTED_DIAMETER_VARIABLE,
    SELECTED_SOURCE_VARIABLE,
    SOURCE_MEANINGS,
    STATUS_MEANINGS,
    STATUS_VARIABLE,
    SUPPORT_FLAG_MEANINGS,
    SUPPORT_FLAG_VARIABLE,
)
from ..utils import put_level1_variable, verify_model_file
from .selection import (
    diameter_selection_record,
    selected_diameter_attrs,
    selected_diameter_record,
    selected_ml_diameter,
    ml_outputs_record,
    ml_selection_key,
    provenance_attrs,
    SELECTION_SIGNATURE_ATTR,
)

logger = logging.getLogger(__name__)


def _counts(codes: np.ndarray, meanings: str) -> str:
    names = meanings.split()
    return json.dumps({names[i]: int(np.count_nonzero(codes == i)) for i in range(len(names))})


def resolve_ml_sizing_context(cfg, instrument):
    """Bundle manifest and routed probe for an enabled configuration (no model loaded).

    Raises :class:`MLConfigurationError` when the bundle cannot serve
    ``ml_population_mode`` (e.g. the default split mode with a version-1 bundle).
    """
    from .bundle import load_bundle_manifest
    from ..routing import route_instrument

    manifest = load_bundle_manifest(cfg.ml.bundle_path)
    manifest.require_population_mode(cfg.ml.population_mode)
    probe = route_instrument(instrument, manifest, cfg.ml.model_probe)
    return manifest, probe


def _ml_outputs(cfg, manifest, probe) -> dict:
    return ml_outputs_record(manifest, probe, cfg.ml.families, cfg.image.particle_mask,
                             cfg.ml.population_mode, cfg.ml.mixed_families)


def preflight_ml_sizing(cfg, instrument) -> None:
    """Validate everything an enabled ML run needs, without loading a model.

    Bundle manifest and version vs ``ml_population_mode``, exact instrument routing, the
    selection records, the scikit-learn/joblib runtime and the SHA-256 of every requested
    model of every population (also when a file holds no particle of that population).
    No-op when ML is disabled.
    """
    if not cfg.ml.enabled:
        return
    from .bundle import check_runtime

    manifest, probe = resolve_ml_sizing_context(cfg, instrument)
    ml_outputs = _ml_outputs(cfg, manifest, probe)
    diameter_selection_record(cfg.size.diameter_choice, cfg.ml.fallback, cfg.ml.min_n_s, ml_outputs)
    populations = ("entire_in",) if cfg.ml.population_mode == "entire_only" else manifest.populations
    for pop in populations:
        for f in cfg.ml.families:
            entry = manifest.model(f, probe, pop)
            check_runtime(manifest, f)
            verify_model_file(entry)


def requested_ml_sizing_records(cfg, instrument, level: str) -> tuple[dict | None, dict | None, dict | None]:
    """``(diameter_selection, ml_outputs, selected_diameter)`` records a run with ``cfg`` writes.

    ``level`` is ``"level-1"`` or ``"level-2"``.  A Level-1 group records a diameter
    selection only when it computes bulk/QC (``applyLevel1BulkAndQC=1``); Level-2 always
    applies one.  The selected-diameter record exists for active ML choices regardless of
    bulk/QC.  Routing/bundle failures raise.
    """
    ml_outputs = None
    if cfg.ml.enabled:
        manifest, probe = resolve_ml_sizing_context(cfg, instrument)
        ml_outputs = _ml_outputs(cfg, manifest, probe)
    selection = diameter_selection_record(cfg.size.diameter_choice, cfg.ml.fallback,
                                          cfg.ml.min_n_s, ml_outputs)
    selected = selected_diameter_record(cfg.size.diameter_choice, cfg.ml.fallback,
                                        cfg.ml.min_n_s, ml_outputs)
    if level == "level-1" and cfg.image.applyLevel1BulkAndQC != 1:
        selection = None
    return selection, ml_outputs, selected


def check_level1_ml_sizing_output_target(ds_out: xr.Dataset) -> None:
    """Reject morphology outputs whose bulk/QC results would become stale."""
    stale = [v for v in ("particle_mass", "area_ratio", "particle_phase") if v in ds_out.variables]
    if stale or ds_out.attrs.get(SELECTION_SIGNATURE_ATTR) is not None:
        raise MLConfigurationError(
            "add_level1_ml_sizing_outputs must run on morphology output, before bulk/QC; this "
            f"dataset already holds bulk/QC results {stale or '(selection record)'}")


def add_level1_ml_sizing_outputs(ds_out: xr.Dataset, ds_images: xr.Dataset, cfg, instrument,
                                 *, predictions=None) -> xr.Dataset:
    """Add ML predictions, statuses, support flags and (active mode) the selected diameter.

    Parameters
    ----------
    ds_out : xarray.Dataset
        Typed Level-1 dataset from morphology (one row per core image, core order).
    ds_images : xarray.Dataset
        Core group with ``image`` and ``image_len``.
    cfg : ProbeProcessingConfig
    instrument : cops.ml.routing.InstrumentIdentity
    predictions : tuple, optional
        ``(manifest, probe, sizer, ParticlePredictions)`` already computed by
        :func:`cops.ml.combined.add_level1_ml_outputs`; when given, no
        bundle is loaded and no features are built here.

    Returns
    -------
    xarray.Dataset
        ``ds_out`` with, when ML is enabled, ``D_s_<f>``, ``ml_y_hat_<f>``, ``ml_status_<f>``
        for each enabled family, ``ml_support_flag`` and, when ``diameter_choice`` is 8-11,
        ``D_selected``/``D_selected_source``; plus ``ml_sizing_outputs`` provenance.  With ML
        disabled ``ds_out`` is returned unchanged.  The bulk/QC diameter-selection record
        is *not* written here: :func:`cops.analysis.apply_level1_bulk_properties_and_qc`
        writes it when it actually computes those arrays.

    Raises
    ------
    BundleIntegrityError, MLDependencyError, UnsupportedInstrumentError,
    MLConfigurationError, FeatureSchemaError
        Configuration, bundle, runtime, routing or schema failures always raise; so does
        a dataset that already holds bulk/QC arrays (they were computed before these ML
        outputs existed and would otherwise appear consistent with them).
    """
    choice = cfg.size.diameter_choice
    if not cfg.ml.enabled:
        return ds_out
    check_level1_ml_sizing_output_target(ds_out)

    from .inference import ProbeMLSizer, mixed_predictions, predict_particles

    n = int(ds_out.sizes.get("particle", 0))
    if predictions is None:
        manifest, probe = resolve_ml_sizing_context(cfg, instrument)
        n_diodes = int(instrument.n_diodes)
        image2d = np.asarray(ds_images["image"].values).reshape(-1, n_diodes)
        # The frozen models saw strictly binary images; a grey-level buffer is a schema error.
        if image2d.size and (image2d.min() < 0 or image2d.max() > 1):
            raise FeatureSchemaError("ML size correction requires binary (0/1) core images")
        sizer = ProbeMLSizer(manifest, probe, cfg.ml.families, n_threads=cfg.ml.n_threads,
                             population_mode=cfg.ml.population_mode)
        pred = predict_particles(sizer, ds_out, image2d, ds_images["image_len"].values[:n],
                                 particle_mask=cfg.image.particle_mask,
                                 batch_size=cfg.ml.batch_size)
    else:
        manifest, probe, sizer, pred = predictions
    split = cfg.ml.population_mode == "split"

    for f in cfg.ml.families:
        put_level1_variable(ds_out, DIAMETER_VARIABLE[f], pred.diameter_um[f])
        put_level1_variable(ds_out, LOG_CORRECTION_VARIABLE[f], pred.y_hat[f])
        put_level1_variable(ds_out, STATUS_VARIABLE[f], pred.status[f])
        ds_out.attrs[f"ml_sizing_status_counts_{f}"] = _counts(pred.status[f], STATUS_MEANINGS)
        if not split:
            ds_out.attrs[f"ml_sizing_model_sha256_{f}"] = manifest.model(f, probe).sha256
            interval = manifest.model(f, probe).record["diagnostic_interval"]
            ds_out.attrs[f"ml_sizing_diagnostic_halfwidth_log_{f}"] = float(interval["halfwidth_log"])
            continue
        # Split: every model, calibration diagnostic and support statement is keyed by
        # population; one population's interval is never reported for the other.
        for pop in sizer.populations:
            entry = manifest.model(f, probe, pop)
            ds_out.attrs[f"ml_sizing_model_sha256_{f}_{pop}"] = entry.sha256
            ds_out.attrs[f"ml_sizing_diagnostic_halfwidth_log_{f}_{pop}"] = float(
                entry.record["diagnostic_interval"]["halfwidth_log"])
    put_level1_variable(ds_out, SUPPORT_FLAG_VARIABLE, pred.support_flag)
    if split:
        put_level1_variable(ds_out, POPULATION_VARIABLE, pred.population)
        ds_out.attrs["ml_sizing_population_counts"] = _counts(pred.population, POPULATION_MEANINGS)
        ds_out.attrs["ml_sizing_diagnostic_interval_note"] = (
            "ml_sizing_diagnostic_halfwidth_log_<family>_<population>: calibration-residual quantile of "
            "that population's model (level in the bundle manifest); diagnostic only, no "
            "coverage guarantee; never transferred between populations.")
    mixed = cfg.ml.mixed_families
    if mixed is not None:
        y_m, d_m, st_m = mixed_predictions(pred, mixed["entire_in"], mixed["edge"])
        put_level1_variable(ds_out, MIXED_DIAMETER_VARIABLE, d_m)
        put_level1_variable(ds_out, MIXED_LOG_CORRECTION_VARIABLE, y_m)
        put_level1_variable(ds_out, MIXED_STATUS_VARIABLE, st_m)
        ds_out.attrs["ml_sizing_status_counts_ml"] = _counts(st_m, STATUS_MEANINGS)
    flags = np.asarray(pred.support_flag)
    eligible_any = np.zeros(n, dtype=bool)
    for f in cfg.ml.families:
        eligible_any |= pred.status[f] == 0
    ds_out.attrs["ml_sizing_support_flag_counts_predicted"] = json.dumps({
        name: int(np.count_nonzero(eligible_any & ((flags & (1 << i)) != 0)))
        for i, name in enumerate(SUPPORT_FLAG_MEANINGS.split())})

    ml_outputs = _ml_outputs(cfg, manifest, probe)
    family = ml_selection_key(choice)
    if family is not None:
        selected, source = selected_ml_diameter(ds_out, family, cfg.ml.fallback, cfg.ml.min_n_s)
        put_level1_variable(ds_out, SELECTED_DIAMETER_VARIABLE, selected)
        put_level1_variable(ds_out, SELECTED_SOURCE_VARIABLE, source)
        ds_out[SELECTED_DIAMETER_VARIABLE].attrs["source_variable"] = DIAMETER_CATEGORIES[choice][0]
        ds_out.attrs["selected_diameter_source_counts"] = _counts(source, SOURCE_MEANINGS)
        ds_out.attrs.update(selected_diameter_attrs(selected_diameter_record(
            choice, cfg.ml.fallback, cfg.ml.min_n_s, ml_outputs)))
        logger.info("Active ML sizing with %s: %s", DIAMETER_CATEGORIES[choice][0],
                    ds_out.attrs["selected_diameter_source_counts"])

    ds_out.attrs.update(cfg.ml.attrs_for_dataset())
    ds_out.attrs.update({
        "ml_sizing_bundle_name": manifest.name,
        "ml_sizing_bundle_manifest_sha256": manifest.manifest_sha256,
        "ml_sizing_routed_probe": probe,
        "ml_sizing_feature_schema_id": FEATURE_SCHEMA_ID,
        "ml_sizing_runtime_required_sklearn": manifest.data["runtime"]["required"].get("sklearn", ""),
        **({"ml_sizing_bundle_format_version": int(manifest.version),
            "ml_sizing_feature_schema_id_edge": EDGE_FEATURE_SCHEMA_ID} if split else {}),
        "ml_sizing_training_data_note": "Models fitted on synthetic ICCP-2024 workshop images; "
                                 "no natural-cloud validation.",
    })
    ds_out.attrs.update(provenance_attrs(None, ml_outputs))
    return ds_out
