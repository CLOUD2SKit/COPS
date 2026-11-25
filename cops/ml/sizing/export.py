"""Export the frozen Jeju-study models into a versioned local COPS ML bundle.

Usage (from any directory; paths are arguments, nothing is embedded in COPS)::

    # version-1 entire-in bundle (legacy, ml_population_mode = entire_only)
    python -m cops.ml.sizing.export --study-dir <jeju_probe_ml_gmd> --out <bundle_dir>
    # version-2 split bundle (entire-in + center-in edge; default split mode)
    python -m cops.ml.sizing.export --study-dir <jeju_probe_ml_gmd> \
        --edge-study-dir <jeju_probe_ml_edge> --out <bundle_dir>

The exporter only *reads* the source studies.  For each study it

1. verifies every model artefact's SHA-256 against the study's per-model record and its
   combined ``model_manifest.json`` (all 12 models must be present);
2. copies the artefacts byte-for-byte (``.npz`` kNN reference sets, ``.joblib`` RF/HGB)
   and the per-model JSON records -- no model is refitted, re-tuned or re-selected;
3. reads each probe's SPIF header (instrument name, resolution, diode count, channel)
   from the study's Level-1 input files and checks it against the study configuration;
4. derives the training ``N_s`` range of each probe from its kNN reference set (the three
   families of a probe share identical training rows) and the held-out support of each
   ``N_s`` reporting bin from the saved test predictions;
5. writes ``bundle_manifest.json`` and re-loads it with :func:`load_bundle_manifest`.

For a split bundle it additionally requires identical instrument headers and fitting
runtimes in both studies, checks every recipe source file against the hashes in each
model's fit identity, and stores the 24 models under ``models/<population>/`` with the
schema, support metadata and provenance of each population kept separately.

Requires numpy, netCDF4 and pandas with a parquet engine (export only; inference does
not).  The COPS ``uioops`` environment has no parquet engine; run the exporter with a
Python that has one (e.g. pyarrow), with COPS on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from ...config import resolve_probe_config_name
from .bundle import (
    BUNDLE_FORMAT,
    BUNDLE_FORMAT_VERSION,
    JOBLIB_FORMAT,
    KNN_FORMAT,
    MANIFEST_NAME,
    SPLIT_BUNDLE_FORMAT_VERSION,
    load_bundle_manifest,
)
from ..schema import (
    FAMILIES,
    FEATURE_NAMES,
    FEATURE_SCHEMA_ID,
    POPULATION_SCHEMA,
    STORED_FIELD_DTYPES,
    feature_schema_digest,
)
from ..utils import sha256_file

PROBES = ("2DS", "HVPS", "CIP", "PIP")
CATEGORIES = ("drops", "columns", "ice")
#: Source-study N_s reporting bins (pixels), ``metrics.N_S_BINS``.
N_S_BINS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 25.0), (25.0, 50.0), (50.0, float("inf")))
#: Channels accepted beyond the training channel.  The 2DS models were fitted on 2DS-V
#: images only; applying them to the horizontal array 2DS-H (same instrument, resolution
#: and diode count) is a user decision of 2026-10-16, recorded in the manifest.
EXTRA_CHANNELS = {"2DS": {"channels": ("2DS-H",),
                          "decision": "user decision 2026-10-16: the 2DS model applies to both "
                                      "2DS-V and 2DS-H; trained and evaluated on 2DS-V only"}}
#: The source study's own minimum number of distinct held-out mask groups for reporting
#: an interval (``run.json: bootstrap.min_distinct_groups_for_ci``); reused, not tuned.
MIN_TEST_GROUPS = 10


def _bin_label(lo, hi):
    if lo == 0:
        return f"N_s<{hi:g}"
    if np.isinf(hi):
        return f"N_s>={lo:g}"
    return f"{lo:g}<=N_s<{hi:g}"


def _instrument_headers(probes_cfg: dict) -> dict:
    import netCDF4

    out = {}
    root = Path(probes_cfg["spif_root"])
    for probe in PROBES:
        p = probes_cfg["probes"][probe]
        path = root / p["file_pattern"].format(category=CATEGORIES[0])
        with netCDF4.Dataset(path) as ds:
            g = ds.groups[p["spif_group"]]
            spec = {
                "instrument_name": str(g.getncattr("instrument_name")).strip(),
                "resolution_um": float(np.asarray(g.variables["resolution"][:])),
                "n_diodes": int(np.asarray(g.variables["pixels"][:])),
                "training_channel": p["spif_group"],
                "channels": [p["spif_group"]],
            }
        if spec["resolution_um"] != float(p["resolution_um"]) or spec["n_diodes"] != int(p["n_diodes"]):
            raise SystemExit(f"{probe}: SPIF header {spec} disagrees with study config {p}")
        spec["cops_config_name"] = resolve_probe_config_name(spec["instrument_name"], spec["resolution_um"])
        spec["header_source_file"] = path.name
        extra = EXTRA_CHANNELS.get(probe)
        if extra:
            spec["channels"] += list(extra["channels"])
            spec["channel_note"] = extra["decision"]
        out[probe] = spec
    return out


def _support_tables(test_predictions: Path) -> dict:
    import pandas as pd

    df = pd.read_parquet(test_predictions, columns=["probe", "category", "group_id", "n_s_px"])
    tables = {}
    for probe in PROBES:
        rows = []
        for lo, hi in N_S_BINS:
            per_cat = {}
            for cat in CATEGORIES:
                sel = df[(df.probe == probe) & (df.category == cat) & (df.n_s_px >= lo) & (df.n_s_px < hi)]
                per_cat[cat] = {"test_rows": int(len(sel)), "test_groups": int(sel.group_id.nunique())}
            rows.append({"bin": _bin_label(lo, hi), "n_s_min_px": lo,
                         "n_s_max_px": None if np.isinf(hi) else hi, "by_category": per_cat})
        tables[probe] = rows
    return tables


def _regimes(table: list[dict], population: str | None = None) -> list[dict]:
    tiny_evidence = ("single-pixel images: present in training only; never evaluated on held-out "
                     "data in the source study") if population != "edge" else (
                    "N_s < 2 px: no edge training or held-out rows in the source study")
    regimes = []
    for row in table:
        hi = np.inf if row["n_s_max_px"] is None else row["n_s_max_px"]
        min_groups = min(c["test_groups"] for c in row["by_category"].values())
        if row["n_s_min_px"] == 0:
            regimes.append({"name": "untested_tiny_n_s", "n_s_min_px": 0.0, "n_s_max_px": hi,
                            "min_category_test_groups": min_groups,
                            "evidence": tiny_evidence})
        elif min_groups < MIN_TEST_GROUPS:
            regimes.append({"name": "low_support_n_s", "n_s_min_px": row["n_s_min_px"],
                            "n_s_max_px": hi, "min_category_test_groups": min_groups,
                            "evidence": f"some category has fewer than {MIN_TEST_GROUPS} distinct "
                                        "held-out mask groups in this N_s bin"})
    # JSON has no infinity: an open upper bound is stored as a very large number.
    for r in regimes:
        if np.isinf(r["n_s_max_px"]):
            r["n_s_max_px"] = 1e30
    return regimes


def _training_n_s_range(knn_npz: Path, train_rows: int) -> list[float]:
    with np.load(knn_npz, allow_pickle=False) as z:
        if z["X_scaled"].shape[0] != train_rows:
            raise SystemExit(f"{knn_npz.name}: {z['X_scaled'].shape[0]} rows, record says {train_rows}")
        # Column 0 is log_n_s; undo the training standardization.
        log_n_s = z["X_scaled"][:, 0] * z["scaler_scale"][0] + z["scaler_mean"][0]
    return [float(np.exp(log_n_s.min())), float(np.exp(log_n_s.max()))]


#: Per-population source layout: recipe package directory and recipe files whose hashes
#: are recorded (and checked against each model's fit identity).
_RECIPES = {
    "entire_in": ("jgmd", ("features.py", "masks.py")),
    "edge": ("jedge", ("features.py", "masks.py", "edge_features.py")),
}
_POPULATION_TEXT = {
    "entire_in": {
        "description": "complete (entire-in) images; source study jeju_probe_ml_gmd",
        "routing": "all_in == 1, ParticleTouchingEdge == 0 (split mode also center_in == 1)",
        "limitations": [
            "synthetic workshop training/test data; no natural-cloud validation",
            "single frozen split, one fitted realisation per model",
            "single-pixel images untested; small images can fail badly (source REVIEW.md)",
            "calibration intervals are diagnostics without a coverage guarantee",
        ],
    },
    "edge": {
        "description": "center-in images touching the first and/or last diode; source study "
                       "jeju_probe_ml_edge",
        "routing": "all_in == 0, center_in == 1, ParticleTouchingEdge in {1, 2}; mask edge "
                   "contact and COPS center-in rule consistent with the stored flags",
        "limitations": [
            "synthetic workshop training/test data; no natural-cloud validation",
            "single frozen split, one fitted realisation per model",
            "a truncated image does not determine the full particle uniquely; errors grow with "
            "the fraction of the particle on the array edge (source REPORT.md)",
            "very small truncated images (2 <= N_s < 5 px) are ambiguous and can be over-corrected",
            "Korolev correction not applicable to edge-touching images",
            "calibration intervals are diagnostics without a coverage guarantee",
        ],
    },
}


def _read_population(study_dir: Path, out: Path, population: str | None) -> dict:
    """Verify, copy and describe the 12 models of one study.

    ``population`` None is the version-1 layout (files directly under ``models/``).
    """
    study_dir = Path(study_dir).resolve()
    full = study_dir / "results" / "full"
    probes_cfg = json.loads((study_dir / "config" / "probes.json").read_text())
    combined = json.loads((full / "model_manifest.json").read_text())
    names = sorted(f"{f}_{p}" for f in FAMILIES for p in PROBES)
    if sorted(combined) != names:
        raise SystemExit(f"{study_dir.name}: study manifest has models {sorted(combined)}, expected {names}")
    pkg, recipe_files = _RECIPES[population or "entire_in"]
    src_dir = study_dir / "src" / pkg
    recipe_sha = {n: sha256_file(src_dir / n) for n in recipe_files}

    instruments = _instrument_headers(probes_cfg)
    support = _support_tables(full / "test_predictions.parquet")
    sub = Path(population) if population else Path()
    (out / "models" / sub).mkdir(parents=True)
    (out / "provenance" / sub / "model_records").mkdir(parents=True)

    models, runtimes, training = {}, set(), {}
    for name in names:
        rec_path = full / "models" / f"{name}.json"
        rec = json.loads(rec_path.read_text())
        if rec != combined[name]:
            raise SystemExit(f"{name}: per-model record differs from model_manifest.json")
        src = full / "models" / rec["model_file"]
        if sha256_file(src) != rec["model_sha256"]:
            raise SystemExit(f"{name}: artefact checksum differs from its fitting record")
        fitted_sources = rec["fit_identity"].get("sources", {})
        stale = [n for n, h in recipe_sha.items() if n in fitted_sources and fitted_sources[n] != h]
        if population and stale:
            raise SystemExit(f"{study_dir.name}/{name}: recipe files {stale} differ from the fitted ones")
        shutil.copy2(src, out / "models" / sub / src.name)
        shutil.copy2(rec_path, out / "provenance" / sub / "model_records" / rec_path.name)
        if sha256_file(out / "models" / sub / src.name) != rec["model_sha256"]:
            raise SystemExit(f"{name}: copy is not byte-identical")
        fam = rec["family"]
        runtimes.add(json.dumps(rec["fit_identity"]["packages"], sort_keys=True))
        entry = {
            "family": fam, "probe": rec["probe"],
            "file": f"models/{(sub / src.name).as_posix()}",
            "sha256": rec["model_sha256"], "bytes": rec["model_bytes"],
            "format": KNN_FORMAT if fam == "knn" else JOBLIB_FORMAT,
            "params": rec["selected_params"] if fam == "knn" else {**rec["fixed_params"], **rec["selected_params"]},
            "source_record": f"provenance/{(sub / 'model_records' / rec_path.name).as_posix()}",
            "source_record_sha256": sha256_file(rec_path),
            "fit_fingerprint": rec["fingerprint"],
            "fit_identity_digest": rec["fit_identity"]["digest"],
            "fitted_at": rec["fitted_at"],
            "train_rows": rec["train_rows"],
            "train_rows_by_category": rec["train_rows_by_category"],
            "sample_weighting": rec["sample_weighting"],
            "validation_objective_best": rec["validation_objective_best"],
            "diagnostic_interval": {
                "level": rec["interval_level"], "halfwidth_log": rec["interval_halfwidth_log"],
                "n_calibration": rec["interval_n_calibration"], "note": rec["interval_note"]},
        }
        if population:
            entry = {"population": population, **entry}
        if fam == "knn":
            entry["knn_unique_training_vectors"] = rec["knn_unique_training_vectors"]
            entry["knn_neighbourhood_rule"] = rec["knn_neighbourhood_rule"]
            training[rec["probe"]] = {"training_n_s_range_px": _training_n_s_range(src, rec["train_rows"]),
                                      "training_rows": rec["train_rows"]}
        models[name] = entry
    if len(runtimes) != 1:
        raise SystemExit(f"models were fitted with different runtimes: {runtimes}")
    support_meta = {probe: {**training[probe], "held_out_support_by_n_s_bin": support[probe],
                            "support_regimes": _regimes(support[probe], population)} for probe in PROBES}
    docs = {n: sha256_file(study_dir / n) for n in ("REVIEW.md", "REPORT.md", "SELF_CHECK.md")
            if (study_dir / n).is_file()}
    return {
        "study_dir": study_dir, "models": models, "instruments": instruments, "support": support_meta,
        "fitted_with": json.loads(runtimes.pop()), "recipe_sha256": recipe_sha, "docs_sha256": docs,
        "model_manifest_sha256": sha256_file(full / "model_manifest.json"),
        "test_predictions_sha256": sha256_file(full / "test_predictions.parquet"),
        "held_out_test_rows": int(sum(c["test_rows"] for p in support.values()
                                      for r in p for c in r["by_category"].values())),
    }


def export(study_dir: Path, out: Path, bundle_name: str, edge_study_dir: Path | None = None) -> Path:
    """Export a version-1 bundle, or a version-2 split bundle when ``edge_study_dir`` is given."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to write into non-empty {out}")
    if edge_study_dir is not None:
        return _export_split(Path(study_dir), Path(edge_study_dir), out, bundle_name)
    study_dir = Path(study_dir).resolve()
    pop = _read_population(study_dir, out, None)
    instruments = pop["instruments"]
    for probe in PROBES:
        instruments[probe].update(pop["support"][probe])
    fitted_with = pop["fitted_with"]
    manifest = {
        "bundle_format": BUNDLE_FORMAT,
        "bundle_format_version": BUNDLE_FORMAT_VERSION,
        "bundle_name": bundle_name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "description": ("Frozen per-probe kNN / random-forest / histogram-gradient-boosting "
                        "corrections of the COPS minimum-enclosing-circle diameter D_s, fitted "
                        "on synthetic ICCP-2024 workshop images (drops, columns, ice) in the "
                        "jeju_probe_ml_gmd study. Not validated on natural-cloud data."),
        "target": {"prediction": "log(D_truth / D_s)", "reconstruction": "D_s * exp(y_hat)",
                   "diameter_units": "um", "output_variables": {f: f"D_s_{f}" for f in FAMILIES}},
        "feature_schema": {
            "id": FEATURE_SCHEMA_ID, "names": list(FEATURE_NAMES), "digest": feature_schema_digest(),
            "stored_dtypes": {k: np.dtype(v).str for k, v in STORED_FIELD_DTYPES.items()},
            "source_recipe_sha256": pop["recipe_sha256"],
        },
        "runtime": {"fitted_with": fitted_with, "required": {"sklearn": fitted_with["sklearn"]}},
        "instruments": instruments,
        "models": pop["models"],
        "provenance": {
            "source_study": study_dir.name,
            "source_model_manifest_sha256": pop["model_manifest_sha256"],
            "source_test_predictions_sha256": pop["test_predictions_sha256"],
            "source_review_sha256": sha256_file(study_dir / "REVIEW.md"),
            "held_out_test_rows": pop["held_out_test_rows"],
            "limitations": _POPULATION_TEXT["entire_in"]["limitations"],
        },
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    load_bundle_manifest(out)  # validates what was written
    return out / MANIFEST_NAME


#: Instrument header fields that must agree between the two studies of a split bundle.
_SHARED_HEADER_KEYS = ("instrument_name", "resolution_um", "n_diodes", "training_channel",
                       "channels", "cops_config_name")


def _export_split(study_dir: Path, edge_study_dir: Path, out: Path, bundle_name: str) -> Path:
    pops = {"entire_in": _read_population(study_dir, out, "entire_in"),
            "edge": _read_population(edge_study_dir, out, "edge")}
    a, b = pops["entire_in"], pops["edge"]
    for probe in PROBES:
        ha = {k: a["instruments"][probe].get(k) for k in _SHARED_HEADER_KEYS}
        hb = {k: b["instruments"][probe].get(k) for k in _SHARED_HEADER_KEYS}
        if ha != hb:
            raise SystemExit(f"{probe}: instrument headers differ between studies: {ha} vs {hb}")
    if a["fitted_with"] != b["fitted_with"]:
        raise SystemExit(f"studies were fitted with different runtimes: {a['fitted_with']} vs {b['fitted_with']}")
    instruments = {probe: {**a["instruments"][probe],
                           "header_source_file": {pop: pops[pop]["instruments"][probe]["header_source_file"]
                                                  for pop in pops}}
                   for probe in PROBES}
    models = {f"{pop}/{name}": entry for pop, d in pops.items() for name, entry in d["models"].items()}
    populations = {}
    for pop, d in pops.items():
        schema_id, names, dtypes = POPULATION_SCHEMA[pop]
        populations[pop] = {
            "description": _POPULATION_TEXT[pop]["description"],
            "routing": _POPULATION_TEXT[pop]["routing"],
            "feature_schema": {
                "id": schema_id, "names": list(names), "digest": feature_schema_digest(pop),
                "stored_dtypes": {k: np.dtype(v).str for k, v in dtypes.items()},
                "source_recipe_sha256": d["recipe_sha256"],
            },
            "support": d["support"],
            "provenance": {
                "source_study": d["study_dir"].name,
                "source_model_manifest_sha256": d["model_manifest_sha256"],
                "source_test_predictions_sha256": d["test_predictions_sha256"],
                "source_documents_sha256": d["docs_sha256"],
                "held_out_test_rows": d["held_out_test_rows"],
                "limitations": _POPULATION_TEXT[pop]["limitations"],
            },
        }
    fitted_with = a["fitted_with"]
    manifest = {
        "bundle_format": BUNDLE_FORMAT,
        "bundle_format_version": SPLIT_BUNDLE_FORMAT_VERSION,
        "bundle_name": bundle_name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "description": ("Frozen per-probe kNN / random-forest / histogram-gradient-boosting "
                        "corrections of the COPS minimum-enclosing-circle diameter D_s for two "
                        "populations: complete entire-in images (jeju_probe_ml_gmd) and center-in "
                        "images touching an end diode (jeju_probe_ml_edge). Fitted on synthetic "
                        "ICCP-2024 workshop images (drops, columns, ice). Not validated on "
                        "natural-cloud data."),
        "target": {"prediction": "log(D_truth / D_s)", "reconstruction": "D_s * exp(y_hat)",
                   "diameter_units": "um", "output_variables": {f: f"D_s_{f}" for f in FAMILIES}},
        "runtime": {"fitted_with": fitted_with, "required": {"sklearn": fitted_with["sklearn"]}},
        "instruments": instruments,
        "populations": populations,
        "models": models,
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    load_bundle_manifest(out)  # validates what was written (complete 24-model split bundle)
    return out / MANIFEST_NAME


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study-dir", required=True, type=Path, help="entire-in study (jeju_probe_ml_gmd)")
    ap.add_argument("--edge-study-dir", type=Path, default=None,
                    help="center-in edge study (jeju_probe_ml_edge); writes a version-2 split bundle")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--bundle-name", default=None,
                    help="default jeju_gmd_tabular_v1, or jeju_split_tabular_v2 with --edge-study-dir")
    args = ap.parse_args(argv)
    name = args.bundle_name or ("jeju_split_tabular_v2" if args.edge_study_dir else "jeju_gmd_tabular_v1")
    path = export(args.study_dir, args.out, name, args.edge_study_dir)
    print(f"wrote {path} (sha256 {sha256_file(path)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
