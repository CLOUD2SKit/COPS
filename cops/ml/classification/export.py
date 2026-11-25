"""Export frozen classifier runs into a portable COPS bundle.

Usage (from the repository root)::

    python -m cops.ml.classification.export \
        --entire-run <full_sizing_entire run dir> --edge-run <full_sizing_edge run dir> \
        --out models/classification/<bundle_name>

Only this trusted export step imports the source study's custom ``jpsc`` estimator.
Production kNN loading uses numeric ``.npz`` state and never imports ``jpsc``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from ..errors import BundleIntegrityError
from ..schema import FAMILIES, POPULATION_SCHEMA, POPULATIONS, feature_schema_digest
from ..utils import sha256_file
from .bundle import (BUNDLE_FORMAT, BUNDLE_FORMAT_VERSION, FITTED_SKLEARN, JOBLIB_FORMAT,
                     KNN_FORMAT, MANIFEST_NAME)
from .schema import CLASS_NAMES
PROBES = ("2DS", "CIP", "HVPS", "PIP")


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleIntegrityError(f"cannot read trusted source record {path}: {exc}") from exc


def _verify_recorded_file(root: Path, relative: str, expected: str) -> None:
    path = root / relative
    if not path.is_file() or sha256_file(path) != expected:
        raise BundleIntegrityError(f"source run file/hash mismatch: {path}")


def _load_run(root, population: str) -> dict:
    root = Path(root).expanduser().resolve()
    manifest_path = root / "manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != 2 or manifest.get("population") != population:
        raise BundleIntegrityError(f"{root} is not the expected schema-v2 {population!r} run")
    if manifest.get("models_are_uncalibrated") is not True:
        raise BundleIntegrityError(f"{root} does not record uncalibrated probabilities")
    if tuple(manifest.get("data_audit", {}).get("selected_probes", ())) != PROBES:
        raise BundleIntegrityError(f"{root} probe order/scope differs from {PROBES}")
    if manifest.get("feature_names") != list(POPULATION_SCHEMA[population][1]):
        raise BundleIntegrityError(f"{root} feature names/order differ from COPS")
    if manifest.get("runtime", {}).get("packages", {}).get("scikit-learn") != FITTED_SKLEARN:
        raise BundleIntegrityError(f"{root} was not fitted with scikit-learn {FITTED_SKLEARN}")
    for name, digest in manifest.get("models", {}).items():
        _verify_recorded_file(root, f"models/{name}", digest)
    required = {f"{family}_{probe}.joblib" for family in FAMILIES for probe in PROBES}
    if not required.issubset(manifest.get("models", {})):
        raise BundleIntegrityError(f"{root} lacks required fitted classifiers")
    for relative, digest in manifest.get("source_code_sha256", {}).items():
        _verify_recorded_file(root, f"code_snapshot/{relative}", digest)
    for relative in ("effective_config.json", "data_audit.json"):
        digest = manifest.get("output_sha256", {}).get(relative)
        if not digest:
            raise BundleIntegrityError(f"{root} lacks output hash for {relative}")
        _verify_recorded_file(root, relative, digest)
    verification = _read_json(root / "independent_verification.json")
    checks = (verification.get("passed") is True,
              verification.get("input_output_and_runtime_source_hashes_match") is True,
              verification.get("current_runtime_sources_match_recorded_run") is True,
              verification.get("exact_sizing_train_val_cal_test_row_parity") is True)
    if not all(checks):
        raise BundleIntegrityError(f"{root} did not pass frozen independent verification")
    config = _read_json(root / "effective_config.json")
    if (config.get("target") != "synthetic_source_category"
            or config.get("class_order") != list(CLASS_NAMES)
            or config.get("population") != population):
        raise BundleIntegrityError(f"{root} effective configuration is incompatible")
    return {"root": root, "manifest": manifest, "config": config,
            "verification": verification, "manifest_sha256": sha256_file(manifest_path)}


def _cache_specs(manifest: dict, population: str) -> dict:
    source_hashes = manifest.get("source_hashes", {})
    caches = (source_hashes.get("caches", {}) if population == "entire_in"
              else source_hashes.get("edge", {}).get("caches", {}))
    out = {}
    for probe in PROBES:
        specs = [record.get("file_spec", {}) for key, record in caches.items()
                 if key.split("/", 1)[0] == probe]
        if not specs:
            raise BundleIntegrityError(f"source provenance has no file specs for {probe}")
        fields = ("probe", "spif_group", "resolution_um", "n_diodes")
        first = {key: specs[0].get(key) for key in fields}
        if any({key: spec.get(key) for key in fields} != first for spec in specs[1:]):
            raise BundleIntegrityError(f"source file specs disagree within probe {probe}")
        out[probe] = first
    return out


def _instrument_specs(entire: dict, edge: dict) -> dict:
    a = _cache_specs(entire["manifest"], "entire_in")
    b = _cache_specs(edge["manifest"], "edge")
    if a != b:
        raise BundleIntegrityError("entire-in and edge runs disagree on instrument specs")
    return {probe: {
        "instrument_name": probe,
        "resolution_um": float(spec["resolution_um"]),
        "n_diodes": int(spec["n_diodes"]),
        "training_channel": spec["spif_group"],
        "channels": [spec["spif_group"]],
    } for probe, spec in a.items()}


def _load_trusted_joblib(run: dict, path: Path):
    import joblib
    snapshot_src = str(run["root"] / "code_snapshot" / "src")
    sys.path.insert(0, snapshot_src)
    try:
        return joblib.load(path)
    finally:
        sys.path.remove(snapshot_src)


def _portable_knn_state(model) -> tuple[dict, dict]:
    classes = np.asarray(model.classes_)
    if classes.dtype.kind not in "iu" or not np.array_equal(classes, [0, 1, 2]):
        raise BundleIntegrityError("source kNN classes are not integer [0, 1, 2]")
    algorithm = getattr(model, "algorithm", "brute")
    if algorithm == "collapsed_exact":
        X_unique = np.asarray(model._X_unique_scaled, dtype=np.float64)
        counts = np.asarray(model._unique_counts, dtype=np.int64)
        class_sums = np.asarray(model._unique_class_weight_sums, dtype=np.float64)
    elif algorithm == "brute":
        X = np.asarray(model._X_scaled, dtype=np.float64)
        y = np.asarray(model._y_encoded, dtype=np.int64)
        weights = np.asarray(model._sample_weight, dtype=np.float64)
        X_unique, inverse, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
        flat = inverse * 3 + y
        class_sums = np.bincount(flat, weights=weights,
                                 minlength=len(X_unique) * 3).reshape(len(X_unique), 3)
    else:
        raise BundleIntegrityError(f"unsupported source kNN algorithm {algorithm!r}")
    params = {"n_neighbors": int(model.n_neighbors), "weights": str(model.weights),
              "chunk_size": int(model.chunk_size),
              "deduplicate_queries": bool(getattr(model, "deduplicate_queries", False))}
    arrays = {"X_unique_scaled": X_unique, "unique_counts": counts,
              "unique_class_weight_sums": class_sums,
              "scaler_mean": np.asarray(model.scaler_.mean_, dtype=np.float64),
              "scaler_scale": np.asarray(model.scaler_.scale_, dtype=np.float64),
              "classes": classes.astype(np.int64), "params": json.dumps(params, sort_keys=True)}
    return arrays, params


def export_classification_bundle(entire_run, edge_run, out) -> Path:
    """Export two verified frozen runs; refuse to overwrite non-empty output."""
    entire = _load_run(entire_run, "entire_in")
    edge = _load_run(edge_run, "edge")
    out = Path(out).expanduser()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise BundleIntegrityError(f"refusing to overwrite non-empty output {out}")
    for path in (out / "models" / "entire_in", out / "models" / "edge",
                 out / "provenance" / "entire_in", out / "provenance" / "edge"):
        path.mkdir(parents=True, exist_ok=True)
    models = {}
    for population, run in (("entire_in", entire), ("edge", edge)):
        for relative in ("manifest.json", "effective_config.json", "data_audit.json",
                         "independent_verification.json"):
            shutil.copy2(run["root"] / relative, out / "provenance" / population / relative)
        for probe in PROBES:
            for family in FAMILIES:
                source = run["root"] / "models" / f"{family}_{probe}.joblib"
                if family == "knn":
                    target = out / "models" / population / f"knn_{probe}.npz"
                    arrays, params = _portable_knn_state(_load_trusted_joblib(run, source))
                    np.savez_compressed(target, **arrays)
                    fmt = KNN_FORMAT
                else:
                    target = out / "models" / population / source.name
                    shutil.copy2(source, target)
                    if sha256_file(target) != sha256_file(source):
                        raise BundleIntegrityError(f"byte-identical copy failed for {source}")
                    params, fmt = {}, JOBLIB_FORMAT
                name = f"{population}/{family}_{probe}"
                models[name] = {"population": population, "family": family, "probe": probe,
                                "file": target.relative_to(out).as_posix(),
                                "sha256": sha256_file(target), "format": fmt, "params": params,
                                "source_file": source.name, "source_sha256": sha256_file(source)}
    module_root = Path(__file__).resolve().parent
    runs = (("entire_in", entire), ("edge", edge))
    manifest = {
        "bundle_format": BUNDLE_FORMAT, "bundle_format_version": BUNDLE_FORMAT_VERSION,
        "bundle_name": f"classification_{entire['manifest']['run_name']}_{edge['manifest']['run_name']}",
        "task": "synthetic_source_category",
        "classes": {"labels": [0, 1, 2], "names": list(CLASS_NAMES),
                    "source_class_codes": {"unknown": 0, "drops": 1, "columns": 2, "ice": 3}},
        "phase": {"liquid_classes": ["drops"], "ice_classes": ["columns", "ice"],
                  "tie": "liquid", "codes": {"unknown": 0, "liquid": 1, "ice": 2}},
        "runtime": {"fitted_with": {"sklearn": FITTED_SKLEARN},
                    "required": {"sklearn": FITTED_SKLEARN},
                    "source_sha256": {
                        f"cops/ml/classification/{name}": sha256_file(module_root / name)
                        for name in ("bundle.py", "inference.py", "knn.py")}},
        "feature_schemas": {population: {"id": POPULATION_SCHEMA[population][0],
                                         "names": list(POPULATION_SCHEMA[population][1]),
                                         "digest": feature_schema_digest(population)}
                            for population in POPULATIONS},
        "instruments": _instrument_specs(entire, edge), "models": models,
        "provenance": {population: {
            "source_run": run["manifest"]["run_name"],
            "source_manifest_sha256": run["manifest_sha256"],
            "source_code_sha256": run["manifest"]["source_code_sha256"],
            "source_hashes": run["manifest"]["source_hashes"],
            "records": {relative: sha256_file(out / "provenance" / population / relative)
                        for relative in ("manifest.json", "effective_config.json", "data_audit.json",
                                         "independent_verification.json")}}
                       for population, run in runs}}
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entire-run", required=True)
    parser.add_argument("--edge-run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    export_classification_bundle(args.entire_run, args.edge_run, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

