"""Helpers for ML tests: a tiny synthetic model bundle and SPIF files with real masks.

The synthetic bundle has the production layout and manifest format but tiny models fitted
on random data, so pipeline mechanics can be tested quickly.  Scientific parity with the
frozen models is tested against the exported bundle (``COPS_ML_TEST_BUNDLE``).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from cops.ml.sizing.bundle import (BUNDLE_FORMAT, BUNDLE_FORMAT_VERSION, JOBLIB_FORMAT, KNN_FORMAT,
                                   MANIFEST_NAME, SPLIT_BUNDLE_FORMAT_VERSION)
from cops.ml.schema import (FEATURE_NAMES, FEATURE_SCHEMA_ID, POPULATION_SCHEMA, STORED_FIELD_DTYPES,
                            feature_schema_digest)

REAL_BUNDLE = os.environ.get("COPS_ML_TEST_BUNDLE")

INSTRUMENTS = {
    "2DS": {"instrument_name": "2DS", "resolution_um": 10.0, "n_diodes": 128,
            "training_channel": "2DS-V", "channels": ["2DS-V", "2DS-H"]},
    "CIP": {"instrument_name": "CIP", "resolution_um": 25.0, "n_diodes": 64,
            "training_channel": "CIP", "channels": ["CIP"]},
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_test_bundle(root, y_offset=0.0, families=("knn", "rf", "hgb"), seed=0) -> Path:
    """Write a valid bundle whose models predict roughly ``y_offset`` (log space)."""
    import joblib
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

    root = Path(root)
    (root / "models").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(60, len(FEATURE_NAMES)))
    y = y_offset + 0.01 * rng.normal(size=60)
    w = np.ones(60)
    models, instruments = {}, {}
    for probe, spec in INSTRUMENTS.items():
        instruments[probe] = {**spec, "cops_config_name": probe,
                              "training_n_s_range_px": [1.0, 300.0],
                              "support_regimes": [
                                  {"name": "untested_tiny_n_s", "n_s_min_px": 0.0, "n_s_max_px": 2.0},
                                  {"name": "low_support_n_s", "n_s_min_px": 2.0, "n_s_max_px": 5.0}]}
        for fam in families:
            name = f"{fam}_{probe}"
            if fam == "knn":
                path = root / "models" / f"{name}.npz"
                params = {"n_neighbors": 3, "weights": "distance"}
                np.savez_compressed(path, X_scaled=X, y=y, w=w, scaler_mean=np.zeros(X.shape[1]),
                                    scaler_scale=np.ones(X.shape[1]), params=json.dumps(params))
                fmt = KNN_FORMAT
            else:
                path = root / "models" / f"{name}.joblib"
                est = (RandomForestRegressor(n_estimators=3, random_state=0) if fam == "rf"
                       else HistGradientBoostingRegressor(max_iter=5, random_state=0))
                joblib.dump(est.fit(X, y), path)
                params, fmt = {}, JOBLIB_FORMAT
            models[name] = {"family": fam, "probe": probe, "file": f"models/{path.name}",
                            "sha256": _sha(path), "format": fmt, "params": params,
                            "diagnostic_interval": {"halfwidth_log": 0.1, "level": 0.9}}
    manifest = {
        "bundle_format": BUNDLE_FORMAT, "bundle_format_version": BUNDLE_FORMAT_VERSION,
        "bundle_name": f"synthetic_test_{y_offset}",
        "target": {"prediction": "log(D_truth / D_s)", "reconstruction": "D_s * exp(y_hat)"},
        "feature_schema": {"id": FEATURE_SCHEMA_ID, "names": list(FEATURE_NAMES),
                           "digest": feature_schema_digest(),
                           "stored_dtypes": {k: np.dtype(v).str for k, v in STORED_FIELD_DTYPES.items()}},
        "runtime": {"fitted_with": {"sklearn": sklearn.__version__},
                    "required": {"sklearn": sklearn.__version__}},
        "instruments": instruments,
        "models": models,
    }
    (root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    return root


def _fit_model(path_stem: Path, fam: str, X, y):
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

    if fam == "knn":
        path = path_stem.with_suffix(".npz")
        params = {"n_neighbors": 3, "weights": "distance"}
        np.savez_compressed(path, X_scaled=X, y=y, w=np.ones(len(y)), scaler_mean=np.zeros(X.shape[1]),
                            scaler_scale=np.ones(X.shape[1]), params=json.dumps(params))
        return path, params, KNN_FORMAT
    path = path_stem.with_suffix(".joblib")
    est = (RandomForestRegressor(n_estimators=3, random_state=0) if fam == "rf"
           else HistGradientBoostingRegressor(max_iter=5, random_state=0))
    joblib.dump(est.fit(X, y), path)
    return path, {}, JOBLIB_FORMAT


def make_split_test_bundle(root, y_entire=-0.2, y_edge=0.3, seed=0, halfwidth=(0.1, 0.25)) -> Path:
    """Valid version-2 split bundle: entire-in models predict ~``y_entire``, edge ~``y_edge``.

    Different offsets make the population routing visible in the outputs.  The two
    populations also get different training ``N_s`` ranges and interval half-widths.
    """
    import sklearn

    root = Path(root)
    rng = np.random.default_rng(seed)
    models, populations = {}, {}
    instruments = {p: {**spec, "cops_config_name": p} for p, spec in INSTRUMENTS.items()}
    for pop, offset, hw, n_s_range in (("entire_in", y_entire, halfwidth[0], [1.0, 300.0]),
                                       ("edge", y_edge, halfwidth[1], [2.0, 200.0])):
        schema_id, names, dtypes = POPULATION_SCHEMA[pop]
        (root / "models" / pop).mkdir(parents=True)
        X = rng.normal(size=(60, len(names)))
        y = offset + 0.01 * rng.normal(size=60)
        populations[pop] = {
            "feature_schema": {"id": schema_id, "names": list(names), "digest": feature_schema_digest(pop),
                               "stored_dtypes": {k: np.dtype(v).str for k, v in dtypes.items()}},
            "support": {probe: {"training_n_s_range_px": n_s_range,
                                "support_regimes": [
                                    {"name": "untested_tiny_n_s", "n_s_min_px": 0.0, "n_s_max_px": 2.0},
                                    {"name": "low_support_n_s", "n_s_min_px": 2.0, "n_s_max_px": 5.0}]}
                        for probe in INSTRUMENTS},
            "provenance": {"source_study": f"synthetic_{pop}"},
        }
        for probe in INSTRUMENTS:
            for fam in ("knn", "rf", "hgb"):
                path, params, fmt = _fit_model(root / "models" / pop / f"{fam}_{probe}", fam, X, y)
                models[f"{pop}/{fam}_{probe}"] = {
                    "population": pop, "family": fam, "probe": probe,
                    "file": f"models/{pop}/{path.name}", "sha256": _sha(path), "format": fmt,
                    "params": params, "diagnostic_interval": {"halfwidth_log": hw, "level": 0.9}}
    manifest = {
        "bundle_format": BUNDLE_FORMAT, "bundle_format_version": SPLIT_BUNDLE_FORMAT_VERSION,
        "bundle_name": f"synthetic_split_{y_entire}_{y_edge}",
        "target": {"prediction": "log(D_truth / D_s)", "reconstruction": "D_s * exp(y_hat)"},
        "runtime": {"fitted_with": {"sklearn": sklearn.__version__},
                    "required": {"sklearn": sklearn.__version__}},
        "instruments": instruments,
        "populations": populations,
        "models": models,
    }
    (root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    return root


# ----------------------------------------------------------------------------------------
# Synthetic SPIF with real particle silhouettes
# ----------------------------------------------------------------------------------------
def particle_images(n_diodes=128):
    """List of ``(n_slices, n_diodes)`` uint8 images; 0 = shadow (COPS convention).

    Mix of complete solid/hollow/fragmented particles, one center-out image touching the
    first diode, one blank image, and center-in edge images (first diode, last diode with
    a gap in the end-diode shadow, both diodes), so every eligibility and routing path is
    exercised.
    """
    def blank(h):
        return np.ones((h, n_diodes), dtype=np.uint8)

    imgs = []
    yy, xx = np.mgrid[:21, :21]
    disk = (yy - 10) ** 2 + (xx - 10) ** 2 <= 81
    a = blank(21); a[:, 50:71][disk] = 0; imgs.append(a)                      # solid disk
    ring = disk & ((yy - 10) ** 2 + (xx - 10) ** 2 > 16)
    b = blank(21); b[:, 30:51][ring] = 0; imgs.append(b)                      # hollow ring
    c = blank(8); c[1:4, 10:14] = 0; c[5:7, 20:30] = 0; imgs.append(c)       # two fragments
    d = blank(6); d[1:5, 0:4] = 0; imgs.append(d)                             # touches diode 0
    imgs.append(blank(3))                                                     # empty
    e = blank(12); e[2:10, 60:63] = 0; imgs.append(e)                         # column-like
    f = blank(1); f[0, 70] = 0; imgs.append(f)                                # single pixel
    for k in range(5):                                                        # small drops
        g = blank(5 + k); g[1:4 + k, 40:43 + k] = 0; imgs.append(g)
    h = blank(10); h[1:9, 2:8] = 0; h[4:7, 0:2] = 0; imgs.append(h)          # center-in, first diode
    i = blank(14); i[1:13, n_diodes - 9:n_diodes - 3] = 0                     # center-in, last diode,
    i[3:5, n_diodes - 3:] = 0; i[8:10, n_diodes - 3:] = 0; imgs.append(i)    # gap on that diode
    k2 = blank(10); k2[1:9, 1:n_diodes - 1] = 0                               # center-in, both diodes
    k2[4:6, 0] = 0; k2[4:6, n_diodes - 1] = 0; imgs.append(k2)
    return imgs


def create_spif(path, project="MLTEST", group="2DS-V", instrument="2DS", resolution=10.0,
                n_diodes=128, include_tas=True, images=None, seconds=None):
    """Core-only SPIF file with the given particle images (one per ``Images`` record)."""
    import netCDF4

    imgs = particle_images(n_diodes) if images is None else images
    n = len(imgs)
    flat = np.concatenate([im.ravel() for im in imgs])
    with netCDF4.Dataset(path, "w", format="NETCDF4") as root:
        root.project = project
        root.start_date = "2026-07-03 00:00:00"
        root.institution = "Test Institution"
        g = root.createGroup(group)
        g.instrument_name = instrument
        g.createDimension("Images", n)
        g.createDimension("Pixels", flat.size)
        g.createVariable("pixels", "i4", ())[:] = n_diodes
        g.createVariable("resolution", "f4", ())[:] = resolution
        g.createVariable("arm_separation", "f4", ())[:] = 70.0
        core = g.createGroup("core")
        sec = np.asarray(seconds if seconds is not None else 1000 + np.arange(n) // 4, dtype=np.int32)
        core.createVariable("image_sec", "i4", ("Images",))[:] = sec
        core.createVariable("image_ns", "i4", ("Images",))[:] = (np.arange(n) * 1000).astype(np.int32)
        core.createVariable("image_len", "u2", ("Images",))[:] = [im.shape[0] for im in imgs]
        core.createVariable("image", "u1", ("Pixels",))[:] = flat
        if include_tas:
            core.createVariable("tas", "f4", ("Images",))[:] = np.full(n, 100.0, dtype=np.float32)
    return path


CONFIG_BASE = """[particle_image_processing]
particle_mask = 0
iRectEllipse = 0
iCalcAllDiodeStats = 0
tasMax = 150.0
{image_extra}
[particle_size_distribution]
probe_type = 2
bin_edges = np.arange(0.005, 2.565, 0.01)
SAmethod = {sa_method}
diameter_choice = {choice}
applyIntArrThresh = 0
reaccptShatrs = 0
accepted_codes = ['0', 'H', 'R']
{ml}"""


def write_config(path, choice=6, bundle=None, families="knn, rf, hgb", probe="2DS",
                 image_extra="", ml_extra="", mode=None, sa_method=0):
    """``mode=None`` omits ``ml_population_mode`` (default split)."""
    ml = ""
    if bundle is not None:
        mode_line = f"ml_population_mode = {mode}\n" if mode else ""
        ml = (f"[ml_sizing]\nml_families = {families}\nml_bundle_path = {bundle}\n"
              f"ml_model_probe = {probe}\n{mode_line}{ml_extra}\n")
    Path(path).write_text(CONFIG_BASE.format(choice=choice, ml=ml, image_extra=image_extra,
                                             sa_method=sa_method))
    return str(path)
