"""End-to-end Level-1/Level-2 NetCDF processing with ML sizing (synthetic bundles).

Covers diagnostic vs active modes, geometry-only processing without TAS, serial vs
chunked equivalence, NetCDF round-trip metadata, stale-output reuse and configuration
failures that must never become a silent fallback.  Every test runs twice: legacy
``ml_population_mode = entire_only`` with version-1 bundles, and the default split mode
(``ml_population_mode`` omitted) with version-2 split bundles.
"""

import json
import subprocess
import sys
from collections import namedtuple

import netCDF4
import numpy as np
import pytest
import xarray as xr

pytest.importorskip("sklearn")

from cops.analysis import (process_spif_image_append_level1_data as level1,  # noqa: E402
                           process_spif_level1_append_level2_data as level2)
from cops.ml.errors import (BundleIntegrityError, StaleOutputError,  # noqa: E402
                            UnsupportedInstrumentError)

from ml_test_support import (create_spif, make_split_test_bundle, make_test_bundle,  # noqa: E402
                             write_config as _write_config)

G = "2DS-V"
RAW_KEEP = ("D_s", "D_eq", "N_s", "ParticleArea", "ParticleAutoReject", "particle_mass", "area_ratio")
LEGACY_SELECTED_ATTRS = {
    "selected_diameter_selection": "effective_diameter_selection",
    "selected_diameter_selection_signature": "effective_diameter_selection_signature",
    "selected_diameter_source_counts": "effective_diameter_source_counts",
}


Bundles = namedtuple("Bundles", "a b mode")
MODE = {"mode": None}


def write_config(path, **kw):
    """Test config in the current fixture mode (entire_only explicit; split by omission)."""
    if kw.get("bundle") is not None and "mode" not in kw and MODE["mode"] == "entire_only":
        kw["mode"] = "entire_only"
    return _write_config(path, **kw)


@pytest.fixture(scope="module", params=["entire_only", "split"])
def bundles(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"bundles_{request.param}")
    MODE["mode"] = request.param
    if request.param == "entire_only":
        return Bundles(make_test_bundle(root / "a", y_offset=-0.2),
                       make_test_bundle(root / "b", y_offset=0.3, seed=1), "entire_only")
    return Bundles(make_split_test_bundle(root / "a", y_entire=-0.2, y_edge=0.1),
                   make_split_test_bundle(root / "b", y_entire=0.3, y_edge=-0.1, seed=1), "split")


def _run(tmp_path, name, cfg, levels=(1, 2), method="serial", **kw):
    src = create_spif(tmp_path / f"{name}.in.nc", **kw)
    l1, l2 = tmp_path / f"{name}.l1.nc", tmp_path / f"{name}.l2.nc"
    if 1 in levels:
        level1(str(src), str(l1), parallel_method=method, num_workers=2, config_path=cfg)
    if 2 in levels:
        level2(str(l1), str(l2), parallel_method="serial", config_path=cfg)
    return src, l1, l2


def _open(path, sub):
    return xr.open_dataset(path, group=f"{G}/{sub}", decode_times=False)


def test_diagnostic_mode_keeps_selected_raw_products(tmp_path, bundles):
    _, _, raw_l2 = _run(tmp_path, "raw", write_config(tmp_path / "raw.ini"))
    _, _, diag_l2 = _run(tmp_path, "diag", write_config(tmp_path / "diag.ini", bundle=bundles[0]))
    with _open(raw_l2, "level-1") as r, _open(diag_l2, "level-1") as d:
        for k in RAW_KEEP:
            np.testing.assert_array_equal(r[k].values, d[k].values)
        for f in ("knn", "rf", "hgb"):
            assert d[f"D_s_{f}"].attrs["units"] == "um" and d[f"D_s_{f}"].dtype == np.float32
            ok = d[f"ml_status_{f}"].values == 0
            assert ok.any() and (~ok).any()
            assert np.isnan(d[f"D_s_{f}"].values[~ok]).all()
            np.testing.assert_allclose(d[f"D_s_{f}"].values[ok],
                                       d["D_s"].values[ok] * np.exp(d[f"ml_y_hat_{f}"].values[ok]),
                                       rtol=1e-6)
        assert "D_selected" not in d and "ml_sizing_outputs_signature" in d.attrs
    with _open(raw_l2, "level-2") as r, _open(diag_l2, "level-2") as d:
        np.testing.assert_array_equal(r["n_D"].values, d["n_D"].values)


def test_active_mode_uses_selected_diameter_in_level1_and_level2(tmp_path, bundles):
    _, _, l2 = _run(tmp_path, "act", write_config(tmp_path / "act.ini", choice=10, bundle=bundles[0]))
    with _open(l2, "level-1") as d:
        st = d["ml_status_hgb"].values
        eff = d["D_selected"].values
        assert "D_effective" not in d and "D_effective_source" not in d
        assert not set(LEGACY_SELECTED_ATTRS.values()).intersection(d.attrs)
        np.testing.assert_array_equal(eff[st == 0], d["D_s_hgb"].values[st == 0])
        np.testing.assert_array_equal(eff[st != 0], d["D_s"].values[st != 0])
        np.testing.assert_array_equal(d["D_selected_source"].values, np.where(st == 0, 0, 1))
        counts = json.loads(d.attrs["selected_diameter_source_counts"])
        assert counts["ml_prediction"] == int((st == 0).sum())
        assert counts["fallback_D_s_ml_unavailable"] == int((st != 0).sum())
    # Independent control: ordinary choice 6 with D_s replaced by D_selected.
    src = create_spif(tmp_path / "ctl.in.nc")
    ctl_l1 = tmp_path / "ctl.l1.nc"
    level1(str(src), str(ctl_l1), parallel_method="serial", config_path=write_config(tmp_path / "ctl.ini"))
    with _open(l2, "level-1") as act, _open(ctl_l1, "level-1") as ctl:
        ds = ctl.load()
    ds["D_s"] = ("particle", act_eff := eff)
    from cops.analysis import apply_level1_bulk_properties_and_qc
    from cops.config import ProbeProcessingConfig
    from configparser import ConfigParser
    parser = ConfigParser()
    parser.read(write_config(tmp_path / "ctl2.ini"))
    core = xr.open_dataset(src, group=f"{G}/core", decode_times=False).load()
    for k in ("particle_mass", "area_ratio", "particle_vt", "particle_phase"):
        ds = ds.drop_vars(k)
    oracle = apply_level1_bulk_properties_and_qc(ds, core, ProbeProcessingConfig.from_parser(parser))
    with _open(l2, "level-1") as act:
        for k in ("particle_mass", "area_ratio", "particle_vt", "particle_phase"):
            np.testing.assert_array_equal(act[k].values, oracle[k].values)
        assert not np.array_equal(act["D_s"].values, act_eff)       # raw D_s preserved
    with _open(l2, "level-2") as l2ds:
        assert l2ds.attrs["Diameter_Definition"].startswith("D_s_hgb")
        assert json.loads(l2ds.attrs["level2_selected_diameter_source_counts"]) == counts


def test_geometry_only_ml_without_tas_then_level2(tmp_path, bundles):
    cfg = write_config(tmp_path / "geo.ini", choice=8, bundle=bundles[0], image_extra="applyLevel1BulkAndQC = 0")
    src = create_spif(tmp_path / "geo.in.nc", include_tas=False)
    l1 = tmp_path / "geo.l1.nc"
    level1(str(src), str(l1), parallel_method="serial", config_path=cfg)
    with _open(l1, "level-1") as d:
        assert "D_selected" in d and "particle_mass" not in d and "diameter_selection" not in d.attrs
    l2 = tmp_path / "geo.l2.nc"
    level1_tas = tmp_path / "geo_tas.l1.nc"
    level1(str(create_spif(tmp_path / "geo2.in.nc", include_tas=False)), str(level1_tas),
           parallel_method="serial", config_path=cfg, tas=100.0)
    level2(str(level1_tas), str(l2), parallel_method="serial", config_path=cfg)
    with _open(l2, "level-2") as d:
        assert '"diameter_choice": 8' in d.attrs["diameter_selection"]


def test_2ds_horizontal_channel_uses_2ds_model(tmp_path, bundles):
    """2DS-H routes to the 2DS model (user decision); predictions match the 2DS-V run."""
    cfg = write_config(tmp_path / "h.ini", choice=8, bundle=bundles[0])
    src_h = create_spif(tmp_path / "h.in.nc", group="2DS-H")
    level1(str(src_h), str(tmp_path / "h.l1.nc"), parallel_method="serial", config_path=cfg)
    _, v1, _ = _run(tmp_path, "v", cfg, levels=(1,))
    with xr.open_dataset(tmp_path / "h.l1.nc", group="2DS-H/level-1", decode_times=False) as h, \
            _open(v1, "level-1") as v:
        assert h.attrs["ml_sizing_routed_probe"] == "2DS"
        for k in ("D_s_knn", "ml_status_knn", "D_selected"):
            np.testing.assert_array_equal(h[k].values, v[k].values)


def test_serial_and_chunked_processing_agree(tmp_path, bundles):
    cfg = write_config(tmp_path / "c.ini", choice=8, bundle=bundles[0])
    _, s1, _ = _run(tmp_path, "ser", cfg, levels=(1,))
    _, c1, _ = _run(tmp_path, "chk", cfg, levels=(1,), method="concurrent_futures")
    with _open(s1, "level-1") as a, _open(c1, "level-1") as b:
        for k in ("D_s_knn", "ml_status_knn", "D_s_rf", "D_s_hgb", "D_selected", "particle_mass"):
            np.testing.assert_array_equal(a[k].values, b[k].values)


def test_stale_reuse_is_refused(tmp_path, bundles):
    raw_cfg = write_config(tmp_path / "raw.ini")
    act_cfg = write_config(tmp_path / "act.ini", choice=8, bundle=bundles[0])
    other_bundle = write_config(tmp_path / "act_b.ini", choice=8, bundle=bundles[1])
    other_family = write_config(tmp_path / "act_hgb.ini", choice=10, bundle=bundles[0])
    cutoff = write_config(tmp_path / "act_cut.ini", choice=8, bundle=bundles[0], ml_extra="ml_min_n_s = 3")
    diag_b = write_config(tmp_path / "diag_b.ini", bundle=bundles[1])
    src, l1, l2 = _run(tmp_path, "s", act_cfg)
    for cfg in (raw_cfg, other_bundle, other_family, cutoff):
        with pytest.raises(StaleOutputError):
            level1(str(src), str(l1), parallel_method="serial", config_path=cfg)
        with pytest.raises(StaleOutputError):
            level2(str(l1), str(l2), parallel_method="serial", config_path=cfg)
    with pytest.raises(StaleOutputError):                       # diagnostic bundle change
        level2(str(l1), str(l2), parallel_method="serial", config_path=diag_b)
    level1(str(src), str(l1), parallel_method="serial", config_path=act_cfg)   # same: skip ok
    level2(str(l1), str(l2), parallel_method="serial", config_path=act_cfg)
    # Raw Level-1 bulk cannot feed active Level-2.
    rsrc, rl1, _ = _run(tmp_path, "r", raw_cfg, levels=(1,))
    with pytest.raises(StaleOutputError):
        level2(str(rl1), str(tmp_path / "r.l2b.nc"), parallel_method="serial", config_path=act_cfg)
    with pytest.raises(StaleOutputError):                       # raw group -> ML request
        level1(str(rsrc), str(rl1), parallel_method="serial", config_path=act_cfg)


def test_geometry_only_stale_selected_diameter_is_refused(tmp_path, bundles):
    """Executed review case: no TAS, bulk/QC off; changing family/cutoff must not skip."""
    def cfg(name, choice, extra=""):
        return write_config(tmp_path / name, choice=choice, bundle=bundles[0],
                            image_extra="applyLevel1BulkAndQC = 0", ml_extra=extra)
    src = create_spif(tmp_path / "g.in.nc", include_tas=False)
    l1 = tmp_path / "g.l1.nc"
    hgb = cfg("hgb.ini", 10)
    level1(str(src), str(l1), parallel_method="serial", config_path=hgb)
    with _open(l1, "level-1") as d:
        assert '"diameter_choice": 10' in d.attrs["selected_diameter_selection"]
        assert "diameter_selection" not in d.attrs            # no bulk was computed
    level1(str(src), str(l1), parallel_method="serial", config_path=hgb)   # same: skip
    for c in (cfg("rf.ini", 9), cfg("cut.ini", 10, "ml_min_n_s = 10000"), cfg("diag.ini", 6)):
        with pytest.raises(StaleOutputError):
            level1(str(src), str(l1), parallel_method="serial", config_path=c)


def test_documented_ini_examples_parse(tmp_path):
    """Every ```ini block in docs/tech_docs/ml_size_correction.md parses with COPS' ConfigParser."""
    import re
    from configparser import ConfigParser
    from pathlib import Path
    from cops.config import ProbeProcessingConfig
    doc_path = Path(__file__).resolve().parents[1] / "docs" / "tech_docs" / "ml_size_correction.md"
    if not doc_path.exists():
        pytest.skip("docs/tech_docs/ml_size_correction.md is not included in this repository")
    doc = doc_path.read_text()
    blocks = re.findall(r"```ini\n(.*?)```", doc, re.S)
    assert blocks
    for block in blocks:
        parser = ConfigParser()
        parser.read_string(block)
        ProbeProcessingConfig.from_parser(parser)


def test_explicit_missing_config_never_skips(tmp_path, bundles):
    src, l1, l2 = _run(tmp_path, "m", write_config(tmp_path / "a.ini", choice=10, bundle=bundles[0]))
    missing = str(tmp_path / "does_not_exist.ini")
    with pytest.raises(FileNotFoundError):
        level1(str(src), str(l1), parallel_method="serial", config_path=missing)
    with pytest.raises(FileNotFoundError):
        level2(str(l1), str(l2), parallel_method="serial", config_path=missing)


def test_configuration_failures_raise(tmp_path, bundles):
    with pytest.raises(UnsupportedInstrumentError):
        _run(tmp_path, "cip15", write_config(tmp_path / "c.ini", bundle=bundles[0], probe="CIP"),
             levels=(1,), group="CIP", instrument="CIP", resolution=15.0, n_diodes=64,
             images=[np.ones((3, 64), dtype=np.uint8)])
    with pytest.raises(BundleIntegrityError):
        _run(tmp_path, "nob", write_config(tmp_path / "n.ini", bundle=tmp_path / "nope"), levels=(1,))
    assert not (tmp_path / "nob.l1.nc").exists() or "level-1" not in netCDF4.Dataset(tmp_path / "nob.l1.nc")[G].groups


def test_ml_disabled_import_does_not_load_sklearn():
    code = ("import sys, cops.analysis, cops.ml, cops.config;"
            "assert 'sklearn' not in sys.modules and 'joblib' not in sys.modules, sorted(m for m in sys.modules if 'sklearn' in m)")
    subprocess.run([sys.executable, "-c", code], check=True, env={"COPS_SHOW_BANNER": "0", "PATH": ""})


# ---- split-population specific end-to-end checks (default mode, v2 bundles) -------------------
from cops.ml.errors import MLConfigurationError  # noqa: E402


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    root = tmp_path_factory.mktemp("split_bundles")
    return {"a": make_split_test_bundle(root / "a", y_entire=-0.2, y_edge=0.3),
            "b": make_split_test_bundle(root / "b", y_entire=-0.2, y_edge=0.3, seed=5),
            "v1": make_test_bundle(root / "v1", y_offset=-0.2)}


MIXED = "ml_entire_family = knn\nml_edge_family = hgb"


def test_mixed_choice_11_level1_level2(tmp_path, split):
    cfg = _write_config(tmp_path / "m.ini", choice=11, bundle=split["a"], ml_extra=MIXED)
    _, l1, l2 = _run(tmp_path, "m", cfg)
    with _open(l2, "level-1") as d:
        pop, st = d["ml_population"].values, d["ml_status_ml"].values
        assert set(pop.tolist()) == {0, 1, 2} and d["ml_population"].attrs["flag_meanings"].split()[2] == "center_in_edge"
        ent, edg = pop == 1, pop == 2
        np.testing.assert_array_equal(d["D_s_ml"].values[ent], d["D_s_knn"].values[ent])
        np.testing.assert_array_equal(d["D_s_ml"].values[edg], d["D_s_hgb"].values[edg])
        np.testing.assert_array_equal(d["ml_y_hat_ml"].values[edg], d["ml_y_hat_hgb"].values[edg])
        assert (st[pop == 0] == 7).all() and (st[pop > 0] == 0).all()
        eff = d["D_selected"].values
        np.testing.assert_array_equal(eff[st == 0], d["D_s_ml"].values[st == 0])
        np.testing.assert_array_equal(eff[st != 0], d["D_s"].values[st != 0])
        assert d["D_s_ml"].attrs["units"] == "um" and d["D_selected"].attrs["source_variable"] == "D_s_ml"
        # Edge particles really were resized (synthetic edge models predict ~ +0.3).
        assert np.all(np.abs(d["ml_y_hat_ml"].values[edg] - 0.3) < 0.05)
        # Population-keyed metadata; no unkeyed (borrowable) interval attribute.
        assert d.attrs["ml_sizing_diagnostic_halfwidth_log_hgb_edge"] == 0.25
        assert d.attrs["ml_sizing_diagnostic_halfwidth_log_knn_entire_in"] == 0.1
        assert "ml_sizing_diagnostic_halfwidth_log_knn" not in d.attrs and "ml_sizing_model_sha256_knn" not in d.attrs
        assert d.attrs["ml_sizing_population_mode"] == "split" and d.attrs["ml_sizing_bundle_format_version"] == 2
        assert (d.attrs["ml_sizing_entire_family"], d.attrs["ml_sizing_edge_family"]) == ("knn", "hgb")
        sel = json.loads(d.attrs["diameter_selection"])
        assert sel["ml"]["families"] == {"entire_in": "knn", "edge": "hgb"}
        counts = json.loads(d.attrs["selected_diameter_source_counts"])
        # Raw geometry, flags and Korolev values are untouched by ML sizing.
        assert d["D_selected"].dtype == np.float32
    with _open(l2, "level-2") as d2:
        assert d2.attrs["Diameter_Definition"].startswith("D_s_ml")
        assert json.loads(d2.attrs["level2_selected_diameter_source_counts"]) == counts


@pytest.mark.parametrize("sa_method", [0, 1])
def test_split_level2_equals_raw_path_with_substituted_diameter(tmp_path, split, sa_method):
    """Oracle: choice 11 equals ordinary choice-6 processing with only D_s := D_selected
    (same sample-area method), so sampling gates and DoF physics are unchanged."""
    from configparser import ConfigParser
    from cops import io as cio
    from cops.analysis import apply_level1_bulk_properties_and_qc
    from cops.config import ProbeProcessingConfig
    cfg = _write_config(tmp_path / "m.ini", choice=11, bundle=split["a"], ml_extra=MIXED, sa_method=sa_method)
    src, l1, l2 = _run(tmp_path, "m", cfg)
    raw_cfg = _write_config(tmp_path / "raw.ini", sa_method=sa_method,
                            image_extra="applyLevel1BulkAndQC = 0")
    geo = tmp_path / "geo.l1.nc"
    level1(str(src), str(geo), parallel_method="serial", config_path=raw_cfg)
    with _open(geo, "level-1") as g, _open(l1, "level-1") as act:
        ds = g.load()
        ds["D_s"] = ("particle", act["D_selected"].values, ds["D_s"].attrs)
        for k in ("D_s", "N_s", "all_in", "center_in", "ParticleTouchingEdge", "ParticleArea", "D_korolev"):
            if k != "D_s":
                np.testing.assert_array_equal(g[k].values, act[k].values)
    parser = ConfigParser()
    parser.read(_write_config(tmp_path / "raw6.ini", sa_method=sa_method))
    core = xr.open_dataset(src, group=f"{G}/core", decode_times=False).load()
    oracle1 = apply_level1_bulk_properties_and_qc(ds, core, ProbeProcessingConfig.from_parser(parser))
    o1, o2 = tmp_path / "o.l1.nc", tmp_path / "o.l2.nc"
    import shutil
    shutil.copy2(src, o1)
    cio.append_xarrayDataset_to_existing_NetCDF_file(nc_file_path=str(o1), ds_appended=oracle1,
                                                     new_subgroup_name="level-1", parent_group=G,
                                                     UNLIMITED_dims="particle")
    level2(str(o1), str(o2), parallel_method="serial", config_path=str(tmp_path / "raw6.ini"))
    with _open(l2, "level-2") as a, _open(o2, "level-2") as o:
        compared = [k for k in o.data_vars if np.issubdtype(o[k].dtype, np.number)]
        assert "n_D" in compared and "sample_vol" in compared
        for k in compared:
            np.testing.assert_array_equal(a[k].values, o[k].values, err_msg=k)


def test_split_batch_size_and_chunking_invariance(tmp_path, split):
    base = _write_config(tmp_path / "a.ini", choice=11, bundle=split["a"], ml_extra=MIXED)
    small = _write_config(tmp_path / "b.ini", choice=11, bundle=split["a"], ml_extra=MIXED + "\nml_batch_size = 2")
    _, a1, a2 = _run(tmp_path, "a", base)
    _, b1, b2 = _run(tmp_path, "b", small, method="concurrent_futures")
    with _open(a1, "level-1") as a, _open(b1, "level-1") as b:
        for k in ("D_s_ml", "ml_status_ml", "ml_population", "ml_support_flag", "D_s_rf", "D_selected",
                  "particle_mass"):
            np.testing.assert_array_equal(a[k].values, b[k].values, err_msg=k)
    with _open(a2, "level-2") as a, _open(b2, "level-2") as b:
        np.testing.assert_array_equal(a["n_D"].values, b["n_D"].values)


def _no_output(path):
    return not path.exists()


def test_v1_bundle_with_default_mode_fails_before_output(tmp_path, split):
    src = create_spif(tmp_path / "in.nc")
    out = tmp_path / "out.l1.nc"
    for mode in (None, "split"):
        cfg = _write_config(tmp_path / f"{mode}.ini", choice=8, bundle=split["v1"], mode=mode)
        with pytest.raises(MLConfigurationError, match="ml_population_mode = entire_only"):
            level1(str(src), str(out), parallel_method="serial", config_path=cfg)
        assert _no_output(out)
    legacy = _write_config(tmp_path / "legacy.ini", choice=8, bundle=split["v1"], mode="entire_only")
    level1(str(src), str(out), parallel_method="serial", config_path=legacy)
    with _open(out, "level-1") as d:
        assert "ml_population" not in d and d.attrs["ml_sizing_population_mode"] == "entire_only"
        assert "ml_sizing_model_sha256_knn" in d.attrs and "population_mode" not in json.loads(d.attrs["ml_sizing_outputs"])


def test_broken_split_bundles_fail_before_output(tmp_path, split):
    import shutil
    src = create_spif(tmp_path / "in.nc")
    out = tmp_path / "out.l1.nc"
    # Incomplete v2 bundle (one edge model missing from the manifest).
    inc = tmp_path / "incomplete"
    shutil.copytree(split["a"], inc)
    data = json.loads((inc / "bundle_manifest.json").read_text())
    del data["models"]["edge/rf_2DS"]
    (inc / "bundle_manifest.json").write_text(json.dumps(data))
    # Edge model whose bytes no longer match the manifest; the input has edge rows or not,
    # the requested edge model is verified either way.
    bad = tmp_path / "tampered"
    shutil.copytree(split["a"], bad)
    with open(bad / "models" / "edge" / "hgb_2DS.joblib", "ab") as fh:
        fh.write(b"x")
    no_edge = create_spif(tmp_path / "noedge.in.nc", images=[np.pad(np.zeros((3, 3), np.uint8), ((1, 1), (40, 85)),
                                                                     constant_values=1)])
    for bundle, err, inp in ((inc, BundleIntegrityError, src), (bad, BundleIntegrityError, src),
                             (bad, BundleIntegrityError, no_edge)):
        cfg = _write_config(tmp_path / "c.ini", choice=10, bundle=bundle)
        with pytest.raises(err):
            level1(str(inp), str(out), parallel_method="serial", config_path=cfg)
        assert _no_output(out)
    # Contradictory configuration fails while parsing, before anything is read.
    with pytest.raises(MLConfigurationError):
        level1(str(src), str(out), parallel_method="serial",
               config_path=_write_config(tmp_path / "x.ini", choice=11, bundle=split["a"]))
    with pytest.raises(MLConfigurationError):
        level1(str(src), str(out), parallel_method="serial",
               config_path=_write_config(tmp_path / "y.ini", choice=11, bundle=split["a"], mode="entire_only",
                                         ml_extra=MIXED))
    assert _no_output(out)


def test_split_stale_reuse_is_refused(tmp_path, split):
    act = _write_config(tmp_path / "act.ini", choice=11, bundle=split["a"], ml_extra=MIXED)
    src, l1, l2 = _run(tmp_path, "s", act)
    variants = {
        "entire_only_mode": _write_config(tmp_path / "v1.ini", choice=8, bundle=split["a"], mode="entire_only"),
        "other_population_models": _write_config(tmp_path / "b.ini", choice=11, bundle=split["b"], ml_extra=MIXED),
        "other_mixed_family": _write_config(tmp_path / "f.ini", choice=11, bundle=split["a"],
                                            ml_extra="ml_entire_family = knn\nml_edge_family = rf"),
        "same_family_choice": _write_config(tmp_path / "k.ini", choice=8, bundle=split["a"], ml_extra=MIXED),
        "cutoff": _write_config(tmp_path / "c.ini", choice=11, bundle=split["a"], ml_extra=MIXED + "\nml_min_n_s = 3"),
        "no_ml": _write_config(tmp_path / "raw.ini"),
    }
    for name, cfg in variants.items():
        with pytest.raises(StaleOutputError):
            level1(str(src), str(l1), parallel_method="serial", config_path=cfg)
        with pytest.raises(StaleOutputError):
            level2(str(l1), str(l2), parallel_method="serial", config_path=cfg)
    # The diagnostic mixed mapping is part of the raw-output identity even for choice 6.
    with pytest.raises(StaleOutputError):
        level1(str(src), str(l1), parallel_method="serial",
               config_path=_write_config(tmp_path / "d.ini", bundle=split["a"]))
    level1(str(src), str(l1), parallel_method="serial", config_path=act)        # identical: skip
    level2(str(l1), str(l2), parallel_method="serial", config_path=act)
    # Level-2 from Level-1 made with another mixed mapping is refused before output exists.
    fresh = tmp_path / "fresh.l2.nc"
    with pytest.raises(StaleOutputError):
        level2(str(l1), str(fresh), parallel_method="serial", config_path=variants["other_mixed_family"])
    assert _no_output(fresh)


def test_split_geometry_only_stale_effective_refused(tmp_path, split):
    def cfg(name, choice, extra=MIXED):
        return _write_config(tmp_path / name, choice=choice, bundle=split["a"],
                             image_extra="applyLevel1BulkAndQC = 0", ml_extra=extra)
    src = create_spif(tmp_path / "g.in.nc", include_tas=False)
    l1 = tmp_path / "g.l1.nc"
    mixed = cfg("m.ini", 11)
    level1(str(src), str(l1), parallel_method="serial", config_path=mixed)
    with _open(l1, "level-1") as d:
        assert "diameter_selection" not in d.attrs and "D_selected" in d
    level1(str(src), str(l1), parallel_method="serial", config_path=mixed)          # same: skip
    for c in (cfg("k.ini", 8), cfg("e.ini", 11, "ml_entire_family = hgb\nml_edge_family = hgb"),
              cfg("c.ini", 11, MIXED + "\nml_min_n_s = 100"),
              _write_config(tmp_path / "eo.ini", choice=8, bundle=split["a"], mode="entire_only",
                            image_extra="applyLevel1BulkAndQC = 0")):
        with pytest.raises(StaleOutputError):
            level1(str(src), str(l1), parallel_method="serial", config_path=c)


def test_geometry_only_level1_effective_identity_guards_fresh_level2(tmp_path, split):
    """A fresh Level-2 may not resize a geometry-only Level-1 whose persisted D_selected was
    made with another selection (cutoff, family, choice); the same request succeeds."""
    def cfg(name, choice=11, extra=MIXED, image_extra="applyLevel1BulkAndQC = 0"):
        return _write_config(tmp_path / name, choice=choice, bundle=split["a"],
                             image_extra=image_extra, ml_extra=extra)
    src = create_spif(tmp_path / "g.in.nc", include_tas=False)
    l1 = tmp_path / "g.l1.nc"
    base = cfg("m.ini")
    level1(str(src), str(l1), parallel_method="serial", config_path=base, tas=100.0)
    others = {"cutoff": cfg("cut.ini", extra=MIXED + "\nml_min_n_s = 100"),
              "choice_8": cfg("k.ini", choice=8),
              "family": cfg("f.ini", extra="ml_entire_family = hgb\nml_edge_family = hgb"),
              "raw": _write_config(tmp_path / "raw.ini")}
    for name, c in others.items():
        out = tmp_path / f"{name}.l2.nc"
        with pytest.raises(StaleOutputError):
            level2(str(l1), str(out), parallel_method="serial", config_path=c)
        assert not out.exists(), name
    ok = tmp_path / "same.l2.nc"
    level2(str(l1), str(ok), parallel_method="serial", config_path=base)
    with _open(ok, "level-2") as d2, _open(l1, "level-1") as d1:
        assert json.loads(d2.attrs["selected_diameter_selection"]) == json.loads(d1.attrs["selected_diameter_selection"])
        assert json.loads(d2.attrs["diameter_selection"])["ml"] == json.loads(d1.attrs["selected_diameter_selection"])["ml"]


@pytest.mark.parametrize("legacy_metadata", (False, True))
def test_segment_refuses_mismatched_persisted_selection(tmp_path, split, legacy_metadata):
    """Direct size_distribution_segment on geometry-only Level-1: same selection works,
    another cutoff is refused (no silent recomputation next to the stale record)."""
    from configparser import ConfigParser
    from cops.analysis import size_distribution_segment
    from cops.config import ProbeProcessingConfig
    cfg = _write_config(tmp_path / "m.ini", choice=11, bundle=split["a"], ml_extra=MIXED,
                        image_extra="applyLevel1BulkAndQC = 0")
    src = create_spif(tmp_path / "g.in.nc")
    l1 = tmp_path / "g.l1.nc"
    level1(str(src), str(l1), parallel_method="serial", config_path=cfg)
    with _open(l1, "level-1") as d:
        base = d.load()

    def segment(min_n_s):
        parser = ConfigParser()
        parser.read(_write_config(tmp_path / f"s{min_n_s}.ini", choice=11, bundle=split["a"],
                                  ml_extra=MIXED + f"\nml_min_n_s = {min_n_s}"))
        c = ProbeProcessingConfig.from_parser(parser)
        ds = base.copy(deep=True)
        ds["tas"] = ("particle", np.full(ds.sizes["particle"], 100.0))
        for part in (c.size, c.image, c.ml):
            ds.attrs.update(part.attrs_for_dataset())
        edges = np.arange(0.005, 2.565, 0.01)
        ds.attrs.update({"bin_edges": edges, "bin_width": np.diff(edges), "diode_num": 128,
                         "diode_size": 0.01, "armdst": 70.0})
        if legacy_metadata:
            ds.attrs = {("ml_" + key[len("ml_sizing_"):] if key.startswith("ml_sizing_") else key): value
                        for key, value in ds.attrs.items()}
            for name, legacy in LEGACY_SELECTED_ATTRS.items():
                ds.attrs[legacy] = ds.attrs.pop(name)
        return size_distribution_segment(ds)

    segment(0)
    with pytest.raises(StaleOutputError):
        segment(50)


def test_legacy_ml_names_preserve_level2_and_reuse_guards(tmp_path, split):
    """Read an old Level-1 with an active cutoff and write canonical Level-2 metadata."""
    import netCDF4

    cfg = _write_config(tmp_path / "legacy.ini", choice=11, bundle=split["a"],
                        ml_extra=MIXED + "\nml_min_n_s = 3")
    src, l1, canonical_l2 = _run(tmp_path, "canonical", cfg)
    with netCDF4.Dataset(l1, "a") as root:
        group = root[G]["level-1"]
        group.renameVariable("D_selected", "D_effective")
        group.renameVariable("D_selected_source", "D_effective_source")
        for name, legacy in LEGACY_SELECTED_ATTRS.items():
            group.renameAttribute(name, legacy)
        for name in list(group.ncattrs()):
            if name.startswith("ml_sizing_"):
                if name == "ml_sizing_diagnostic_interval_note":
                    group.setncattr(name, group.getncattr(name).replace(
                        "ml_sizing_diagnostic_halfwidth_log_<family>_<population>",
                        "ml_diagnostic_halfwidth_log_<family>_<population>"))
                group.renameAttribute(name, "ml_" + name[len("ml_sizing_"):])
    # Existing legacy Level-1 can still be skipped with the same configuration.
    level1(str(src), str(l1), parallel_method="serial", config_path=cfg)
    legacy_l2 = tmp_path / "legacy.l2.nc"
    level2(str(l1), str(legacy_l2), parallel_method="serial", config_path=cfg)
    with _open(canonical_l2, "level-2") as expected, _open(legacy_l2, "level-2") as actual:
        for name in expected.data_vars:
            np.testing.assert_array_equal(actual[name].values, expected[name].values, err_msg=name)
        assert actual.attrs["ml_sizing_min_n_s"] == 3
        assert actual.attrs["ml_sizing_outputs_signature"] == expected.attrs["ml_sizing_outputs_signature"]
        assert actual.attrs["ml_sizing_diagnostic_interval_note"] == expected.attrs["ml_sizing_diagnostic_interval_note"]
        assert all(name.startswith("ml_sizing_") for name in actual.attrs if name.startswith("ml_"))
        for name in (*LEGACY_SELECTED_ATTRS, "level2_selected_diameter_source_counts"):
            assert actual.attrs[name] == expected.attrs[name]
        assert not set(LEGACY_SELECTED_ATTRS.values()).intersection(actual.attrs)
        assert "level2_effective_diameter_source_counts" not in actual.attrs
    with _open(legacy_l2, "level-1") as copied:
        assert "D_effective" in copied and "D_effective_source" in copied
        assert "D_selected" not in copied and "D_selected_source" not in copied
        assert set(LEGACY_SELECTED_ATTRS.values()).issubset(copied.attrs)
        assert "ml_diagnostic_interval_note" in copied.attrs
        assert "ml_diagnostic_halfwidth_log_<family>_<population>" in copied.attrs["ml_diagnostic_interval_note"]
    # The old signature alias also protects an existing Level-2 group.
    with netCDF4.Dataset(legacy_l2, "a") as root:
        root[G]["level-2"].renameAttribute("ml_sizing_outputs_signature", "ml_outputs_signature")
    level2(str(l1), str(legacy_l2), parallel_method="serial", config_path=cfg)
    changed = _write_config(tmp_path / "changed.ini", choice=11, bundle=split["a"],
                            ml_extra=MIXED + "\nml_min_n_s = 50")
    with pytest.raises(StaleOutputError):
        level2(str(l1), str(legacy_l2), parallel_method="serial", config_path=changed)
