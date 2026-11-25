"""End-to-end optional ML classification through real synthetic SPIF processing."""

from __future__ import annotations

import json
import shutil
from configparser import ConfigParser
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr

pytest.importorskip("sklearn")

from cops.analysis import (  # noqa: E402
    process_spif_image_append_level1_data as level1,
    process_spif_level1_append_level2_data as level2,
    size_distribution_segment,
)
from cops.config import ProbeProcessingConfig  # noqa: E402
from cops.ml.classification.pipeline import PHASE_ATTR  # noqa: E402
from cops.ml.classification.schema import (  # noqa: E402
    CLASS_NAMES,
    ICE_PHASE_PROBABILITY_VARIABLE,
    PHASE_VARIABLE,
    POPULATION_VARIABLE,
    PROBABILITY_VARIABLE,
    STATUS_VARIABLE,
)
from cops.ml.errors import BundleIntegrityError, StaleOutputError  # noqa: E402

from ml_classification_test_support import make_classification_test_bundle  # noqa: E402
from ml_test_support import (  # noqa: E402
    create_spif,
    make_split_test_bundle,
    write_config as _write_config,
)


G = "2DS-V"
FAMILIES = ("knn", "rf", "hgb")


@pytest.fixture(scope="module")
def class_bundles(tmp_path_factory):
    root = tmp_path_factory.mktemp("classification_bundles")
    first = make_classification_test_bundle(root / "a")
    second = make_classification_test_bundle(root / "b")
    manifest_path, manifest = _manifest_with_models(second)
    manifest["bundle_name"] = "synthetic_classification_test_second_identity"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return first, second


@pytest.fixture(scope="module")
def sizing_bundle(tmp_path_factory):
    return make_split_test_bundle(tmp_path_factory.mktemp("classification_sizing") / "s")


def _config(
    path,
    class_bundle=None,
    *,
    phase_method="soda2_roundness",
    class_families="knn, rf, hgb",
    class_extra="",
    apply_bulk=True,
    choice=6,
    sizing_bundle=None,
):
    image_lines = [f"phase_method = {phase_method}"]
    if not apply_bulk:
        image_lines.append("applyLevel1BulkAndQC = 0")
    cfg = Path(
        _write_config(
            path,
            choice=choice,
            bundle=sizing_bundle,
            image_extra="\n".join(image_lines),
        )
    )
    if class_bundle is not None:
        with cfg.open("a") as stream:
            stream.write(
                "\n[ml_classification]\n"
                f"ml_families = {class_families}\n"
                f"ml_bundle_path = {class_bundle}\n"
                "ml_model_probe = 2DS\n"
                f"{class_extra}\n"
            )
    return str(cfg)


def _run(tmp_path, name, cfg, *, levels=(1, 2), method="serial"):
    src = create_spif(tmp_path / f"{name}.in.nc")
    l1 = tmp_path / f"{name}.l1.nc"
    l2 = tmp_path / f"{name}.l2.nc"
    if 1 in levels:
        level1(str(src), str(l1), parallel_method=method, num_workers=2, config_path=cfg)
    if 2 in levels:
        level2(str(l1), str(l2), parallel_method="serial", config_path=cfg)
    return src, l1, l2


def _open(path, subgroup):
    return xr.open_dataset(path, group=f"{G}/{subgroup}", decode_times=False)


def _classification_variables(families=FAMILIES):
    names = [POPULATION_VARIABLE]
    for family in families:
        names.extend(PROBABILITY_VARIABLE[family].values())
        names.extend(
            (
                ICE_PHASE_PROBABILITY_VARIABLE[family],
                PHASE_VARIABLE[family],
                STATUS_VARIABLE[family],
            )
        )
    return tuple(names)


def test_diagnostic_classification_does_not_change_native_products(tmp_path, class_bundles):
    _, _, native_l2 = _run(tmp_path, "native", _config(tmp_path / "native.ini"))
    _, _, diagnostic_l2 = _run(
        tmp_path,
        "diagnostic",
        _config(tmp_path / "diagnostic.ini", class_bundles[0]),
    )
    with _open(native_l2, "level-1") as native, _open(diagnostic_l2, "level-1") as diag:
        for name in ("particle_phase", "particle_mass", "particle_mass_liquid"):
            np.testing.assert_array_equal(native[name].values, diag[name].values, err_msg=name)
        assert all(name in diag for name in _classification_variables())
    with _open(native_l2, "level-2") as native, _open(diagnostic_l2, "level-2") as diag:
        for name in ("n_D", "LWC"):
            np.testing.assert_array_equal(native[name].values, diag[name].values, err_msg=name)


@pytest.mark.parametrize("family", FAMILIES)
def test_active_family_controls_phase_and_liquid_mass(tmp_path, class_bundles, family):
    cfg = _config(
        tmp_path / f"active_{family}.ini",
        class_bundles[0],
        phase_method=f"ml_{family}",
    )
    _, l1, _ = _run(tmp_path, f"active_{family}", cfg, levels=(1,))
    with _open(l1, "level-1") as ds:
        status = ds[STATUS_VARIABLE[family]].values
        expected_phase = np.where(status == 0, ds[PHASE_VARIABLE[family]].values, 0).astype(np.int8)
        np.testing.assert_array_equal(ds["particle_phase"].values, expected_phase)
        assert ds["particle_phase"].attrs["source_variable"] == PHASE_VARIABLE[family]
        assert ds["particle_phase"].attrs["phase_method"] == f"ml_{family}"
        assert np.any(status == 0) and np.any(status != 0)
        assert np.all(ds["particle_phase"].values[status != 0] == 0)

        diameter_mm = np.where(ds["D_s"].values > 0, ds["D_s"].values * 1e-3, 0.0)
        expected_mass = np.where(
            expected_phase == 1,
            1e-3 * (np.pi / 6.0) * diameter_mm.astype(np.float64) ** 3,
            0.0,
        ).astype(np.float32)
        np.testing.assert_allclose(ds["particle_mass_liquid"].values, expected_mass, rtol=2e-7)


def test_geometry_only_level2_matches_bulk_level1_path(tmp_path, class_bundles):
    bulk_cfg = _config(
        tmp_path / "bulk.ini", class_bundles[0], phase_method="ml_rf"
    )
    geometry_cfg = _config(
        tmp_path / "geometry.ini",
        class_bundles[0],
        phase_method="ml_rf",
        apply_bulk=False,
    )
    _, _, bulk_l2 = _run(tmp_path, "bulk", bulk_cfg)
    _, geometry_l1, geometry_l2 = _run(tmp_path, "geometry", geometry_cfg)
    with _open(geometry_l1, "level-1") as geometry:
        assert "particle_phase" not in geometry
        assert PHASE_VARIABLE["rf"] in geometry
    with _open(bulk_l2, "level-2") as bulk, _open(geometry_l2, "level-2") as geometry:
        for name in ("n_D", "n_D_liquid"):
            np.testing.assert_array_equal(bulk[name].values, geometry[name].values, err_msg=name)
        for name in ("LWC", "IWC", "TWC"):
            np.testing.assert_allclose(
                bulk[name].values, geometry[name].values, rtol=2e-9, atol=2e-13, err_msg=name
            )


def test_batch_size_and_processing_chunks_are_exactly_invariant(tmp_path, class_bundles):
    serial_cfg = _config(
        tmp_path / "serial.ini", class_bundles[0], phase_method="ml_hgb"
    )
    chunked_cfg = _config(
        tmp_path / "chunked.ini",
        class_bundles[0],
        phase_method="ml_hgb",
        class_extra="ml_batch_size = 2",
    )
    _, serial_l1, _ = _run(tmp_path, "serial", serial_cfg, levels=(1,))
    _, chunked_l1, _ = _run(
        tmp_path, "chunked", chunked_cfg, levels=(1,), method="concurrent_futures"
    )
    with _open(serial_l1, "level-1") as serial, _open(chunked_l1, "level-1") as chunked:
        for name in _classification_variables() + ("particle_phase", "particle_mass_liquid"):
            np.testing.assert_array_equal(serial[name].values, chunked[name].values, err_msg=name)


def test_netcdf_probability_scores_are_exact_float64(tmp_path, class_bundles):
    cfg = _config(tmp_path / "dtype.ini", class_bundles[0])
    _, l1, _ = _run(tmp_path, "dtype", cfg, levels=(1,))
    with netCDF4.Dataset(l1) as root:
        group = root[G]["level-1"]
        for family in FAMILIES:
            for name in tuple(PROBABILITY_VARIABLE[family].values()) + (
                ICE_PHASE_PROBABILITY_VARIABLE[family],
            ):
                assert np.dtype(group[name].dtype) == np.dtype(np.float64)
            columns = group[PROBABILITY_VARIABLE[family]["columns"]][:]
            ice = group[PROBABILITY_VARIABLE[family]["ice"]][:]
            broad_ice = group[ICE_PHASE_PROBABILITY_VARIABLE[family]][:]
            np.testing.assert_array_equal(broad_ice, columns + ice)
            for name in CLASS_NAMES:
                assert "uncalibrated" in group[PROBABILITY_VARIABLE[family][name]].description.lower()


def test_classification_is_independent_of_optional_ml_sizing(
    tmp_path, class_bundles, sizing_bundle
):
    class_only = _config(
        tmp_path / "class_only.ini", class_bundles[0], phase_method="ml_knn"
    )
    both = _config(
        tmp_path / "both.ini",
        class_bundles[0],
        phase_method="ml_knn",
        choice=8,
        sizing_bundle=sizing_bundle,
    )
    _, class_l1, _ = _run(tmp_path, "class_only", class_only, levels=(1,))
    _, both_l1, both_l2 = _run(tmp_path, "both", both)
    with _open(class_l1, "level-1") as plain, _open(both_l1, "level-1") as sized:
        for name in _classification_variables() + ("particle_phase",):
            np.testing.assert_array_equal(plain[name].values, sized[name].values, err_msg=name)
        assert "D_selected" not in plain and "D_selected" in sized
    for path, subgroup in ((both_l1, "level-1"), (both_l2, "level-1"),
                           (both_l2, "level-2")):
        with _open(path, subgroup) as ds:
            assert ds.attrs["ml_sizing_bundle_path"] == str(sizing_bundle)
            assert ds.attrs["ml_classification_bundle_path"] == str(class_bundles[0])
            assert "ml_bundle_path" not in ds.attrs
            assert "ml_class_bundle_path" not in ds.attrs
            assert all(name.startswith(("ml_sizing_", "ml_classification_"))
                       for name in ds.attrs if name.startswith("ml_"))


def _manifest_with_models(bundle):
    for path in Path(bundle).glob("*.json"):
        data = json.loads(path.read_text())
        if data.get("models"):
            return path, data
    raise AssertionError(f"no model manifest found in {bundle}")


def test_corrupt_bundle_fails_preflight_before_output(tmp_path, class_bundles):
    bad = tmp_path / "corrupt"
    shutil.copytree(class_bundles[0], bad)
    _, manifest = _manifest_with_models(bad)
    model = next(iter(manifest["models"].values()))
    with (bad / model["file"]).open("ab") as stream:
        stream.write(b"corrupt")

    src = create_spif(tmp_path / "corrupt.in.nc")
    out = tmp_path / "corrupt.l1.nc"
    cfg = _config(tmp_path / "corrupt.ini", bad, phase_method="ml_knn")
    with pytest.raises(BundleIntegrityError):
        level1(str(src), str(out), parallel_method="serial", config_path=cfg)
    assert not out.exists()


def test_changed_phase_families_or_bundle_refuses_cached_reuse(tmp_path, class_bundles):
    base = _config(tmp_path / "base.ini", class_bundles[0], phase_method="ml_knn")
    src, l1, l2 = _run(tmp_path, "stale", base)
    variants = (
        _config(tmp_path / "phase.ini", class_bundles[0], phase_method="ml_rf"),
        _config(
            tmp_path / "families.ini",
            class_bundles[0],
            phase_method="ml_knn",
            class_families="knn, rf",
        ),
        _config(tmp_path / "bundle.ini", class_bundles[1], phase_method="ml_knn"),
    )
    for cfg in variants:
        with pytest.raises(StaleOutputError):
            level1(str(src), str(l1), parallel_method="serial", config_path=cfg)
        with pytest.raises(StaleOutputError):
            level2(str(l1), str(l2), parallel_method="serial", config_path=cfg)
    level1(str(src), str(l1), parallel_method="serial", config_path=base)
    level2(str(l1), str(l2), parallel_method="serial", config_path=base)


def test_geometry_only_outputs_can_select_phase_later(tmp_path, class_bundles):
    geometry_cfg = _config(
        tmp_path / "geometry_native.ini",
        class_bundles[0],
        apply_bulk=False,
    )
    selected_cfg = _config(
        tmp_path / "geometry_hgb.ini",
        class_bundles[0],
        phase_method="ml_hgb",
        apply_bulk=False,
    )
    src = create_spif(tmp_path / "later.in.nc")
    l1 = tmp_path / "later.l1.nc"
    l2 = tmp_path / "later.l2.nc"
    level1(str(src), str(l1), parallel_method="serial", config_path=geometry_cfg)
    with _open(l1, "level-1") as ds:
        assert "particle_phase" not in ds and PHASE_VARIABLE["hgb"] in ds
    level2(str(l1), str(l2), parallel_method="serial", config_path=selected_cfg)
    with _open(l2, "level-2") as ds:
        assert json.loads(ds.attrs[PHASE_ATTR])["method"] == "ml_hgb"
        assert "n_D_ice" in ds and "LWC" in ds


def test_direct_segment_refuses_stale_cached_phase(tmp_path, class_bundles):
    base_cfg = _config(tmp_path / "direct_knn.ini", class_bundles[0], phase_method="ml_knn")
    _, l1, _ = _run(tmp_path, "direct", base_cfg, levels=(1,))
    with _open(l1, "level-1") as stored:
        ds = stored.load()

    parser = ConfigParser()
    parser.read(_config(tmp_path / "direct_rf.ini", class_bundles[0], phase_method="ml_rf"))
    cfg = ProbeProcessingConfig.from_parser(parser)
    ds["tas"] = ("particle", np.full(ds.sizes["particle"], 100.0))
    for part in (cfg.size, cfg.image, cfg.ml, cfg.classification):
        ds.attrs.update(part.attrs_for_dataset())
    edges = np.arange(0.005, 2.565, 0.01)
    ds.attrs.update(
        {
            "bin_edges": edges,
            "bin_width": np.diff(edges),
            "diode_num": 128,
            "diode_size": 0.01,
            "armdst": 70.0,
        }
    )
    with pytest.raises(StaleOutputError):
        size_distribution_segment(ds)


@pytest.mark.parametrize("target", ("level-1", "level-2"))
def test_existing_classifier_bulk_refuses_changed_native_diameter(tmp_path, class_bundles, target):
    original = _config(tmp_path / "size6.ini", class_bundles[0], phase_method="ml_rf")
    src, l1, l2 = _run(tmp_path, "reuse_native_size", original)
    changed = _config(tmp_path / "size5.ini", class_bundles[0], phase_method="ml_rf", choice=5)
    with pytest.raises(StaleOutputError, match="diameter selection"):
        if target == "level-1":
            level1(str(src), str(l1), parallel_method="serial", config_path=changed)
        else:
            level2(str(l1), str(l2), parallel_method="serial", config_path=changed)
