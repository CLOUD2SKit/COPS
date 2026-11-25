"""kNN semantics, bundle integrity, runtime checks, routing and prediction validity."""

import json
import shutil

import numpy as np
import pytest

pytest.importorskip("sklearn")

from cops.ml import schema as S  # noqa: E402
from cops.ml.sizing.bundle import load_bundle_manifest, load_model  # noqa: E402
from cops.ml.errors import (BundleIntegrityError, FeatureSchemaError, MLConfigurationError,  # noqa: E402
                            MLDependencyError, UnsupportedInstrumentError)
from cops.ml.sizing.inference import ProbeMLSizer, predict_particles  # noqa: E402
from cops.ml.sizing.knn import WeightedKNNRegressor  # noqa: E402
from cops.ml.routing import InstrumentIdentity, route_instrument  # noqa: E402

from ml_test_support import make_test_bundle  # noqa: E402


def _knn(X, y, w, k, weights="distance"):
    X = np.asarray(X, dtype=float)
    return WeightedKNNRegressor(X, y, w, np.zeros(X.shape[1]), np.ones(X.shape[1]), k, weights)


# ---- kNN -------------------------------------------------------------------------------
def test_knn_kth_neighbour_counts_rows_and_includes_boundary_ties():
    # Query at 0: one row at distance 1, then two *distinct* points tied at distance 2.
    X = [[1.0], [2.0], [-2.0], [10.0]]
    y = [1.0, 2.0, 4.0, 100.0]
    m = _knn(X, y, np.ones(4), k=2, weights="uniform")
    # k=2 reaches distance 2; both tied points are inside: mean(1, 2, 4).
    assert m.predict([[0.0]])[0] == pytest.approx(7.0 / 3.0)


def test_knn_duplicates_count_as_rows_and_weights_enter_average_only():
    X = [[1.0], [1.0], [1.0], [3.0]]          # three identical rows
    y = [0.0, 0.0, 3.0, 50.0]
    w = [1.0, 1.0, 4.0, 1.0]
    m = _knn(X, y, w, k=3, weights="uniform")
    assert m.U_.shape[0] == 2 and m.count_.tolist() == [3, 1]
    # The k=3 neighbourhood is the duplicate block only; weighted mean = 12/6.
    assert m.predict([[0.0]])[0] == pytest.approx(2.0)


def test_knn_zero_distance_uses_only_exact_matches():
    X = [[0.0], [0.0], [0.5]]
    y = [1.0, 3.0, 100.0]
    m = _knn(X, y, [1.0, 1.0, 1.0], k=3, weights="distance")
    assert m.predict([[0.0]])[0] == pytest.approx(2.0)
    # Away from the matches: inverse-distance weighting of all three rows.
    q = 0.25
    d = np.array([q, q, 0.25])
    assert m.predict([[q]])[0] == pytest.approx(np.sum(np.array(y) / d) / np.sum(1 / d))


def test_knn_equals_sklearn_without_ties():
    from sklearn.neighbors import KNeighborsRegressor

    rng = np.random.default_rng(3)
    X, y, Q = rng.normal(size=(200, 5)), rng.normal(size=200), rng.normal(size=(50, 5))
    ref = KNeighborsRegressor(n_neighbors=7, weights="distance", algorithm="brute").fit(X, y).predict(Q)
    np.testing.assert_allclose(_knn(X, y, np.ones(200), 7).predict(Q), ref, rtol=1e-12, atol=1e-12)


# ---- bundle / runtime --------------------------------------------------------------------
def test_bundle_checksum_and_schema_are_enforced(tmp_path):
    b = make_test_bundle(tmp_path / "b")
    manifest = load_bundle_manifest(b)
    entry = manifest.model("knn", "2DS")
    load_model(entry, manifest)                       # intact bundle loads
    with open(entry.path, "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(BundleIntegrityError, match="checksum"):
        load_model(entry, manifest)
    data = json.loads((b / "bundle_manifest.json").read_text())
    data["feature_schema"]["names"] = data["feature_schema"]["names"][::-1]
    (b / "bundle_manifest.json").write_text(json.dumps(data))
    with pytest.raises(FeatureSchemaError):
        load_bundle_manifest(b)
    with pytest.raises(BundleIntegrityError):
        load_bundle_manifest(tmp_path / "missing")


def test_tree_models_require_exact_sklearn_version(tmp_path):
    b = make_test_bundle(tmp_path / "b")
    data = json.loads((b / "bundle_manifest.json").read_text())
    data["runtime"]["required"]["sklearn"] = "0.0.1"
    (b / "bundle_manifest.json").write_text(json.dumps(data))
    manifest = load_bundle_manifest(b)
    with pytest.raises(MLDependencyError, match="scikit-learn==0.0.1"):
        load_model(manifest.model("rf", "2DS"), manifest)
    load_model(manifest.model("knn", "2DS"), manifest)    # kNN is version independent


# ---- routing -----------------------------------------------------------------------------
@pytest.mark.parametrize("ident,expected", [
    (("2DS", 10.0, 128, "2DS-V"), "2DS"),
    (("CIP", 25.0, 64, "CIP"), "CIP"),
    (("CIP", 15.0, 64, "CIP"), None),          # COPS CIP.ini (15 um): no model
    (("2DS", 10.0, 128, "2DS-H"), "2DS"),      # horizontal array: accepted by user decision
    (("2DS", 10.0, 128, "2DS-X"), None),       # unknown view
    (("Fast2DS", 10.0, 128, "Fast2DS-H"), None),
    (("2DS", 10.0, 64, "2DS-V"), None),        # wrong diode count
])
def test_routing_is_exact(tmp_path, ident, expected):
    manifest = load_bundle_manifest(make_test_bundle(tmp_path / "b"))
    identity = InstrumentIdentity(*ident)
    if expected is None:
        with pytest.raises(UnsupportedInstrumentError):
            route_instrument(identity, manifest)
    else:
        assert route_instrument(identity, manifest) == expected
    if expected == "2DS" and identity.channel == "2DS-V":
        with pytest.raises(MLConfigurationError):
            route_instrument(identity, manifest, requested_probe="CIP")


# ---- reconstruction validity -------------------------------------------------------------
@pytest.mark.parametrize("y", [1000.0, -1000.0, 89.0, -110.0])
def test_unusable_reconstructed_diameter_is_a_failed_prediction(tmp_path, y):
    """exp overflow/underflow (also after the float32 cast) is never status 0."""
    manifest = load_bundle_manifest(make_test_bundle(tmp_path / "b", y_offset=y, families=("knn",)))
    sizer = ProbeMLSizer(manifest, "2DS", ("knn",), population_mode="entire_only")
    img = np.ones((5, 128), dtype=np.uint8)
    img[1:4, 40:43] = 0
    level1 = {k: np.array([v]) for k, v in dict(
        N_s=4.0, D_s=40.0, N_p=3.0, N_t=3.0, perimeter=8.0, AreaRatioFilled=0.9, area_pixels=9.0,
        ParticleAxisRatio=1.0, PercentShadowArea=100.0, MaxHoleDiameter=0, EdgeAtMaxHole=0,
        ParticleIsHollow=0, all_in=1, ParticleTouchingEdge=0).items()}
    pred = predict_particles(sizer, level1, img, [5])
    assert pred.status["knn"][0] == S.STATUS_NONFINITE_PREDICTION
    assert np.isnan(pred.diameter_um["knn"][0]) and np.isnan(pred.y_hat["knn"][0])


def test_ordinary_prediction_is_reconstructed_from_d_s(tmp_path):
    manifest = load_bundle_manifest(make_test_bundle(tmp_path / "b", y_offset=-0.1, families=("hgb",)))
    sizer = ProbeMLSizer(manifest, "2DS", ("hgb",), population_mode="entire_only")
    img = np.ones((5, 128), dtype=np.uint8)
    img[1:4, 40:43] = 0
    level1 = {k: np.array([v]) for k, v in dict(
        N_s=4.0, D_s=40.0, N_p=3.0, N_t=3.0, perimeter=8.0, AreaRatioFilled=0.9, area_pixels=9.0,
        ParticleAxisRatio=1.0, PercentShadowArea=100.0, MaxHoleDiameter=0, EdgeAtMaxHole=0,
        ParticleIsHollow=0, all_in=1, ParticleTouchingEdge=0).items()}
    pred = predict_particles(sizer, level1, img, [5])
    assert pred.status["hgb"][0] == S.STATUS_PREDICTED
    assert pred.diameter_um["hgb"][0] == np.float64(np.float32(40.0)) * np.exp(pred.y_hat["hgb"][0])


# ---- split (version-2) bundles -------------------------------------------------------------
from ml_test_support import make_split_test_bundle  # noqa: E402


def _particles(specs, n_diodes=128):
    """Level-1 dict and image buffer for (kind, n_slices) specs: 'entire', 'edge', 'out'."""
    imgs, rows = [], []
    for kind, h in specs:
        img = np.ones((h, n_diodes), dtype=np.uint8)
        img[1:h - 1, 3:3 + h - 2] = 0
        if kind == "edge":
            img[h // 2 - 1:h // 2 + 1, 0:3] = 0
        if kind == "out":
            img[:, 0:2] = 0
        imgs.append(img)
        all_in = 1 if kind == "entire" else 0
        rows.append(dict(N_s=float(h), D_s=10.0 * h, N_p=h - 2.0, N_t=h - 2.0, perimeter=4.0 * h,
                         AreaRatioFilled=0.9, area_pixels=float((h - 2) ** 2), ParticleAxisRatio=1.0,
                         PercentShadowArea=90.0, MaxHoleDiameter=0, EdgeAtMaxHole=0, ParticleIsHollow=0,
                         all_in=all_in, ParticleTouchingEdge=0 if kind == "entire" else 1,
                         center_in=0 if kind == "out" else 1))
    level1 = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return level1, np.concatenate(imgs), [im.shape[0] for im in imgs]


def test_v2_bundle_loads_and_rejects_incomplete_or_wrong_schema(tmp_path):
    b = make_split_test_bundle(tmp_path / "b")
    manifest = load_bundle_manifest(b)
    assert manifest.version == 2 and manifest.populations == ("entire_in", "edge")
    edge = load_model(manifest.model("knn", "2DS", "edge"), manifest)
    assert edge.n_features == 55
    assert load_model(manifest.model("knn", "2DS"), manifest).n_features == 47
    assert manifest.support("2DS", "edge")["training_n_s_range_px"] == [2.0, 200.0]
    data = json.loads((b / "bundle_manifest.json").read_text())
    for mutate, err in (
            (lambda d: d["models"].pop("edge/hgb_CIP"), BundleIntegrityError),          # incomplete
            (lambda d: d["populations"].pop("edge"), BundleIntegrityError),
            (lambda d: d["populations"]["edge"]["feature_schema"]["names"].reverse(), FeatureSchemaError),
            (lambda d: d["populations"]["edge"]["feature_schema"].update(digest="x"), FeatureSchemaError),
            (lambda d: d["models"]["edge/knn_2DS"].update(population="entire_in"), BundleIntegrityError)):
        bad = json.loads(json.dumps(data))
        mutate(bad)
        (b / "bundle_manifest.json").write_text(json.dumps(bad))
        with pytest.raises(err):
            load_bundle_manifest(b)
    (b / "bundle_manifest.json").write_text(json.dumps(data))


def test_split_mode_needs_v2_and_entire_only_reads_both(tmp_path):
    v1 = load_bundle_manifest(make_test_bundle(tmp_path / "v1"))
    v2 = load_bundle_manifest(make_split_test_bundle(tmp_path / "v2"))
    with pytest.raises(MLConfigurationError, match="entire_only"):
        ProbeMLSizer(v1, "2DS", ("knn",))                       # default split + v1
    with pytest.raises(MLConfigurationError, match="version-2"):
        ProbeMLSizer(v1, "2DS", ("knn",), population_mode="split")
    legacy = ProbeMLSizer(v2, "2DS", ("knn",), population_mode="entire_only")
    assert set(legacy.models) == {("entire_in", "knn")}
    split = ProbeMLSizer(v2, "2DS", ("knn", "hgb"))
    assert set(split.models) == {(p, f) for p in ("entire_in", "edge") for f in ("knn", "hgb")}
    with pytest.raises(MLConfigurationError):
        split.predict_log_correction(np.zeros((1, 47)), "edge")  # wrong design width


def test_split_requested_edge_models_are_verified_without_edge_rows(tmp_path):
    b = make_split_test_bundle(tmp_path / "b")
    manifest = load_bundle_manifest(b)
    with open(manifest.model("hgb", "2DS", "edge").path, "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(BundleIntegrityError, match="checksum"):
        ProbeMLSizer(manifest, "2DS", ("hgb",))
    ProbeMLSizer(manifest, "2DS", ("knn",))                     # untouched family still loads
    ProbeMLSizer(manifest, "2DS", ("hgb",), population_mode="entire_only")


def test_split_prediction_routing_order_support_and_mixed(tmp_path):
    from cops.ml.sizing.inference import mixed_predictions
    manifest = load_bundle_manifest(make_split_test_bundle(tmp_path / "b", y_entire=-0.2, y_edge=0.3))
    sizer = ProbeMLSizer(manifest, "2DS", ("knn", "hgb"))
    specs = [("entire", 6), ("edge", 9), ("out", 5), ("entire", 4), ("edge", 12), ("edge", 9), ("entire", 6)]
    level1, img, lens = _particles(specs)
    pred = predict_particles(sizer, level1, img, lens, batch_size=2)
    assert pred.population.tolist() == [1, 2, 0, 1, 2, 2, 1]
    st = pred.status["knn"]
    assert st.tolist() == [0, 0, S.STATUS_UNSUPPORTED_POPULATION, 0, 0, 0, 0]
    for f in ("knn", "hgb"):
        y = pred.y_hat[f]
        assert np.all(np.abs(y[pred.population == 1] + 0.2) < 0.05)
        assert np.all(np.abs(y[pred.population == 2] - 0.3) < 0.05)
        assert np.isnan(y[2]) and np.isnan(pred.diameter_um[f][2])
    # Repeated records of one particle get identical predictions; batching is irrelevant.
    assert pred.y_hat["knn"][1] == pred.y_hat["knn"][5] and pred.y_hat["knn"][0] == pred.y_hat["knn"][6]
    whole = predict_particles(sizer, level1, img, lens, batch_size=1000)
    for f in ("knn", "hgb"):
        np.testing.assert_array_equal(whole.y_hat[f], pred.y_hat[f])
    # Support flags use each population's own training range (entire 1-300, edge 2-200 px).
    level1["N_s"] = np.array([250.0, 250.0, 1.0, 1.5, 3.0, 9.0, 6.0])
    flags = predict_particles(sizer, level1, img, lens).support_flag
    assert flags[0] == 0 and flags[1] & S.SUPPORT_BIT_OUTSIDE_TRAINING
    assert flags[2] == 0                                          # unsupported row: no flag
    assert flags[3] == S.SUPPORT_BIT_UNTESTED_TINY                # 1.5 px: inside entire range
    # Mixed: entire-in rows from knn, edge rows from hgb, nothing borrowed.
    y, d, s = mixed_predictions(pred, "knn", "hgb")
    edge = pred.population == 2
    np.testing.assert_array_equal(y[edge], pred.y_hat["hgb"][edge])
    np.testing.assert_array_equal(y[~edge], pred.y_hat["knn"][~edge])
    np.testing.assert_array_equal(d[edge], pred.diameter_um["hgb"][edge])
    assert s.tolist() == st.tolist()


@pytest.mark.parametrize("kinds", [("entire", "entire"), ("edge", "edge"), ("out", "out")])
def test_split_prediction_with_empty_population_subsets(tmp_path, kinds):
    manifest = load_bundle_manifest(make_split_test_bundle(tmp_path / "b"))
    sizer = ProbeMLSizer(manifest, "2DS", ("rf",))
    level1, img, lens = _particles([(k, 7) for k in kinds])
    pred = predict_particles(sizer, level1, img, lens)
    expected = {"entire": 1, "edge": 2, "out": 0}[kinds[0]]
    assert pred.population.tolist() == [expected] * 2
    assert np.isfinite(pred.y_hat["rf"]).all() == (expected != 0)


def test_split_mode_requires_center_in_but_legacy_does_not(tmp_path):
    manifest = load_bundle_manifest(make_split_test_bundle(tmp_path / "b"))
    level1, img, lens = _particles([("entire", 6)])
    del level1["center_in"]
    with pytest.raises(FeatureSchemaError, match="center_in"):
        predict_particles(ProbeMLSizer(manifest, "2DS", ("knn",)), level1, img, lens)
    legacy = predict_particles(ProbeMLSizer(manifest, "2DS", ("knn",), population_mode="entire_only"),
                               level1, img, lens)
    assert legacy.population is None and legacy.status["knn"][0] == 0


@pytest.mark.parametrize("field", ["all_in", "ParticleTouchingEdge", "center_in"])
def test_split_missing_routing_value_is_a_row_status(tmp_path, field):
    manifest = load_bundle_manifest(make_split_test_bundle(tmp_path / "b"))
    level1, img, lens = _particles([("entire", 6), ("edge", 9), ("entire", 6)])
    level1 = {k: v.astype(np.float64) if k == field else v for k, v in level1.items()}
    level1[field][1] = np.nan
    pred = predict_particles(ProbeMLSizer(manifest, "2DS", ("knn",)), level1, img, lens)
    assert pred.status["knn"].tolist() == [0, S.STATUS_CONTRADICTORY_FLAGS, 0]
    assert pred.population.tolist() == [1, 0, 1] and np.isfinite(pred.y_hat["knn"][[0, 2]]).all()
    level1[field][1] = 0.5                                   # finite but not representable
    with pytest.raises(FeatureSchemaError):
        predict_particles(ProbeMLSizer(manifest, "2DS", ("knn",)), level1, img, lens)
    del level1[field]                                        # missing variable: schema error
    with pytest.raises(FeatureSchemaError):
        predict_particles(ProbeMLSizer(manifest, "2DS", ("knn",)), level1, img, lens)


@pytest.mark.filterwarnings("ignore:invalid value encountered in cast:RuntimeWarning")
def test_entire_only_keeps_strict_cast_of_missing_flags(tmp_path):
    manifest = load_bundle_manifest(make_split_test_bundle(tmp_path / "b"))
    level1, img, lens = _particles([("entire", 6), ("entire", 6)])
    level1["all_in"] = np.array([1.0, np.nan])
    with pytest.raises(FeatureSchemaError):
        predict_particles(ProbeMLSizer(manifest, "2DS", ("knn",), population_mode="entire_only"),
                          level1, img, lens)
