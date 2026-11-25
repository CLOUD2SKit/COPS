"""Feature schema, mask descriptors, casts and eligibility of the ML recipe (no scikit-learn)."""

import numpy as np
import pytest

from cops.constants import DIAMETER_CATEGORIES, ML_DIAMETER_FAMILIES
from cops.ml import features as F
from cops.ml import schema as S
from cops.ml.errors import FeatureSchemaError


def test_schema_has_47_ordered_predictors_and_public_names():
    assert S.N_FEATURES == 47
    assert S.FEATURE_NAMES[:2] == ("log_n_s", "np_over_ns")
    assert S.FEATURE_NAMES[13] == "m_log_height"
    assert S.FEATURE_NAMES[-2:] == ("area_ns_ratio", "bbox_ns_ratio")
    assert len(set(S.FEATURE_NAMES)) == 47
    # Public diameter names are exactly D_s_knn/D_s_rf/D_s_hgb on choices 8-10.
    for choice, family in ML_DIAMETER_FAMILIES.items():
        assert DIAMETER_CATEGORIES[choice][0] == S.DIAMETER_VARIABLE[family] == f"D_s_{family}"
    assert [DIAMETER_CATEGORIES[k][0] for k in range(1, 8)] == [
        "D_t", "D_p", "D_m", "D_h", "D_eq", "D_s", "D_korolev"]
    assert not any("D_ml" in v[0] for v in DIAMETER_CATEGORIES.values())


def test_single_pixel_descriptor():
    d = F.describe_mask(np.array([[True]]))
    v = dict(zip(S.MASK_FEATURE_NAMES, d.values))
    # Height, width and both moment lengths of one pixel are 1 -> log1p(1).
    for name in ("m_log_height", "m_log_width", "m_log_major_moment", "m_log_minor_moment"):
        assert v[name] == np.log1p(1.0)
    assert v["m_extent"] == 1.0 and v["m_hole_fraction"] == 0.0
    assert v["m_abs_correlation"] == 0.0 and v["m_moment_aspect"] == 1.0
    assert (d.area_px, d.bbox_max_px, d.n_components, d.n_holes) == (1, 1, 1, 0)


def test_ring_and_fragments():
    ring = np.ones((3, 3), dtype=bool)
    ring[1, 1] = False
    d = F.describe_mask(np.pad(ring, 4))           # padding must not matter (crop)
    v = dict(zip(S.MASK_FEATURE_NAMES, d.values))
    assert d.n_holes == 1 and d.area_px == 8
    assert v["m_hole_fraction"] == pytest.approx(1 / 9)
    assert v["m_log_holes"] == np.log1p(1)
    frag = np.zeros((5, 9), dtype=bool)
    frag[1:3, 1:3] = True
    frag[2, 6:9] = True
    d2 = F.describe_mask(frag)
    v2 = dict(zip(S.MASK_FEATURE_NAMES, d2.values))
    assert d2.n_components == 2
    assert v2["m_largest_component_fraction"] == pytest.approx(4 / 7)


def test_image_axes_are_preserved():
    m = np.zeros((6, 6), dtype=bool)
    m[1:5, 2] = True        # vertical bar: tall in the slice direction
    m[4, 2:5] = True
    a = dict(zip(S.MASK_FEATURE_NAMES, F.describe_mask(m).values))
    b = dict(zip(S.MASK_FEATURE_NAMES, F.describe_mask(m.T).values))
    assert a["m_log_height"] == b["m_log_width"] and a["m_log_height"] != a["m_log_width"]
    assert [a[f"m_row_profile_{i}"] for i in range(8)] == [b[f"m_column_profile_{i}"] for i in range(8)]


def test_memo_is_bit_identical():
    rng = np.random.default_rng(1)
    memo = F.DescriptorMemo(max_entries=2)
    for _ in range(10):
        m = rng.random((7, 9)) > 0.5
        if m.any():
            np.testing.assert_array_equal(memo(m).values, F.describe_mask(m).values)


def _stored(n=1, **over):
    base = dict(N_s=10.0, D_s=100.0, N_p=8.0, N_t=9.0, perimeter=30.0, AreaRatioFilled=0.7,
                area_pixels=50.0, ParticleAxisRatio=0.9, PercentShadowArea=60.0,
                MaxHoleDiameter=0, EdgeAtMaxHole=0, ParticleIsHollow=0, all_in=1,
                ParticleTouchingEdge=0)
    base.update(over)
    return {k: np.full(n, v) for k, v in base.items()}


def test_storage_dtype_casts():
    level1 = _stored(N_s=10.000000001234)          # float64 input
    stored = F.cast_stored_fields(level1)
    assert stored["N_s"].dtype == np.float32 and stored["ParticleAxisRatio"].dtype == np.float64
    assert stored["MaxHoleDiameter"].dtype == np.int16 and stored["ParticleIsHollow"].dtype == np.int8
    cols = F.stored_feature_columns(stored)
    assert cols["log_n_s"][0] == np.log(np.float64(np.float32(10.000000001234)))
    with pytest.raises(FeatureSchemaError):
        F.cast_stored_fields(_stored(MaxHoleDiameter=2.5))
    bad = _stored()
    del bad["perimeter"]
    with pytest.raises(FeatureSchemaError):
        F.cast_stored_fields(bad)


def test_zero_denominators_and_flags():
    stored = F.cast_stored_fields(_stored(MaxHoleDiameter=3, EdgeAtMaxHole=0, ParticleIsHollow=2))
    cols = F.stored_feature_columns(stored)
    assert cols["hole_over_edge"][0] == 0.0           # training convention, not NaN
    assert cols["hole_over_ns"][0] == pytest.approx(0.3)
    assert cols["flag_split"][0] == 1.0 and cols["flag_hollow"][0] == 0.0
    assert cols["shadow_fraction"][0] == pytest.approx(0.6)


def _image_setup(images):
    starts, ends = F.particle_slice_bounds([im.shape[0] for im in images])
    return np.concatenate(images), starts, ends


def test_eligibility_status_precedence():
    ok = np.ones((5, 16), dtype=np.uint8)
    ok[1:4, 5:8] = 0
    empty = np.ones((3, 16), dtype=np.uint8)
    edge = np.ones((3, 16), dtype=np.uint8)
    edge[1, 0] = 0
    images = [ok, ok, ok, ok, empty, edge, ok]
    image2d, starts, ends = _image_setup(images)
    level1 = _stored(n=7)
    level1["all_in"][1] = 0                       # -> incomplete
    level1["ParticleTouchingEdge"][2] = 1         # -> touching edge
    level1["N_s"][3] = 0.0                        # -> invalid size
    level1["ParticleAxisRatio"][6] = np.nan       # -> non-finite predictor
    batch = F.build_design(F.cast_stored_fields(level1), image2d, starts, ends, np.arange(7))
    assert batch.status.tolist() == [S.STATUS_PREDICTED, S.STATUS_INCOMPLETE_IMAGE,
                                     S.STATUS_TOUCHING_EDGE, S.STATUS_INVALID_STORED_SIZE,
                                     S.STATUS_EMPTY_MASK, S.STATUS_TOUCHING_EDGE,
                                     S.STATUS_NONFINITE_PREDICTOR]
    assert np.isfinite(batch.X[0]).all()
    assert np.isnan(batch.X[1:]).all()
    # Same particle evaluated alone gives the same row (batching does not matter).
    one = F.build_design(F.cast_stored_fields(level1), image2d, starts, ends, np.array([0]))
    np.testing.assert_array_equal(one.X[0], batch.X[0])


def test_particle_mask_value_is_configurable():
    img = np.zeros((4, 10), dtype=np.uint8)
    img[1:3, 3:6] = 1                              # shadow written as 1
    image2d, starts, ends = _image_setup([img])
    stored = F.cast_stored_fields(_stored())
    a = F.build_design(stored, image2d, starts, ends, np.arange(1), particle_mask=1)
    b = F.build_design(stored, 1 - image2d, starts, ends, np.arange(1), particle_mask=0)
    np.testing.assert_array_equal(a.X, b.X)
    assert a.status[0] == S.STATUS_PREDICTED


# ---- split populations: edge recipe and routing --------------------------------------------
V1_ENTIRE_DIGEST = "3a0a7bc62a139bfc719a096d7eef83a702510578f002f7073257f72028e04338"


def test_split_schema_keeps_frozen_entire_in_digest():
    assert S.N_EDGE_FEATURES == 55
    assert S.EDGE_ALL_FEATURE_NAMES[:47] == S.FEATURE_NAMES
    assert S.EDGE_ALL_FEATURE_NAMES[47:] == (
        "e_n_edges", "e_contact_sum_over_ns", "e_contact_max_over_ns", "e_contact_over_slices",
        "e_slices_over_ns", "e_diodes_over_ns", "e_margin_over_ns", "e_edge_pixel_fraction")
    # The entire-in digest is the version-1 digest (v1 bundles keep loading).
    assert S.feature_schema_digest() == S.feature_schema_digest("entire_in") == V1_ENTIRE_DIGEST
    assert S.feature_schema_digest("edge") != V1_ENTIRE_DIGEST
    assert "center_in" not in S.STORED_FIELD_DTYPES
    assert DIAMETER_CATEGORIES[11][0] == S.MIXED_DIAMETER_VARIABLE == "D_s_ml"
    assert "ml" not in S.FAMILIES


def test_end_diode_span_includes_gaps_and_features_are_exact():
    # 10 slices x 8 diodes; first diode shadowed on slices 2, 3 and 7 (gap 4-6).
    m = np.zeros((10, 8), dtype=bool)
    m[1:9, 1:5] = True
    m[[2, 3, 7], 0] = True
    info = F.edge_info(m)
    assert info["run_first_px"] == 6                 # first-to-last, not longest run (2)
    assert (info["touch_first"], info["touch_last"], info["run_last_px"]) == (1, 0, 0)
    assert (info["slice_extent_px"], info["diode_extent_px"]) == (8, 5)
    assert (info["edge_pixels"], info["area_px"]) == (3, 35)
    n_s = np.float32(9.5)
    v = F.edge_feature_values(info, n_s)
    ns = np.float64(n_s)
    expected = [1, 6 / ns, 6 / ns, 6 / 8, 8 / ns, 5 / ns, (8 - 6) / ns, 3 / 35]
    assert v.dtype == np.float64 and v.tolist() == expected
    assert F.edge_mask_consistent(info, 1) and not F.edge_mask_consistent(info, 2)


def test_edge_features_two_edges_symmetry_and_padding():
    m = np.zeros((9, 6), dtype=bool)
    m[1:8, :] = True
    m[[1, 7], 0] = False
    m[1:3, 5] = False
    info = F.edge_info(m)
    assert (info["touch_first"] + info["touch_last"], info["run_first_px"], info["run_last_px"]) == (2, 5, 5)
    v = F.edge_feature_values(info, 7.0)
    # Reversing the diode or slice direction leaves every descriptor unchanged.
    np.testing.assert_array_equal(F.edge_feature_values(F.edge_info(m[:, ::-1]), 7.0), v)
    np.testing.assert_array_equal(F.edge_feature_values(F.edge_info(m[::-1]), 7.0), v)
    # Blank slices before/after the shadow (padding) do not change them.
    padded = np.vstack([np.zeros((3, 6), bool), m, np.zeros((2, 6), bool)])
    np.testing.assert_array_equal(F.edge_feature_values(F.edge_info(padded), 7.0), v)
    with pytest.raises(ValueError):
        F.edge_info(np.zeros((3, 6), bool))


@pytest.mark.parametrize("all_in,center_in,touch,pop,status", [
    (1, 1, 0, S.POPULATION_ENTIRE_IN, S.STATUS_PREDICTED),
    (0, 1, 1, S.POPULATION_EDGE, S.STATUS_PREDICTED),
    (0, 1, 2, S.POPULATION_EDGE, S.STATUS_PREDICTED),
    (0, 0, 1, S.POPULATION_UNSUPPORTED, S.STATUS_UNSUPPORTED_POPULATION),   # center-out
    (0, 0, 0, S.POPULATION_UNSUPPORTED, S.STATUS_UNSUPPORTED_POPULATION),   # COPS zero-area marker
    (1, 0, 0, S.POPULATION_UNSUPPORTED, S.STATUS_CONTRADICTORY_FLAGS),      # entire-in, not center-in
    (1, 1, 1, S.POPULATION_UNSUPPORTED, S.STATUS_CONTRADICTORY_FLAGS),      # entire-in but touching
    (0, 1, 0, S.POPULATION_UNSUPPORTED, S.STATUS_CONTRADICTORY_FLAGS),      # incomplete, no touch
    (0, 1, 3, S.POPULATION_UNSUPPORTED, S.STATUS_CONTRADICTORY_FLAGS),      # out of range
    (0, -1, 1, S.POPULATION_UNSUPPORTED, S.STATUS_CONTRADICTORY_FLAGS),     # missing center_in
])
def test_route_populations_table(all_in, center_in, touch, pop, status):
    stored = F.cast_stored_fields(_stored(all_in=all_in, ParticleTouchingEdge=touch))
    p, s = F.route_populations(stored, {"center_in": np.array([center_in], dtype=np.int8)})
    assert (p[0], s[0]) == (pop, status)


def test_routing_fields_cast():
    level1 = _stored(n=3)
    with pytest.raises(FeatureSchemaError, match="center_in"):
        F.cast_routing_fields(level1, 3)               # split mode needs the variable
    level1["center_in"] = np.array([1.0, np.nan, 0.0])
    assert F.cast_routing_fields(level1, 3)["center_in"].tolist() == [1, -1, 0]
    level1["center_in"] = np.array([1.0, 0.5, 0.0])
    with pytest.raises(FeatureSchemaError):
        F.cast_routing_fields(level1, 3)


def _edge_image(n_slices=10, n_diodes=16, first_rows=(4, 5, 6)):
    img = np.ones((n_slices, n_diodes), dtype=np.uint8)
    img[1:n_slices - 1, 2:8] = 0
    img[list(first_rows), 0:2] = 0
    return img


def test_split_design_mixed_batch_statuses_and_order():
    ok = np.ones((5, 16), dtype=np.uint8)
    ok[1:4, 5:8] = 0
    edge = _edge_image()
    edge_not_center = np.ones((4, 16), dtype=np.uint8)
    edge_not_center[0:4, 0:3] = 0                  # first-diode span == slice extent
    images = [ok, edge, ok, np.ones((3, 16), np.uint8), edge, edge_not_center, ok, edge, ok]
    image2d, starts, ends = _image_setup(images)
    level1 = _stored(n=9)
    flags = [(1, 1, 0), (0, 1, 1), (1, 1, 0), (0, 1, 1), (0, 1, 2), (0, 1, 1), (1, 1, 0), (0, 1, 1), (1, 1, 0)]
    level1["all_in"] = np.array([f[0] for f in flags])
    level1["center_in"] = np.array([f[1] for f in flags])
    level1["ParticleTouchingEdge"] = np.array([f[2] for f in flags])
    level1["N_s"][7] = np.inf                       # edge row with invalid stored size
    stored = F.cast_stored_fields(level1)
    routing = F.cast_routing_fields(level1, 9)
    b = F.build_split_design(stored, routing, image2d, starts, ends, np.arange(9))
    assert b.status.tolist() == [0, 0, 0, S.STATUS_EMPTY_MASK, S.STATUS_CONTRADICTORY_FLAGS,
                                 S.STATUS_CONTRADICTORY_FLAGS, 0, S.STATUS_INVALID_STORED_SIZE, 0]
    assert b.population.tolist() == [1, 2, 1, 2, 0, 0, 1, 2, 1]
    assert np.isfinite(b.X_entire[[0, 2, 6, 8]]).all() and np.isnan(b.X_entire[[1, 3, 4, 5, 7]]).all()
    assert np.isfinite(b.X_edge[1]).all() and np.isnan(np.delete(b.X_edge, 1, axis=0)).all()
    # Entire-in predictors are those of the legacy recipe; edge rows add 8 descriptors.
    legacy = F.build_design(stored, image2d, starts, ends, np.array([0, 2]))
    np.testing.assert_array_equal(b.X_entire[[0, 2]], legacy.X)
    mask = image2d[starts[1]:ends[1]] == 0
    np.testing.assert_array_equal(b.X_edge[1, 47:], F.edge_feature_values(F.edge_info(mask), stored["N_s"][1]))
    d = F.describe_mask(mask)
    np.testing.assert_array_equal(b.X_edge[1, 13:45], d.values)     # cropped mask descriptors
    # Any row subset / order gives identical rows.
    sub = F.build_split_design(stored, routing, image2d, starts, ends, np.array([8, 1, 0]))
    np.testing.assert_array_equal(sub.X_edge[1], b.X_edge[1])
    np.testing.assert_array_equal(sub.X_entire[[0, 2]], b.X_entire[[8, 0]])
    # An entire-in row whose mask touches an end diode contradicts its flags.
    touch = np.ones((3, 16), dtype=np.uint8)
    touch[1, 0:3] = 0
    image2d, starts, ends = _image_setup([touch])
    one = F.build_split_design(F.cast_stored_fields(_stored()), {"center_in": np.array([1], np.int8)},
                               image2d, starts, ends, np.arange(1))
    assert (one.status[0], one.population[0]) == (S.STATUS_CONTRADICTORY_FLAGS, S.POPULATION_UNSUPPORTED)
