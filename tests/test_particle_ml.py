"""GUI inspection of stored ML outputs, including exact image/record alignment."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication

from cops.gui.data_manager import DataManager
from cops.gui.tabs.particles import ParticlesTab


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def ml_manager(families=("knn", "hgb"), sizing=True, classification=True):
    """Four distinct records, with nonmonotonic times and one failed prediction."""
    manager = DataManager()
    variables = {
        "time_sec": ("particle", [0.1, 1.1, 0.2, 1.2]),
        "D_s": ("particle", [100.0, 200.0, 300.0, 400.0]),
    }
    for family in families:
        if sizing:
            variables[f"D_s_{family}"] = ("particle", [110.0, 220.0, 330.0, 440.0])
            variables[f"ml_status_{family}"] = ("particle", [0, 0, 0, 7])
        if classification:
            # Failed record deliberately carries stale valid-looking fields.
            variables[f"ml_phase_{family}"] = ("particle", [1, 2, 2, 1])
            variables[f"ml_source_class_{family}"] = ("particle", [1, 2, 3, 1])
            variables[f"ml_class_status_{family}"] = ("particle", [0, 0, 0, 7])
            for category, scores in (
                ("drops", [0.8, 0.1, 0.2, 0.9]),
                ("columns", [0.1, 0.8, 0.1, 0.05]),
                ("ice", [0.1, 0.1, 0.7, 0.05]),
            ):
                variables[f"ml_p_{category}_{family}"] = ("particle", scores)
    if "hgb" in families and classification:
        variables["ml_phase_hgb"] = ("particle", [2, 2, 1, 2])
        variables["ml_source_class_hgb"] = ("particle", [2, 3, 1, 2])
        variables["ml_p_drops_hgb"] = ("particle", [0.1, 0.1, 0.8, 0.1])
        variables["ml_p_columns_hgb"] = ("particle", [0.8, 0.1, 0.1, 0.8])
        variables["ml_p_ice_hgb"] = ("particle", [0.1, 0.8, 0.1, 0.1])
    manager._ds_level1 = xr.Dataset(variables)
    manager._ds_level2 = xr.Dataset(coords={"time": [0.0, 1.0, 2.0]})
    manager._ds_header = xr.Dataset({"pixels": xr.DataArray(4)})
    images = []
    for length in [2, 3, 1, 2]:
        image = np.ones((length, 4), dtype=np.uint8)
        image[0, 0] = 0
        images.append(image)
    manager._ds_core = xr.Dataset({
        "image_len": ("Images", [2, 3, 1, 2]),
        "image": ("Pixels", np.concatenate(images).reshape(-1)),
    })
    return manager


def table_rows(tab):
    table = tab.ml_details_table
    names = [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
    return [dict(zip(names, [table.item(row, col).text() for col in range(table.columnCount())]))
            for row in range(table.rowCount())]


def show_details(manager):
    tab = ParticlesTab(manager)
    tab._rows_per_window = 1
    tab.details_cb.setChecked(True)
    tab.update_display()
    return tab


def test_ml_details_and_image_records_follow_nonmonotonic_times(qapp):
    tab = show_details(ml_manager())
    rows = table_rows(tab)
    assert [row["Record ID"] for row in rows] == ["1", "3"]
    assert [float(row["Raw D_s (µm)"]) for row in rows] == [100.0, 300.0]
    assert [float(row["ML size (µm)"]) for row in rows] == [110.0, 330.0]
    assert [row["Phase"].lower() for row in rows] == ["liquid", "ice"]
    assert [row["Category"].lower() for row in rows] == ["drops", "ice"]
    assert [float(row["Drops score"]) for row in rows] == [0.8, 0.2]
    assert tab.ml_details_table.editTriggers().value == 0


def test_switching_model_changes_scores_categories_and_pixel_colors(qapp):
    tab = show_details(ml_manager())
    tab.color_combo.setCurrentText("ML category")
    before = np.asarray(tab.canvas.fig.axes[0].images[0].get_array()).copy()
    tab.ml_family_combo.setCurrentText("HGB")
    rows = table_rows(tab)
    assert [row["Category"].lower() for row in rows] == ["columns", "drops"]
    assert [float(row["Drops score"]) for row in rows] == [0.1, 0.8]
    after = np.asarray(tab.canvas.fig.axes[0].images[0].get_array())
    assert before.shape == after.shape and before.ndim == 3
    assert not np.array_equal(before[0, 0], after[0, 0])
    np.testing.assert_array_equal(after[1, 0], [1.0, 1.0, 1.0])


def test_failed_predictions_show_unknown_even_when_stored_codes_look_valid(qapp):
    manager = ml_manager()
    manager.current_time_idx = 1
    tab = show_details(manager)
    tab.color_combo.setCurrentText("ML phase")
    rows = table_rows(tab)
    assert [row["Record ID"] for row in rows] == ["2", "4"]
    assert "unknown" in rows[1]["Phase"].lower()
    assert "unknown" in rows[1]["Category"].lower()
    assert "unsupported" in rows[1]["Class status"].lower()
    assert "unsupported" in rows[1]["Size status"].lower()
    # Failed sizing/probability fields must not appear as usable predictions.
    assert not any(char.isdigit() for char in rows[1]["ML size (µm)"])
    assert not any(char.isdigit() for char in rows[1]["Drops score"])


@pytest.mark.parametrize("mode", ["ML phase", "ML category"])
def test_float_decoded_integer_codes_keep_their_categories(qapp, mode):
    manager = ml_manager()
    for name in ("ml_phase_knn", "ml_source_class_knn", "ml_class_status_knn"):
        manager._ds_level1[name] = manager._ds_level1[name].astype(float)
    tab = show_details(manager)
    tab.color_combo.setCurrentText(mode)
    labels = [text.get_text().lower() for text in tab.canvas.fig.legends[0].get_texts()]
    assert not any("unknown" in label for label in labels)
    assert any(("liquid" if mode == "ML phase" else "drops") in label for label in labels)


@pytest.mark.parametrize("sizing,classification", [(True, False), (False, True)])
def test_partial_ml_outputs_do_not_substitute_other_products(qapp, sizing, classification):
    tab = show_details(ml_manager(families=("hgb",), sizing=sizing, classification=classification))
    assert tab.ml_family_combo.currentText() == "HGB"
    rows = table_rows(tab)
    if not classification:
        tab.color_combo.setCurrentText("ML phase")
        assert np.asarray(tab.canvas.fig.axes[0].images[0].get_array()).ndim == 2
        assert "unavailable" in (tab.ml_status_label.text() + " ".join(
            text.get_text() for text in tab.canvas.fig.texts)).lower()
    if not sizing:
        assert not any(char.isdigit() for char in rows[0]["ML size (µm)"])


def test_new_file_without_ml_and_empty_time_bin_clear_details(qapp):
    manager = ml_manager()
    tab = show_details(manager)
    manager.current_time_idx = 2
    assert tab.ml_details_table.rowCount() == 0
    manager._ds_level1 = manager._ds_level1.drop_vars([
        name for name in manager.particle_variable_names if name.startswith(("ml_", "D_s_"))
    ])
    manager._current_time_idx = 0
    manager.data_loaded.emit("no-ml.nc")
    assert not tab.ml_family_combo.isEnabled()


def test_pagination_keeps_details_and_image_record_ids_together(qapp):
    tab = show_details(ml_manager())
    tab._images_per_panel = 1
    tab.update_display()
    assert [row["Record ID"] for row in table_rows(tab)] == ["1"]
    tab._on_next()
    rows = table_rows(tab)
    assert [row["Record ID"] for row in rows] == ["3"]
    assert float(rows[0]["Raw D_s (µm)"]) == 300
    assert "3" in tab.canvas.fig._suptitle.get_text()


def test_selection_clears_when_pages_or_time_replace_displayed_records(qapp):
    manager = ml_manager()
    # Twenty particles in one time window: two pages at the normal 10/row limit.
    manager._ds_level1 = manager._ds_level1.isel(particle=np.arange(24) % 4)
    manager._ds_level1["time_sec"] = (
        "particle", np.r_[np.linspace(0.01, 0.99, 20), np.linspace(1.01, 1.99, 4)]
    )
    manager._ds_core = xr.Dataset({
        "image_len": ("Images", np.full(24, 2)),
        "image": ("Pixels", np.tile([0, 1, 1, 1, 1, 1, 1, 1], 24)),
    })
    tab = show_details(manager)
    tab.count_spin.setValue(10)

    def select_first():
        tab.ml_details_table.setCurrentCell(0, 0)
        tab.ml_details_table.cellClicked.emit(0, 0)
        record = tab.ml_details_table.item(0, 0).text()
        assert f"Selected particle record {record} " in tab.ml_status_label.text()

    def assert_cleared():
        assert not tab.ml_details_table.selectedItems()
        assert tab.ml_details_table.currentRow() == -1
        assert "Selected particle record" not in tab.ml_status_label.text()

    assert [row["Record ID"] for row in table_rows(tab)] == [str(i) for i in range(1, 11)]
    select_first()
    tab.next_btn.click()
    assert [row["Record ID"] for row in table_rows(tab)] == [str(i) for i in range(11, 21)]
    assert_cleared()
    select_first()
    tab.prev_btn.click()
    assert_cleared()
    select_first()
    manager.current_time_idx = 1
    assert [row["Record ID"] for row in table_rows(tab)] == ["21", "22", "23", "24"]
    assert_cleared()
    select_first()
    manager.current_time_idx = 2
    assert tab.ml_details_table.rowCount() == 0
    assert_cleared()


def test_selection_status_resets_for_model_switch_and_hidden_details(qapp):
    tab = show_details(ml_manager())
    for action in (lambda: tab.ml_family_combo.setCurrentText("HGB"),
                   lambda: tab.details_cb.setChecked(False)):
        tab.ml_details_table.setCurrentCell(0, 0)
        tab.ml_details_table.cellClicked.emit(0, 0)
        action()
        assert not tab.ml_details_table.selectedItems()
        assert tab.ml_details_table.currentRow() == -1
        assert "Selected particle record" not in tab.ml_status_label.text()
        assert "HGB" in tab.ml_status_label.text()


@pytest.mark.parametrize("diameter_name, legacy_alias", [
    ("D_selected", False),
    ("D_effective", False),
    ("D_selected", True),
])
def test_selected_diameter_shows_saved_fallback_independent_of_viewed_family(qapp, diameter_name, legacy_alias):
    manager = ml_manager()
    manager._ds_level1[diameter_name] = ("particle", [100.0, 880.0, 300.0, 400.0])
    manager._ds_level1[f"{diameter_name}_source"] = ("particle", [1, 0, 2, 1])
    if legacy_alias:
        manager._ds_level1["D_effective"] = ("particle", [1, 1, 1, 1])
        manager._ds_level1["D_effective_source"] = ("particle", [0, 0, 0, 0])
    tab = show_details(manager)
    rows = table_rows(tab)
    assert [float(row["Selected diameter (µm)"]) for row in rows] == [100, 300]
    assert [row["Diameter source"] for row in rows] == ["Raw D_s fallback", "Raw D_s below cutoff"]
    # The model's prediction remains visible even when processing fell back.
    assert float(rows[1]["ML size (µm)"]) == 330
    tab.ml_family_combo.setCurrentText("HGB")
    rows = table_rows(tab)
    assert [float(row["Selected diameter (µm)"]) for row in rows] == [100, 300]
    manager.current_time_idx = 1
    rows = table_rows(tab)
    assert float(rows[0]["Selected diameter (µm)"]) == 880
    assert rows[0]["Diameter source"] == "ML correction (saved selection)"
    assert rows[1]["ML size (µm)"] == "—"
    assert float(rows[1]["Selected diameter (µm)"]) == 400
    assert rows[1]["Diameter source"] == "Raw D_s fallback"


@pytest.mark.parametrize("diameter_name", ["D_selected", "D_effective"])
def test_absent_selected_outputs_are_unavailable_and_do_not_create_model_families(qapp, diameter_name):
    manager = ml_manager()
    tab = show_details(manager)
    assert all(row["Selected diameter (µm)"] == "—" and row["Diameter source"] == "Unavailable"
               for row in table_rows(tab))
    manager._ds_level1 = manager._ds_level1[["time_sec", "D_s"]]
    manager._ds_level1[diameter_name] = ("particle", [100, 200, 300, 400])
    manager._ds_level1[f"{diameter_name}_source"] = ("particle", [1, 1, 1, 1])
    manager.data_loaded.emit("no-family.nc")
    assert tab.ml_family_combo.count() == 0
    assert not tab.ml_family_combo.isEnabled()
