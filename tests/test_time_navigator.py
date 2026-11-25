"""Regression tests for the GUI time navigator."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication

from cops.gui.data_manager import DataManager
from cops.gui.widgets.time_navigator import TimeNavigator


@pytest.fixture(scope="module")
def qapp():
    """Provide the application object required to construct Qt widgets."""
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def time_navigator(qapp):
    """Build a navigator with a small seconds-from-midnight time axis."""
    data_manager = DataManager()
    data_manager._ds_level2 = xr.Dataset(
        {"tas": ("time", np.array([90.0, 100.0, 110.0]))},
        coords={"time": np.array([44964.0, 44965.0, 44966.0])}
    )
    return TimeNavigator(data_manager), data_manager


@pytest.mark.parametrize("entered_time", ["12:29:25", "122925"])
def test_hms_entry_selects_nearest_time(time_navigator, entered_time):
    """Displayed and compact HMS inputs should both navigate on Return."""
    navigator, data_manager = time_navigator
    navigator.time_input.setText(entered_time)

    navigator.time_input.returnPressed.emit()

    assert data_manager.current_time_idx == 1
    assert navigator.time_input.text() == "12:29:25"


def test_wc_is_available_for_time_bar(time_navigator):
    navigator, _ = time_navigator

    assert navigator.var_combo.findText("WC") >= 0


def test_tas_selection_populates_time_bar(time_navigator):
    navigator, _ = time_navigator

    navigator._current_var = "TAS"
    navigator._update_bar_data()

    np.testing.assert_allclose(navigator.time_bar._data, [90.0, 100.0, 110.0])
