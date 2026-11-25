"""Regression tests for GUI timing plots."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import xarray as xr

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication

from cops.gui.data_manager import DataManager
from cops.gui.tabs.timing import TimingTab


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def make_data_manager():
    data_manager = DataManager()
    data_manager._ds_level2 = xr.Dataset(coords={"time": [0.0, 1.0]})
    data_manager._ds_level1 = xr.Dataset(
        {
            "time_sec": ("particle", [0.1, 0.2, 0.4, 1.1, 1.4]),
            "ParticleDiodeStats": (
                ("particle", "diode"),
                [[1, 0, 2], [0, 2, 0], [1, 1, 0], [3, 1, 1], [0, 2, 1]],
            ),
        }
    )
    return data_manager


def test_diode_hist_draws_scaled_flight_overlay_from_1d_total(qapp):
    tab = TimingTab(make_data_manager())

    tab._plot_diode_hist(tab.canvas.axes)

    assert any(line.get_label() == "Flight (scaled)" for line in tab.canvas.axes.lines)


def test_interarrival_fallback_draws_scaled_flight_overlay(qapp):
    tab = TimingTab(make_data_manager())

    tab._plot_interarrival(tab.canvas.axes)

    assert any(line.get_label() == "Flight (scaled)" for line in tab.canvas.axes.lines)
