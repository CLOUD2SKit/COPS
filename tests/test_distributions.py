"""Regression tests for GUI distribution plots."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication

from cops.gui.data_manager import DataManager
from cops.gui.tabs.distributions import DistributionsTab


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.mark.parametrize("min_size", [0, 25])
def test_psd_minimum_size_highlight_draws_with_bin_edges(qapp, min_size):
    tab = DistributionsTab(DataManager())
    tab._log_x = False
    tab._log_y_psd = False
    tab._min_size = min_size

    tab._plot_psd(
        bin_centers=np.array([10, 20, 30, 40]),
        conc=np.array([1.0, 2.0, 3.0, 4.0]),
        bin_edges=np.array([5, 15, 25, 35, 45]),
    )

    assert len(tab.psd_canvas.axes.patches) == 2


def test_summary_sums_accepted_and_rejected_counts_across_bins(qapp):
    data_manager = DataManager()
    data_manager._ds_level2 = xr.Dataset(
        {
            "count": (("time", "bins"), [[1.0, np.nan, 3.0]]),
            "REJ_count": (("time", "bins"), [[2.0, 4.0, np.nan]]),
        }
    )
    tab = DistributionsTab(data_manager)

    tab._update_summary()

    assert tab._summary_labels["Accepted"].text() == "4"
    assert tab._summary_labels["Rejected"].text() == "6"


def test_shape_plot_draws_rectangle_and_ellipse_aspect_ratios(qapp):
    data_manager = DataManager()
    data_manager._ds_level2 = xr.Dataset(
        {
            "mean_aspect_ratio_rectangle": (
                ("time", "bins"), [[0.8, 0.7, 0.6]]
            ),
            "mean_aspect_ratio_ellipse": (
                ("time", "bins"), [[0.9, 0.85, 0.75]]
            ),
        }
    )
    tab = DistributionsTab(data_manager)

    tab._plot_shape(np.array([100.0, 200.0, 300.0]))

    labels = {line.get_label() for line in tab.shape_canvas.axes.lines}
    assert labels == {"Rectangle Aspect Ratio", "Ellipse Aspect Ratio"}
