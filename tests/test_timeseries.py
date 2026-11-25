"""Regression tests for GUI time-series axis conversion."""

import logging
import os
from datetime import timezone

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib.dates as mdates
import numpy as np
import pytest
import xarray as xr

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication

from cops.gui.data_manager import DataManager
from cops.gui.tabs.timeseries import TimeSeriesTab


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.mark.parametrize(
    ("start_date", "seconds", "expected_time"),
    [
        (None, 44965.0, "12:29:25"),
        ("2026-07-03 00:00:00 UTC", 44965.0, "12:29:25"),
        ("2026-07-03 06:30:00 UTC", 3600.0, "07:30:00"),
    ],
)
def test_hours_axis_uses_utc_start_time(qapp, start_date, seconds, expected_time):
    data_manager = DataManager()
    time_attrs = {} if start_date is None else {"start_date": start_date}
    data_manager._ds_level2 = xr.Dataset(
        coords={
            "time_sec": xr.DataArray(
                [seconds], dims="time_sec", attrs=time_attrs
            )
        }
    )
    tab = TimeSeriesTab(data_manager)

    plotted_time = tab._time_to_matplotlib_days(np.array([seconds]))[0]
    displayed_time = mdates.num2date(plotted_time, tz=timezone.utc).strftime(
        "%H:%M:%S"
    )

    assert displayed_time == expected_time


def test_epoch_level2_time_does_not_inherit_level1_start_date(qapp):
    data_manager = DataManager()
    data_manager._ds_level2 = xr.Dataset(
        coords={"time": xr.DataArray([44965.0], dims="time")}
    )
    data_manager._ds_level1 = xr.Dataset(
        {
            "time_sec": xr.DataArray(
                [0.0],
                dims="particle",
                attrs={"start_date": "2026-07-03 06:30:00 UTC"},
            )
        }
    )
    tab = TimeSeriesTab(data_manager)

    plotted_time = tab._time_to_matplotlib_days(np.array([44965.0]))[0]
    displayed_time = mdates.num2date(plotted_time, tz=timezone.utc).strftime(
        "%H:%M:%S"
    )

    assert displayed_time == "12:29:25"


def test_invalid_start_date_falls_back_to_relative_seconds(qapp, cops_caplog):
    data_manager = DataManager()
    data_manager._ds_level2 = xr.Dataset(
        coords={
            "time_sec": xr.DataArray(
                [3600.0],
                dims="time_sec",
                attrs={"start_date": "not-an-ISO-date"},
            )
        }
    )
    tab = TimeSeriesTab(data_manager)

    with cops_caplog.at_level(logging.WARNING, logger="cops.gui.tabs.timeseries"):
        plotted_time = tab._time_to_matplotlib_days(np.array([3600.0]))[0]

    displayed_time = mdates.num2date(plotted_time, tz=timezone.utc).strftime(
        "%H:%M:%S"
    )
    assert displayed_time == "01:00:00"
    assert "Invalid start_date metadata" in cops_caplog.text
