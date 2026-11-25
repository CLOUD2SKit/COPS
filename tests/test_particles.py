"""Regression tests for the GUI particle-image tab."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("PyQt6")
from matplotlib.colors import to_rgb
from PyQt6.QtWidgets import QApplication

from cops.gui.data_manager import DataManager
from cops.gui.tabs.particles import (
    COLOR_MODES,
    HABIT_COLORS,
    REJECT_CODE_COLORS,
    ParticlesTab,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def make_particle_manager(include_habit=True, include_reject=True):
    """Build a small, renderable Level-1/Core particle dataset."""
    particle_images = 1 - np.array(
        [
            [[1, 0, 0, 1], [0, 1, 0, 0]],
            [[0, 1, 1, 0], [1, 0, 0, 1]],
            [[1, 1, 0, 0], [0, 0, 1, 1]],
        ],
        dtype=np.uint8,
    )
    level1_vars = {
        "time_sec": ("particle", [0.1, 0.2, 0.3]),
    }
    if include_habit:
        level1_vars["HolroydHabit"] = (
            "particle",
            np.array([b"s", b"i", b"d"], dtype="S1"),
        )
    if include_reject:
        level1_vars["ParticleAutoReject"] = (
            "particle",
            np.array([48, 83, 82], dtype=np.int16),
        )

    manager = DataManager()
    manager._ds_level2 = xr.Dataset(coords={"time": [0.0]})
    manager._ds_level1 = xr.Dataset(level1_vars)
    manager._ds_header = xr.Dataset({"pixels": xr.DataArray(4)})
    manager._ds_core = xr.Dataset(
        {
            "image_len": ("Images", [2, 2, 2]),
            "image": ("Pixels", particle_images.reshape(-1)),
        }
    )
    return manager


def test_file_load_resets_accumulated_minimum_view_width(qapp):
    data_manager = DataManager()
    tab = ParticlesTab(data_manager)
    tab._min_view_width = 5000

    data_manager.data_loaded.emit("new-file.nc")

    assert tab._min_view_width == 100


def test_color_selector_exposes_requested_modes(qapp):
    tab = ParticlesTab(DataManager())

    assert tuple(
        tab.color_combo.itemText(i) for i in range(tab.color_combo.count())
    ) == COLOR_MODES
    assert tab._color_mode == "Monochrome"

    tab.color_combo.setCurrentText("Habit")
    assert tab._color_mode == "Habit"


@pytest.mark.parametrize(
    ("raw_code", "expected"),
    [
        (np.bytes_("s"), "s"),
        (np.int16(115), "s"),
        (np.int16(0), "0"),
        (np.nan, "?"),
        ("", "?"),
    ],
)
def test_particle_code_normalization(raw_code, expected):
    assert ParticlesTab._normalize_particle_code(raw_code) == expected


def test_habit_palette_uses_high_contrast_colors():
    assert HABIT_COLORS == {
        "s": "#0072B2",
        "l": "#E69F00",
        "o": "#00A6D6",
        "t": "#666666",
        "h": "#6A3D9A",
        "i": "#D55E00",
        "g": "#A6761D",
        "d": "#009E73",
        "a": "#CC79A7",
        "I": "#0000A6",
        "M": "#333333",
        "C": "#7A8B00",
    }


def test_reject_palette_uses_distinct_semantic_anchor_colors():
    assert {
        code: REJECT_CODE_COLORS[code]
        for code in ("0", "H", "R", "S", "D", "I")
    } == {
        "0": "#009E73",
        "H": "#0072B2",
        "R": "#CC79A7",
        "S": "#D55E00",
        "D": "#333333",
        "I": "#E69F00",
    }


def test_habit_and_reject_modes_color_stitched_particles_and_add_legend(qapp):
    tab = ParticlesTab(make_particle_manager())
    tab._rows_per_window = 1

    tab.color_combo.setCurrentText("Habit")

    habit_image = np.asarray(tab.canvas.fig.axes[0].images[0].get_array())
    np.testing.assert_allclose(habit_image[0, 0], to_rgb(HABIT_COLORS["s"]))
    np.testing.assert_allclose(habit_image[1, 2], to_rgb(HABIT_COLORS["i"]))
    np.testing.assert_allclose(habit_image[1, 0], [1.0, 1.0, 1.0])
    habit_labels = {
        text.get_text() for text in tab.canvas.fig.legends[0].get_texts()
    }
    assert habit_labels == {"s: Sphere", "i: Irregular", "d: Dendrite"}

    tab.color_combo.setCurrentText("Reject code")

    reject_image = np.asarray(tab.canvas.fig.axes[0].images[0].get_array())
    np.testing.assert_allclose(reject_image[0, 0], to_rgb(REJECT_CODE_COLORS["0"]))
    np.testing.assert_allclose(reject_image[1, 2], to_rgb(REJECT_CODE_COLORS["S"]))
    reject_labels = {
        text.get_text() for text in tab.canvas.fig.legends[0].get_texts()
    }
    assert reject_labels == {
        "0: Accepted",
        "S: Shattering artifact",
        "R: Reaccepted",
    }


def test_missing_color_variable_falls_back_to_monochrome(qapp):
    tab = ParticlesTab(make_particle_manager(include_habit=False))
    tab._rows_per_window = 1

    tab.color_combo.setCurrentText("Habit")

    rendered = np.asarray(tab.canvas.fig.axes[0].images[0].get_array())
    assert rendered.ndim == 2
    assert any(
        text.get_text() == "HolroydHabit unavailable; showing monochrome"
        for text in tab.canvas.fig.texts
    )
