# cops.gui.widgets

## Overview

Reusable PyQt6 widgets for the COPS Browser. `PlotCanvas` and `PlotWidget`
embed a matplotlib `Figure` through the QtAgg backend. Every tab except
`PropertiesTab` draws into a `PlotCanvas`; `PlotWidget` has no callers in `cops/`
or `tests/`. `TimeBar` and `TimeNavigator` make up the time-navigation strip under the
main window's tabs. The strip shows a mini time series of the loaded file and
controls `DataManager.current_time_idx` and `DataManager.time_range`
(`cops/gui/data_manager.py`).

## Interface

- Package exports: `__all__ = ['PlotCanvas', 'TimeNavigator']`. `PlotWidget` and `TimeBar` must be imported from their modules [__init__.py:__all__]
- `PlotCanvas(parent: Optional[QWidget] = None, width: float = 10, height: float = 8, dpi: int = 100)`: a `FigureCanvasQTAgg` subclass with a public `fig` (matplotlib `Figure`) [plot_canvas.py:PlotCanvas.__init__]
  - `axes` (property): a lazily created `fig.add_subplot(111)`, cached [plot_canvas.py:PlotCanvas.axes]
  - `clear()`: runs `fig.clear()` and drops the cached axes [plot_canvas.py:PlotCanvas.clear]
  - `create_subplots(nrows=1, ncols=1, **kwargs) -> (fig, axes)`: clears the figure, then calls `fig.subplots(...)` [plot_canvas.py:PlotCanvas.create_subplots]
  - `refresh()`: runs `fig.canvas.draw()` and then `flush_events()` [plot_canvas.py:PlotCanvas.refresh]
- `PlotWidget(parent=None, toolbar: bool = False, width=10, height=8, dpi=100)`: a `QWidget` that holds a `PlotCanvas` and, optionally, a `NavigationToolbar2QT`. It exposes the `fig` and `axes` properties and `clear()` / `refresh()` [plot_canvas.py:PlotWidget]
- `TimeBar(parent: Optional[QWidget] = None)`: a `QFrame` that paints a bar chart, range markers and the current-position marker in normalized [0, 1] coordinates [time_navigator.py:TimeBar]
  - Signals: `clicked = pyqtSignal(float)` (a normalized position) and `range_selected = pyqtSignal(float, float)` (normalized start and end) [time_navigator.py:TimeBar]
  - Setters: `set_data(data: np.ndarray, use_log: bool = False)`, `set_current_position(pos: float)`, `set_range(start: float, end: float)` and `set_view_range(start: float, end: float)` [time_navigator.py:TimeBar.set_data] [time_navigator.py:TimeBar.set_current_position] [time_navigator.py:TimeBar.set_range] [time_navigator.py:TimeBar.set_view_range]
- `TimeNavigator(data_manager: DataManager, parent: Optional[QWidget] = None)`: combines a `TimeBar` (`time_bar`), a horizontal pan `scroll_bar`, a bar-variable combo (`var_combo`, with options `'Count', 'Nt', 'WC', 'IWC', 'LWC', 'dBZ', 'TAS'`), a time entry (`time_input`) with an HMS/SFM toggle (`format_btn`), the first/prev/next/last buttons, `particle_label`, "Reset Zoom" (`reset_btn`) and `file_label` [time_navigator.py:TimeNavigator.__init__] [time_navigator.py:TimeNavigator._setup_ui]
  - Defines no signals of its own. Navigation goes through `DataManager.current_time_idx` / `set_time_range`, and tabs listen to `DataManager.time_changed` [time_navigator.py:TimeNavigator._on_bar_clicked] [../data_manager.py:DataManager.current_time_idx]
- Subdirectories: None.

## Invariants

- TimeBar positions are normalized to [0, 1]. `set_current_position` and `set_range` clamp their values to [0, 1]. `set_view_range` keeps `_view_end >= _view_start + 1e-6`. `set_range` does not enforce `start <= end` [time_navigator.py:TimeBar.set_current_position] [time_navigator.py:TimeBar.set_range] [time_navigator.py:TimeBar.set_view_range]
- Bars are normalized with the min and max of the currently visible slice, not of the whole file. Log scaling is `log10(max(v, 1e-10))`. `TimeNavigator` enables log scaling only for `'Nt'` [time_navigator.py:TimeBar.paintEvent] [time_navigator.py:TimeNavigator._update_bar_data]
- A left press always emits `clicked`. On release, `range_selected` is also emitted when the drag spans more than 5 px, so a drag emits both signals. `mouseMoveEvent` tracks the drag in between, and the 5 px are measured in the zoomed view [time_navigator.py:TimeBar.mousePressEvent] [time_navigator.py:TimeBar.mouseMoveEvent] [time_navigator.py:TimeBar.mouseReleaseEvent]
- Converting between indices and positions, where `n = data_manager.n_times`:
  - The current-position marker is drawn at `(idx + 0.5) / n`.
  - A click selects `idx = min(int(pos * n), n - 1)`.
  - A drag selects `start_idx = int(start*n)`, clamped to `[0, n-1]`, and `end_idx = int(end*n)`, clamped to `[start_idx+1, n]`. The end index is exclusive.

  [time_navigator.py:TimeNavigator._on_time_changed] [time_navigator.py:TimeNavigator._on_bar_clicked] [time_navigator.py:TimeNavigator._on_bar_range_selected]
- `TimeNavigator` subscribes to `data_loaded`, `time_changed` and `time_range_changed`. When the range changes, it sets both the bar's view and its range to `start/n`..`end/n` and updates the scroll bar (page step `end - start`) with its signals blocked [time_navigator.py:TimeNavigator._connect_signals] [time_navigator.py:TimeNavigator._on_range_changed]
- On `data_loaded`, `TimeNavigator` sets `file_label`, reloads the bar data, moves the marker to 0, and resets the range, view and scroll bar to the full file [time_navigator.py:TimeNavigator._on_data_loaded]
- `particle_label` updates only on `time_changed`, so a new file keeps the previous label until the time index changes [time_navigator.py:TimeNavigator._on_time_changed]
- The `'Count'` bar reads the private `DataManager._ds_level1['image_sec']`, falling back to `['time_sec']`. It bins particles with `np.searchsorted(times, image_sec, side='right') - 1`, `np.clip` and `np.bincount`. The clip counts particles outside the time range in the first or last bin, so this bar can disagree with `DataManager`'s particle mapping, which excludes them and limits the last bin to 1 s. Any other variable comes from `data_manager.get_variable(name)` [time_navigator.py:TimeNavigator._update_bar_data]
- The time entry accepts `H:M:S` or compact `HHMMSS` in HMS mode, and seconds-from-midnight (a float) in SFM mode. Minutes and seconds must be below 60. The entry snaps to the nearest index with `np.argmin(abs(time - sfm))`. Invalid input is silently ignored [time_navigator.py:TimeNavigator._on_time_entered]
- `_go_prev` and `_go_next` do `current_time_idx -= 1` / `+= 1` without clamping. They rely on the `DataManager.current_time_idx` setter to clamp [time_navigator.py:TimeNavigator._go_prev] [time_navigator.py:TimeNavigator._go_next] [../data_manager.py:DataManager.current_time_idx]
- `PlotCanvas` turns on `fig.set_tight_layout(True)`. `create_subplots` does not update the cached `axes` [plot_canvas.py:PlotCanvas.__init__] [plot_canvas.py:PlotCanvas.create_subplots]

## Side Effects

- DataManager mutation:
  - `current_time_idx` is assigned on a bar click, time entry, or first/prev/next/last [time_navigator.py:TimeNavigator._on_bar_clicked] [time_navigator.py:TimeNavigator._on_time_entered] [time_navigator.py:TimeNavigator._go_first] [time_navigator.py:TimeNavigator._go_last]
  - `set_time_range(...)` is called on a bar drag or scroll-bar pan [time_navigator.py:TimeNavigator._on_bar_range_selected] [time_navigator.py:TimeNavigator._on_scroll_changed]
  - `reset_time_range()` is called from "Reset Zoom" [time_navigator.py:TimeNavigator._on_reset_zoom]
- Qt repaint (`update()`) from every `TimeBar` setter and mouse handler. A forced matplotlib draw and event flush from `PlotCanvas.refresh` [time_navigator.py:TimeBar.set_data] [plot_canvas.py:PlotCanvas.refresh]
- Global matplotlib state, file I/O, logging and dialogs: None.

## Verification

- Environment: the `gui` extra (PyQt6); without it these tests skip. See the test-environment table in [`../../README.md`](../../README.md#system-verification).
- Run from the repository root (needs the `gui` extra, PyQt6): `pytest tests/test_time_navigator.py`
- `PlotCanvas` is exercised indirectly by the tab tests: `pytest tests/test_distributions.py tests/test_timing.py tests/test_timeseries.py`
