# cops.gui

## Overview

The COPS Browser is a PyQt6 desktop viewer for COPS netCDF output. You start it
with `cops-browser [filepath]`, the console script that `pyproject.toml` maps to
`cops.gui.main:main`. A single `DataManager` holds the open xarray datasets: the
time-binned Level-2 group plus the sibling Level-1 (per-particle) and core
(image) groups. It also holds the current time index and the selected time
range, and it announces changes through Qt signals. `COPSBrowserWindow` connects
`DataManager` to the tab pages in [`./tabs`](./tabs/README.md) and the time
navigator in [`./widgets`](./widgets/README.md). Tabs and widgets read data
through `DataManager` and drive navigation by changing its time state.

## Interface

- Package exports: `__all__ = ['COPSBrowserWindow', 'COPSBrowserApp']` [__init__.py:__all__]
- `main() -> int`: takes one optional positional argument, `filepath` (`nargs='?'`). It runs `COPSBrowserApp(sys.argv, filepath=...)` and returns `app.exec()` [main.py:main]
- `COPSBrowserApp(argv, filepath: Optional[str] = None)`: a `QApplication` that creates and shows `main_window = COPSBrowserWindow(filepath)` [main_window.py:COPSBrowserApp.__init__]
- `COPSBrowserWindow(filepath: Optional[str] = None)`: a `QMainWindow` that owns `data_manager = DataManager(self)`, a `tabs` QTabWidget, `time_nav` (TimeNavigator), `load_btn`, `dpi_spin` and `save_btn`. It loads `filepath` when one is given [main_window.py:COPSBrowserWindow.__init__] [main_window.py:COPSBrowserWindow._setup_ui]
  - `closeEvent(event)`: calls `data_manager.close()` [main_window.py:COPSBrowserWindow.closeEvent]
- `DataManager(parent=None)` (`QObject`) [data_manager.py:DataManager]
  - Signals: `data_loaded = pyqtSignal(str)` (filename), `time_changed = pyqtSignal(int)` and `time_range_changed = pyqtSignal(int, int)` [data_manager.py:DataManager]
  - Properties:
    - File and group: `is_loaded`, `filepath -> Optional[Path]`, `filename -> str`, `group_name`, `ds` (Level-2 only)
    - Time: `time_start_date`, `time -> Optional[np.ndarray]`, `time_dim`, `n_times`, `current_time_idx` (read/write), `time_range -> (start, end)`
    - Particles: `particle_variable_names -> tuple[str, ...]`

    [data_manager.py:DataManager]
  - `load_file(filepath: str, group: Optional[str] = None) -> bool`, `close()` [data_manager.py:DataManager.load_file] [data_manager.py:DataManager.close]
  - `set_time_range(start_idx: int, end_idx: int)`, `reset_time_range()` [data_manager.py:DataManager.set_time_range] [data_manager.py:DataManager.reset_time_range]
  - Time-binned data: `get_variable(name, time_idx=None)`, `get_current_data(name)`, `get_time_range_data(name)`, `get_bin_centers()`, `get_bin_edges()` [data_manager.py:DataManager.get_variable] [data_manager.py:DataManager.get_time_range_data] [data_manager.py:DataManager.get_bin_centers]
  - Particle data:
    - `get_particle_indices_for_time(time_idx) -> (first, count)`: a summary only. Matched rows can be non-contiguous, so `first:first+count` is not a safe slice; use `get_particle_row_indices` for the actual rows
    - `get_particle_row_indices(time_idx, page=0, page_size=None)`
    - `get_particle_variable(name, time_idx, page=0, page_size=None)`
    - `get_particle_images(time_idx, page=0, page_size=20)`
    - `get_stitched_particle_image(time_idx, page=0, page_size=50) -> (image, lengths)`
    - `get_particle_times(time_idx=None)`

    [data_manager.py:DataManager.get_particle_indices_for_time] [data_manager.py:DataManager.get_particle_row_indices] [data_manager.py:DataManager.get_particle_variable] [data_manager.py:DataManager.get_stitched_particle_image] [data_manager.py:DataManager.get_particle_times]
- Subdirectories:
  - [tabs](./tabs/README.md): `DistributionsTab`, `ParticlesTab`, `TimingTab`, `TimeSeriesTab` and `PropertiesTab`. Each tab is a page that redraws on DataManager signals.
  - [widgets](./widgets/README.md): `PlotCanvas`/`PlotWidget` (matplotlib embedding) and `TimeBar`/`TimeNavigator` (time navigation strip).

## Invariants

- `current_time_idx` setter: does nothing when `time is None`. Otherwise it clamps to `[0, n_times-1]` and emits `time_changed` only when the value actually changes [data_manager.py:DataManager.current_time_idx]
- `set_time_range`: clamps `start` to `[0, n_times-1]` and `end` to `[start+1, n_times]`. The end index is exclusive. It emits `time_range_changed` only on a change. `reset_time_range()` is `set_time_range(0, n_times)` [data_manager.py:DataManager.set_time_range] [data_manager.py:DataManager.reset_time_range]
- `load_file` always calls `close()` first, so a failed load still unloads the previous file and resets `filepath`. On success it sets index 0 and the full range directly, without emitting `time_changed` or `time_range_changed`, and then emits `data_loaded(filename)`. On failure it logs, returns `False`, and emits nothing [data_manager.py:DataManager.load_file]
- Group auto-detection when `group` is None:
  1. The first top-level group with a `level2` or `level-2` subgroup.
  2. Otherwise one with `level1`, `level-1`, `L1`, `level-1b` or `core`.
  3. Otherwise the root group.

  A dataset with a `time`, `time_sec` or `segment` dimension, or a 1-D coordinate of that name, counts as Level-2, and the sibling `{parent}/level-1` and `{parent}/core` groups are then loaded too. Otherwise a dataset with a particle-like dimension or core image variables counts as Level-1/core, and its diode count comes from the `diode` dimension or a `pixels` variable, silently defaulting to 128. Anything else is treated as Level-2 [data_manager.py:DataManager.load_file] [data_manager.py:DataManager._load_auxiliary_data]
- `get_variable` returns canonical display units: Nt in #/L, size distributions in #/m³/µm, MSD in g/m³/µm, water contents in g/m³. The steps are:
  1. Alias lookup, Level-2 only (for example `Nt` falls back to `conc`/`conc_total`/`nt`).
  2. Scaling by the variable's `units` attribute in `_to_canonical`. Only concentrations, spectra, mass distributions and water contents are converted; any other variable, including a stored diameter, passes through in its file units.
  3. Derived values from a spectrum when the variable is absent: `Nt`, `MeanD`, `MVD`, `MMD`, `WC`, `dBZ`, plus `dhist` from Level-1 `ParticleDiodeStats`. When neither `WC` nor an alias such as `TWC` exists, `WC` integrates `mass` over the bin widths and uses Brown-Francis only if that is not possible.

  Diameters: `MeanD`, `MVD` and `MMD` derived from the spectrum are in µm. When the file stores a variable with one of those names, it is returned unconverted, so a value stored in mm comes back in mm; such variables must already be in µm to display correctly.

  `get_time_range_data` returns raw values with no aliases or conversion [data_manager.py:DataManager.get_variable] [data_manager.py:DataManager._to_canonical] [data_manager.py:DataManager.get_time_range_data]
- Bin centers and edges are returned in µm. Variables whose name contains `mm`, or whose units are `mm` or start with `milli`, are multiplied by 1000; a name containing `um` or a recognized micrometre unit passes through. In every other case, including missing or unrecognized units such as `µm`, values whose max is below 50 are assumed to be mm [data_manager.py:DataManager._bin_var_to_um]
- Particle-to-time mapping: time bin `i` covers `[time[i], time[i+1])`, and the last bin is 1 s wide. Particles are matched on Level-1 `time_sec` (or `image_sec`) and returned in file order, which may be non-contiguous. Paging uses the slice `[page*page_size, page*page_size+page_size)` [data_manager.py:DataManager._get_particle_indices_for_time] [data_manager.py:DataManager.get_particle_row_indices]
- If the loaded dataset is not Level-2, because the file has no Level-2 group or another group was activated, `time` becomes a synthetic 1 Hz grid built from the Level-1 `time_sec`/`image_sec` [data_manager.py:DataManager.time]
- Tab order and titles: "File Properties", "Particles", "Timing/Diodes", "Distributions", "Time Series". On a tab change the window calls the tab's `update_plots()`, or `update_display()` if it has no `update_plots()`. `PropertiesTab` has neither, so a tab change does not refresh it [main_window.py:COPSBrowserWindow._setup_ui] [main_window.py:COPSBrowserWindow._on_tab_changed]
- Menus: "Load..." (Ctrl+O), "Invert Colors", "Quit" (Ctrl+Q) and Help > "About" [main_window.py:COPSBrowserWindow._setup_menu]
- Child packages rely on `DataManager` internals. `TimeNavigator` reads the private `_ds_level1`, and `PropertiesTab` reloads through `load_file(fp, group=...)` [widgets/time_navigator.py:TimeNavigator._update_bar_data] [tabs/properties.py:PropertiesTab._set_active_group]

## Side Effects

- File I/O, read only:
  - `netCDF4.Dataset(filepath, 'r')` is opened and closed again to detect the group [data_manager.py:DataManager.load_file]
  - `xr.open_dataset(..., decode_times=False)` opens the Level-2, Level-1 and core groups, which stay open until `close()` [data_manager.py:DataManager.load_file] [data_manager.py:DataManager.close]
  - When a Level-1 or core dataset has neither a `diode` dimension nor a `pixels` variable, its parent group is opened briefly to read `pixels` [data_manager.py:DataManager.load_file]
- In-memory dataset mutation, never written back to the file: `_ds_level1['pixels']` / `_ds_header['pixels']` are set from the diode count [data_manager.py:DataManager.load_file] [data_manager.py:DataManager._load_auxiliary_data] [data_manager.py:DataManager.get_stitched_particle_image]
- Signals:
  - `data_loaded` [data_manager.py:DataManager.load_file]
  - `time_changed` [data_manager.py:DataManager.current_time_idx]
  - `time_range_changed` [data_manager.py:DataManager.set_time_range]
- File writes: "Save Image" writes one figure from the current tab with `savefig(path, dpi=dpi_spin.value(), bbox_inches='tight')` as PNG or PDF. On Distributions that is `psd_canvas` only, not the MSD or shape figures, and on other tabs it is `canvas`. File Properties has no canvas and shows "No plot to export" [main_window.py:COPSBrowserWindow._export_image]
- Global matplotlib state: "Invert Colors" calls `plt.style.use('dark_background' | 'default')` and changes the Qt stylesheet [main_window.py:COPSBrowserWindow._apply_theme]
- Dialogs: `QFileDialog` for open and save, and `QMessageBox` for load and export errors, export completion and About [main_window.py:COPSBrowserWindow._on_load] [main_window.py:COPSBrowserWindow._load_file] [main_window.py:COPSBrowserWindow._export_image]
- Window state: a successful load sets the window title, and the status bar shows "Ready" or "No file loaded", updated on `data_loaded` and `time_changed` [main_window.py:COPSBrowserWindow._load_file] [main_window.py:COPSBrowserWindow._update_status_bar]
- Logging: exceptions while loading files or extracting images, and warnings when the icon fails to load (`cops/cops_logo.png`) [data_manager.py:DataManager.load_file] [data_manager.py:DataManager.get_particle_images] [main_window.py:COPSBrowserWindow.__init__]
- Child packages: `TimeNavigator` and `TimeSeriesTab` change `current_time_idx` / `time_range`, and `PropertiesTab` triggers `load_file` (see [tabs](./tabs/README.md) and [widgets](./widgets/README.md)).

## Verification

- Environment: the `gui` extra (PyQt6); without it these tests skip. See the test-environment table in [`../README.md`](../README.md#system-verification); use `QT_QPA_PLATFORM=offscreen` without a display.
- Run from the repository root (needs the `gui` extra, PyQt6): `pytest tests/test_data_manager.py tests/test_distributions.py tests/test_particles.py tests/test_particle_ml.py tests/test_timeseries.py tests/test_timing.py tests/test_time_navigator.py`
- `main_window.py` and `main.py` have no dedicated test module.
