# cops.gui.tabs

## Overview

The tab pages of the COPS Browser main window. Each tab is a PyQt6 `QWidget`
that receives a shared `DataManager` (`cops/gui/data_manager.py`), subscribes to
its Qt signals, and redraws a matplotlib `PlotCanvas`
(`cops/gui/widgets/plot_canvas.py`) or a Qt tree/table. Tabs read Level-2
(time-binned) and Level-1 (per-particle) variables only through `DataManager`.
The exception is `PropertiesTab`, which walks the netCDF file itself with
`netCDF4`. `COPSBrowserWindow` in `cops/gui/main_window.py` builds and arranges
the tabs.

## Interface

- Package exports: `__all__ = ['DistributionsTab', 'ParticlesTab', 'TimingTab', 'TimeSeriesTab']`. `PropertiesTab` is not re-exported; import it from `cops.gui.tabs.properties` [__init__.py:__all__]
- `DistributionsTab(data_manager: DataManager, parent: Optional[QWidget] = None)`: a 2x2 grid with the PSD, MSD and shape-property canvases (`psd_canvas`, `msd_canvas`, `shape_canvas`) and a "Summary" group box. Its controls are Log-X, Log-Y (PSD), Log-Y (MSD), AutoRange, mass parameterization (`mass_combo`) and minimum size (`minsize_combo`) [distributions.py:DistributionsTab._setup_ui]
  - `update_plots()`: redraws all three canvases and the summary for `current_time_idx`. Without bin centers it draws "No Bin Data" and leaves the summary unchanged [distributions.py:DistributionsTab.update_plots]
- `ParticlesTab(data_manager: DataManager, parent: Optional[QWidget] = None)`: shows stitched Level-1 particle images in paged windows of rows. Optional coloring modes are given by `COLOR_MODES = ('Monochrome', 'Habit', 'Reject code', 'ML phase', 'ML category')`. It also has a stored ML family selector (`ml_family_combo`) and an "ML details" table (`ml_details_table`, 12 columns titled by `ML_DETAIL_HEADERS`) [particles.py:ParticlesTab._setup_ui] [particles.py:COLOR_MODES] [particles.py:ML_DETAIL_HEADERS]
  - `update_display()`: redraws the current window of particle rows and refills the details table [particles.py:ParticlesTab.update_display]
  - `display_stitched_rows(row_data: list, total_pages: int, total_particles: int)`: draws rows given as `(img_data, lengths, codes, record_ids)` tuples [particles.py:ParticlesTab.display_stitched_rows]
  - Other controls: `prev_btn`/`next_btn`, `dividers_cb`, `color_combo`, `count_spin` (particles per row, 10-500), `rows_spin` (1-10), `width_spin` with `auto_width_cb`, and `details_cb` [particles.py:ParticlesTab._setup_ui]
  - Module constants: `COLOR_VARIABLES`, `ML_FAMILIES = (("kNN", "knn"), ("RF", "rf"), ("HGB", "hgb"))`, `ML_PHASE_LABELS`/`ML_PHASE_COLORS`, `ML_CATEGORY_LABELS`/`ML_CATEGORY_COLORS`, `ML_STATUS_LABELS` (built from `cops.ml.schema.STATUS_MEANINGS`), `ML_DIAMETER_SOURCE_LABELS`, `HABIT_LABELS` (from `cops.constants.HABIT_LABELS` plus `'M'` and `'C'`), `HABIT_COLORS`, `REJECT_CODE_LABELS`/`REJECT_CODE_COLORS` and `UNKNOWN_COLOR = "#9E9E9E"` [particles.py:COLOR_VARIABLES] [particles.py:ML_FAMILIES] [particles.py:ML_STATUS_LABELS] [particles.py:HABIT_LABELS] [particles.py:REJECT_CODE_LABELS] [particles.py:UNKNOWN_COLOR]
- `TimingTab(data_manager: DataManager, parent: Optional[QWidget] = None)`: two subplots, an inter-arrival time histogram on a log x-axis and a diode shadow histogram [timing.py:TimingTab]
  - `update_plots()`: each plot can also overlay a whole-file "Flight (scaled)" curve [timing.py:TimingTab.update_plots] [timing.py:TimingTab._plot_interarrival] [timing.py:TimingTab._plot_diode_hist]
- `TimeSeriesTab(data_manager: DataManager, parent: Optional[QWidget] = None)`: two stacked subplots that share the x-axis. Their content is chosen from `PLOT_TYPES` (`'Total Concentration'`, `'WC'`, `'IWC'`, `'LWC'`, `'dBZ'`, `'Diameter'`, `'Particle Counts'`, `'Active Time'`, `'TAS'`, `'Color Concentration'`, `'Color Interarrival'`, `'Rejection Codes'`). `'Rejection Codes'` is a stub that always draws "Rejection codes not available". Other controls are `plot1_combo`, `plot2_combo`, the X-units (`xunits_combo`, `'Hours'`/`'Seconds'`), a "Reset Range" button and SpanSelectors `span1`/`span2` [timeseries.py:TimeSeriesTab.PLOT_TYPES] [timeseries.py:TimeSeriesTab._setup_ui] [timeseries.py:TimeSeriesTab._plot_series]
  - `update_plots()` [timeseries.py:TimeSeriesTab.update_plots]
- `PropertiesTab(data_manager)`: takes no `parent` argument. It shows a foldable tree of the file's dimensions, global attributes, variables and groups, plus a group selector combo (`group_combo`) [properties.py:PropertiesTab]
  - `update_info()`: rebuilds the tree from the file and keeps each node's expanded state [properties.py:PropertiesTab.update_info]
  - Class constants `ACTIVE_BG = QColor(30, 80, 160)` and `ACTIVE_FG = QColor(255, 255, 255)` [properties.py:PropertiesTab]
  - Other controls: `toggle_btn` (expand or collapse all), `info_label`, and a right-click "Set as Active Group" menu on group rows. `group_combo` lists only groups that hold variables [properties.py:PropertiesTab._setup_ui] [properties.py:PropertiesTab._show_context_menu] [properties.py:PropertiesTab._walk_groups]
- Subdirectories: None.

## Invariants

- Signal subscriptions. Distributions, Particles and Timing connect `data_loaded` and `time_changed`. TimeSeries also connects `time_range_changed`. Properties connects only `data_loaded` [distributions.py:DistributionsTab._connect_signals] [particles.py:ParticlesTab._connect_signals] [timing.py:TimingTab._connect_signals] [timeseries.py:TimeSeriesTab._connect_signals] [properties.py:PropertiesTab.__init__]
- `COPSBrowserWindow._on_tab_changed` calls `update_plots()` on the tab if it has one, otherwise `update_display()`. A tab with neither is not refreshed on a tab change, and nothing enforces this. `PropertiesTab` is such a tab: it has `update_info()` only [../main_window.py:COPSBrowserWindow._on_tab_changed]
- The redraw entry points return early when `not data_manager.is_loaded`. `ParticlesTab.update_display` first clears its canvas and details table, and `PropertiesTab.update_info` first clears its tree [distributions.py:DistributionsTab.update_plots] [particles.py:ParticlesTab.update_display] [timing.py:TimingTab.update_plots] [timeseries.py:TimeSeriesTab.update_plots] [properties.py:PropertiesTab.update_info]
- Tabs assume `DataManager.get_variable` / `get_current_data` already return canonical units (Nt in #/L, water contents in g/m³, diameters in µm) and apply no conversions of their own [distributions.py:DistributionsTab._update_summary] [timeseries.py:TimeSeriesTab._plot_series]
- Variable fallback order (the first non-None result is used):
  - PSD: `conc1d_good`, `conc1d`, `n_D`, `n_Deq`
  - MSD: `msd_good`, `msdnorm`, `msd`
  - Area ratio: `mean_area_ratio`, `meanar`
  - Aspect ratio: `mean_aspect_ratio_rectangle`/`mean_aspect_ratio_ellipse`, then `mean_aspect_ratio`
  - Summary: `Nt`, then `conc`; `count_accepted`, then `n_accepted`; `count_rejected`, then `n_rejected`

  COPS Level-2 writes `n_D`, `n_Deq`, `mass`, `mean_area_ratio` and the rectangle and ellipse aspect ratios. `conc1d_good` and `conc1d` reach `n_D`, and `msd` reaches `mass`, through `get_variable` aliases. The remaining names exist only for files from other sources

  [distributions.py:DistributionsTab.update_plots] [distributions.py:DistributionsTab._plot_shape]
- Timing fallbacks. The bins come from `IntArrBinMid`. The spectra are `IntArrSpec_all`→`intspec_all` and `IntArrSpec_good`→`intspec_accepted`. If the bins or the spectrum are missing, the tab computes inter-arrival times from `get_particle_times(...)` (positive `np.diff` of sorted times) with `np.logspace(-7, 0, 50)` bins. COPS does not write those bin or spectrum variables, so COPS output always takes this fallback, and the TimeSeries `'Color Interarrival'` plot, which reads `IntArrBinMid` with `IntArrSpec_good` then `intspec_all`, draws no contour. The diode histogram reads `dhist` [timing.py:TimingTab._plot_interarrival] [timing.py:TimingTab._plot_diode_hist] [timeseries.py:TimeSeriesTab._plot_series]
- ML variable names in Level-1 are fixed:
  - Shared across families: `D_s`, `D_selected`, `D_selected_source`
  - Per family: `D_s_{family}`, `ml_status_{family}`, `ml_phase_{family}`, `ml_source_class_{family}`, `ml_class_status_{family}`, `ml_p_drops_{family}`, `ml_p_columns_{family}`, `ml_p_ice_{family}`

  `{family}` is one of `knn`, `rf`, `hgb`. A family is offered only if `data_manager.particle_variable_names` contains at least one of its family-specific names [particles.py:ParticlesTab._ml_variable_names] [particles.py:ParticlesTab._refresh_ml_families]
- An ML status counts as success only when it is a finite numeric `0`. ML sizes, phases, categories and scores are shown or used for coloring only when their status succeeds; otherwise they are displayed as Unknown/'—'/'Unavailable' [particles.py:ParticlesTab._status_is_success] [particles.py:ParticlesTab._get_ml_color_codes] [particles.py:ParticlesTab._build_detail_rows]
- Habit and reject codes are normalized to display strings, normally one character. Bytes are decoded as ASCII, integer `0` becomes `'0'`, ints in 32..126 go through `chr()`, other ints become decimal strings, other strings are not truncated, and a missing, masked or NaN value becomes `'?'`. Only image pixels equal to 0 are tinted, and unknown codes use `UNKNOWN_COLOR` [particles.py:ParticlesTab._normalize_particle_code] [particles.py:ParticlesTab._colorize_particle_image]
- Particle paging uses `particles_per_page = _images_per_panel * _rows_per_window`. `_current_panel` is clamped to `total_pages - 1`. Row `r` is fetched as page `_current_panel * _rows_per_window + r` with `page_size = _images_per_panel`. Record IDs are shown 1-based [particles.py:ParticlesTab.update_display] [particles.py:ParticlesTab._build_detail_rows]
- When TimeSeriesTab maps a span selection to indices, it uses `np.searchsorted` on the currently plotted slice and calls `set_time_range(start + idx_min, start + idx_max)`. Its end index is exclusive, matching `DataManager.time_range` [timeseries.py:TimeSeriesTab._on_span_select]
- The `'Hours'` x-unit plots UTC clock time (Matplotlib dates from `data_manager.time_start_date`), not elapsed hours. Without a valid start date it falls back to `seconds / 86400` [timeseries.py:TimeSeriesTab._time_to_matplotlib_days]
- `PropertiesTab` must capture `str(data_manager.filepath)` before it reloads, because `load_file` calls `close()`, which resets `_filepath` [properties.py:PropertiesTab._set_active_group]
- `DistributionsTab._mass_params` / `_current_mass_param` are only used to trigger a redraw. No calculation in this file uses them [distributions.py:DistributionsTab.__init__] [distributions.py:DistributionsTab._on_mass_param_changed]
- `minsize_combo` does not filter data. It only overdraws a heavier PSD line above the cutoff; the full spectrum stays drawn, and the MSD and summary are unaffected [distributions.py:DistributionsTab._plot_psd] [distributions.py:DistributionsTab._plot_msd]

## Side Effects

- DataManager mutation. `TimeSeriesTab` calls `set_time_range(...)` on a span selection and `reset_time_range()` from "Reset Range" [timeseries.py:TimeSeriesTab._on_span_select] [timeseries.py:TimeSeriesTab._on_reset_range]
- DataManager reload. "Set active group" runs `QTimer.singleShot(10, lambda: data_manager.load_file(fp, group=group_path))`, which re-emits `data_loaded` to every subscriber [properties.py:PropertiesTab._set_active_group]
- File I/O, read only. `PropertiesTab` opens the file with `netCDF4.Dataset(str(filepath), 'r')` in `_scan_groups` and again in `update_info`. `_scan_groups` silently swallows every exception, so a failed scan leaves the group list incomplete [properties.py:PropertiesTab._scan_groups] [properties.py:PropertiesTab.update_info]
- Logging and stderr. `TimeSeriesTab` logs a warning on an invalid `start_date`. `PropertiesTab` logs at debug level on attribute errors and calls `traceback.print_exc()` on tree errors [timeseries.py:TimeSeriesTab._time_to_matplotlib_days] [properties.py:PropertiesTab.update_info]
- Matplotlib redraws only (`canvas.clear()` / `fig.clf()` / `refresh()`). Distributions, Particles and Timing do not change DataManager state and do no I/O [distributions.py:DistributionsTab.update_plots] [particles.py:ParticlesTab.display_stitched_rows] [timing.py:TimingTab.update_plots]

## Verification

- Environment: the `gui` extra (PyQt6); without it these tests skip. See the test-environment table in [`../../README.md`](../../README.md#system-verification).
- Run from the repository root (needs the `gui` extra, PyQt6): `pytest tests/test_distributions.py tests/test_particles.py tests/test_particle_ml.py tests/test_timeseries.py tests/test_timing.py`
- `PropertiesTab` has no dedicated test module.
