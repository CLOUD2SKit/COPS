# cops/gui/tabs/timeseries.py
"""
Time Series Tab for COPS Browser

Displays time series plots of bulk properties with configurable plot types
and time range selection.
"""

from datetime import datetime, timezone
import logging
from typing import Optional, List
import numpy as np
import matplotlib.dates as mdates

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QPushButton
)
from PyQt6.QtCore import Qt
from matplotlib.widgets import SpanSelector

from ..widgets.plot_canvas import PlotCanvas
from ..data_manager import DataManager


logger = logging.getLogger(__name__)


class TimeSeriesTab(QWidget):
    """
    Tab showing time series of bulk properties.
    
    Features:
    - Dual configurable time series plots
    - Dropdown selectors for plot type
    - Mouse drag for time range selection
    """
    
    # Available plot types
    PLOT_TYPES = [
        'Total Concentration',
        'WC',
        'IWC',
        'LWC', 
        'dBZ',
        'Diameter',
        'Particle Counts',
        'Active Time',
        'TAS',
        'Color Concentration',
        'Color Interarrival',
        'Rejection Codes',
    ]
    
    def __init__(self, data_manager: DataManager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        
        self._data_manager = data_manager
        self._plot_type1 = 'Total Concentration'
        self._plot_type2 = 'WC'
        self._x_units_hours = True
        self._plot_type1 = 'Total Concentration'
        self._plot_type2 = 'WC'
        self._x_units_hours = True
        self.span1 = None  # SpanSelector for top plot
        self.span2 = None  # SpanSelector for bottom plot
        
        self._setup_ui()
        self._connect_signals()
        
    def _setup_ui(self):
        """Set up the UI components."""
        layout = QVBoxLayout(self)
        
        # Plot area
        self.canvas = PlotCanvas(self, width=10, height=7)
        layout.addWidget(self.canvas, stretch=1)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Plot 1 selector
        control_layout.addWidget(QLabel("Plot 1:"))
        self.plot1_combo = QComboBox()
        self.plot1_combo.addItems(self.PLOT_TYPES)
        self.plot1_combo.setCurrentText(self._plot_type1)
        self.plot1_combo.currentTextChanged.connect(self._on_plot1_changed)
        control_layout.addWidget(self.plot1_combo)
        
        # Plot 2 selector
        control_layout.addWidget(QLabel("Plot 2:"))
        self.plot2_combo = QComboBox()
        self.plot2_combo.addItems(self.PLOT_TYPES)
        self.plot2_combo.setCurrentIndex(1)  # IWC
        self.plot2_combo.currentTextChanged.connect(self._on_plot2_changed)
        control_layout.addWidget(self.plot2_combo)
        
        # X-axis units
        control_layout.addWidget(QLabel("X-units:"))
        self.xunits_combo = QComboBox()
        self.xunits_combo.addItems(['Hours', 'Seconds'])
        self.xunits_combo.currentTextChanged.connect(self._on_xunits_changed)
        control_layout.addWidget(self.xunits_combo)
        
        # Reset range button
        self.reset_btn = QPushButton("Reset Range")
        self.reset_btn.clicked.connect(self._on_reset_range)
        control_layout.addWidget(self.reset_btn)
        
        control_layout.addStretch()
        
        layout.addLayout(control_layout)
        
    def _connect_signals(self):
        """Connect data manager signals."""
        self._data_manager.data_loaded.connect(self._on_data_loaded)
        self._data_manager.time_changed.connect(self._on_time_changed)
        self._data_manager.time_range_changed.connect(self._on_range_changed)
        
    def _on_data_loaded(self, filename: str):
        """Handle data loaded."""
        self.update_plots()
        
    def _on_time_changed(self, idx: int):
        """Handle time changed - update current position marker."""
        self.update_plots()
        
    def _on_range_changed(self, start: int, end: int):
        """Handle time range changed."""
        self.update_plots()
        
    def _on_plot1_changed(self, plot_type: str):
        self._plot_type1 = plot_type
        self.update_plots()
        
    def _on_plot2_changed(self, plot_type: str):
        self._plot_type2 = plot_type
        self.update_plots()
        
    def _on_xunits_changed(self, units: str):
        self._x_units_hours = (units == 'Hours')
        self.update_plots()
        
    def _on_reset_range(self):
        """Reset time range to full extent."""
        self._data_manager.reset_time_range()

    def _time_to_matplotlib_days(self, time_seconds: np.ndarray) -> np.ndarray:
        """Convert seconds since the file start date to Matplotlib UTC days."""
        start_date = self._data_manager.time_start_date
        if start_date is None:
            return np.asarray(time_seconds) / 86400.0

        start_date = start_date.strip()
        if start_date.endswith(' UTC'):
            start_date = start_date[:-4] + '+00:00'
        try:
            origin = datetime.fromisoformat(start_date)
        except ValueError:
            logger.warning(
                "Invalid start_date metadata %r; plotting relative seconds instead.",
                start_date,
            )
            return np.asarray(time_seconds) / 86400.0
        if origin.tzinfo is None:
            origin = origin.replace(tzinfo=timezone.utc)
        return mdates.date2num(origin) + np.asarray(time_seconds) / 86400.0
        
    def update_plots(self):
        """Update time series plots."""
        if not self._data_manager.is_loaded:
            return
            
        self.canvas.clear()
        fig, (ax1, ax2) = self.canvas.create_subplots(2, 1, sharex=True)
        
        # Get time array for current range
        start, end = self._data_manager.time_range
        time = self._data_manager.time
        
        if time is None:
            return
            
        t = time[start:end].copy()
        
        # Convert to hours if needed
        if self._x_units_hours:
            t = self._time_to_matplotlib_days(t)
            ax2.set_xlabel('Time (UTC)')
        else:
            ax2.set_xlabel('Time (s)')
            
        # Current time marker
        current_idx = self._data_manager.current_time_idx
        if start <= current_idx < end:
            t_current = t[current_idx - start]
        else:
            t_current = None
            
        # Plot each series
        self._plot_series(ax1, t, self._plot_type1, start, end, t_current)
        self._plot_series(ax2, t, self._plot_type2, start, end, t_current)
        
        # Add span selectors for time range (both plots)
        # Use persistent references to prevent garbage collection
        
        # Span for top plot
        self.span1 = SpanSelector(
            ax1, self._on_span_select, 'horizontal', useblit=True,
            props=dict(alpha=0.2, facecolor='blue'),
            interactive=False, drag_from_anywhere=True
        )
        
        # Span for bottom plot
        self.span2 = SpanSelector(
            ax2, self._on_span_select, 'horizontal', useblit=True,
            props=dict(alpha=0.2, facecolor='blue'),
            interactive=False, drag_from_anywhere=True
        )
        
        fig.tight_layout()
        self.canvas.refresh()
        
    def _on_span_select(self, xmin, xmax):
        """Handle span selection."""
        if xmin >= xmax:
            return
            
        # Convert x units back to indices
        start, end = self._data_manager.time_range
        time = self._data_manager.time
        if time is None:
            return
            
        t_subset = time[start:end]
        
        # Handle unit conversion
        if self._x_units_hours:
            t_plot = self._time_to_matplotlib_days(t_subset)
        else:
            t_plot = t_subset
            
        # Find indices within the SUBSET
        idx_min = np.searchsorted(t_plot, xmin)
        idx_max = np.searchsorted(t_plot, xmax)
        
        # Convert to global indices
        global_start = start + idx_min
        global_end = start + idx_max
        
        # Validate
        if global_end > global_start:
             self._data_manager.set_time_range(global_start, global_end)
        
    def _plot_series(self, ax, t: np.ndarray, plot_type: str, 
                     start: int, end: int, t_current: Optional[float]):
        """Plot a single time series."""
        
        # Get data based on plot type
        if plot_type == 'Total Concentration':
            data = self._data_manager.get_variable('Nt')  # already in #/L
            if data is not None:
                data = data[start:end]
            ax.set_ylabel('Nt (#/L)')
            
        elif plot_type == 'WC':
            data = self._data_manager.get_variable('WC')
            if data is not None:
                data = data[start:end]
            ax.set_ylabel('WC (g/m³)')

        elif plot_type == 'IWC':
            data = self._data_manager.get_variable('IWC')
            if data is not None:
                data = data[start:end]
            ax.set_ylabel('IWC (g/m³)')
            
        elif plot_type == 'LWC':
            data = self._data_manager.get_variable('LWC')
            if data is not None:
                data = data[start:end]
            ax.set_ylabel('LWC (g/m³)')
            
        elif plot_type == 'dBZ':
            data = self._data_manager.get_variable('dBZ')
            if data is not None:
                data = data[start:end]
            ax.set_ylabel('dBZ')
            
        elif plot_type == 'Diameter':
            # Plot multiple diameter metrics
            mnd = self._data_manager.get_variable('MeanD')
            mmd = self._data_manager.get_variable('MMD')
            mvd = self._data_manager.get_variable('MVD')
            
            # MeanD/MMD/MVD are already in µm
            if mnd is not None:
                ax.plot(t, mnd[start:end], 'b-', label='Mean')
            if mmd is not None:
                ax.plot(t, mmd[start:end], 'g-', label='MMD')
            if mvd is not None:
                ax.plot(t, mvd[start:end], 'r-', label='MVD')
            ax.set_ylabel('Diameter (μm)')
            ax.set_yscale('log')
            ax.legend()
            data = None  # Already plotted
            
        elif plot_type == 'Particle Counts':
            accepted = self._data_manager.get_variable('count_accepted')
            rejected = self._data_manager.get_variable('count_rejected')
            
            if accepted is not None:
                ax.plot(t, accepted[start:end], 'g-', label='Accepted')
            if rejected is not None:
                ax.plot(t, rejected[start:end], 'r-', label='Rejected')
            ax.set_ylabel('Count')
            ax.legend()
            data = None
            
        elif plot_type == 'TAS':
            data = self._data_manager.get_variable('tas')
            if data is not None:
                data = data[start:end]
            ax.set_ylabel('TAS (m/s)')
            
        elif plot_type == 'Active Time':
            data = self._data_manager.get_variable('activetime')
            if data is not None:
                data = data[start:end]
            ax.set_ylabel('Active Time (s)')
            
        elif plot_type == 'Color Concentration':
            # 2D contour plot
            conc = self._data_manager.get_variable('conc1d_good')
            if conc is None:
                conc = self._data_manager.get_variable('conc1d')
            bins = self._data_manager.get_bin_centers()
            
            if conc is not None and bins is not None:
                conc_slice = conc[start:end, :]
                log_conc = np.log10(np.maximum(conc_slice, 1))
                # Ensure we have enough data points for contourf (needs at least 2x2)
                if log_conc.shape[0] > 1 and log_conc.shape[1] > 1:
                    ax.contourf(t, bins, log_conc.T, levels=20, cmap='viridis')
                    ax.set_ylabel('Diameter (μm)')
                    ax.set_yscale('log')
                else:
                    ax.text(0.5, 0.5, 'Insufficient data for contour plot', 
                           transform=ax.transAxes, ha='center', va='center')
            data = None
            
        elif plot_type == 'Color Interarrival':
            # 2D interarrival plot
            intspec = self._data_manager.get_variable('IntArrSpec_good')
            if intspec is None:
                intspec = self._data_manager.get_variable('intspec_all')
            int_bins = self._data_manager.get_variable('IntArrBinMid')
            
            if intspec is not None and int_bins is not None:
                 # Ensure shape
                 int_slice = intspec[start:end, :]
                 if int_slice.shape[0] > 1 and int_slice.shape[1] > 1:
                    ax.contourf(t, int_bins, int_slice.T, levels=20, cmap='viridis')
                    ax.set_ylabel('Interarrival (s)')
                    ax.set_yscale('log')
                 else:
                    ax.text(0.5, 0.5, 'Insufficient data for contour plot',
                           transform=ax.transAxes, ha='center', va='center')
            data = None
            
        elif plot_type == 'Rejection Codes':
            # Plot rejection breakdown
            data = None
            # Would need rejection code breakdown from Level-1 data
            ax.text(0.5, 0.5, 'Rejection codes not available', 
                   transform=ax.transAxes, ha='center', va='center')
            
        else:
            data = None
            
        # Plot the data if we have it
        if data is not None:
            ax.plot(t, data, 'b-', linewidth=1)
            
        # Add current time marker
        if t_current is not None:
            ax.axvline(t_current, color='red', linestyle='--', alpha=0.7)
            
        # Format x-axis for time
        if self._x_units_hours:
            ax.xaxis.set_major_formatter(
                mdates.DateFormatter('%H:%M', tz=timezone.utc)
            )
