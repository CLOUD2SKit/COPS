# cops/gui/tabs/timing.py
"""
Timing/Diodes Tab for COPS Browser

Displays inter-arrival time distribution and diode shadow histogram.
"""

from typing import Optional
import numpy as np

from PyQt6.QtWidgets import QWidget, QVBoxLayout

from ..widgets.plot_canvas import PlotCanvas
from ..data_manager import DataManager


class TimingTab(QWidget):
    """
    Tab showing timing diagnostics.
    
    Features:
    - Inter-arrival time histogram (log-x)
    - Diode shadow count histogram
    """
    
    def __init__(self, data_manager: DataManager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        
        self._data_manager = data_manager
        
        self._setup_ui()
        self._connect_signals()
        
    def _setup_ui(self):
        """Set up the UI components."""
        layout = QVBoxLayout(self)
        
        # Main plot canvas with 2 subplots
        self.canvas = PlotCanvas(self, width=10, height=8)
        layout.addWidget(self.canvas)
        
    def _connect_signals(self):
        """Connect data manager signals."""
        self._data_manager.data_loaded.connect(self._on_data_loaded)
        self._data_manager.time_changed.connect(self._on_time_changed)
        
    def _on_data_loaded(self, filename: str):
        """Handle data loaded."""
        self.update_plots()
        
    def _on_time_changed(self, idx: int):
        """Handle time changed."""
        self.update_plots()
        
    def update_plots(self):
        """Update timing plots."""
        if not self._data_manager.is_loaded:
            return
            
        self.canvas.clear()
        fig, (ax1, ax2) = self.canvas.create_subplots(2, 1)
        
        # Plot 1: Inter-arrival time
        self._plot_interarrival(ax1)
        
        # Plot 2: Diode histogram  
        self._plot_diode_hist(ax2)
        
        fig.tight_layout()
        self.canvas.refresh()
        
    def _plot_interarrival(self, ax):
        """Plot inter-arrival time distribution."""
        # Get inter-arrival bins
        int_bins = self._data_manager.get_variable('IntArrBinMid')
        
        # Get current time period spectrum
        int_all = self._data_manager.get_current_data('IntArrSpec_all')
        if int_all is None:
            int_all = self._data_manager.get_current_data('intspec_all')
            
        int_accepted = self._data_manager.get_current_data('IntArrSpec_good')
        if int_accepted is None:
            int_accepted = self._data_manager.get_current_data('intspec_accepted')
            
        # Get total spectrum for scaling
        int_total_all = self._data_manager.get_variable('IntArrSpec_all')
        if int_total_all is None:
            int_total_all = self._data_manager.get_variable('intspec_all')
            
        if int_bins is not None and int_all is not None:
            ax.set_xscale('log')
            
            # Plot all particles
            ax.plot(int_bins, int_all, 'b-', linewidth=1.5, label='All Particles')
            
            # Plot accepted
            if int_accepted is not None:
                ax.plot(int_bins, int_accepted, 'g-', linewidth=1.5, label='Accepted')
                
            # Plot scaled total
            if int_total_all is not None and not isinstance(int_total_all, float):
                # Check if it's 2D array (time, bins)
                if len(int_total_all.shape) > 1:
                    total_hist = np.sum(int_total_all, axis=0)
                    if np.max(total_hist) > 0:
                        scaled = total_hist / np.max(total_hist) * np.max(int_all) * 0.8
                        ax.plot(int_bins, scaled, 'r--', linewidth=1, label='Flight (scaled)')
                    
            ax.set_xlabel('Inter-arrival Time (s)')
            ax.set_ylabel('Count')
            ax.set_xlim([1e-7, 1.0])
            ax.legend()
            ax.set_title('Inter-arrival Time Distribution')
        else:
            # Fallback: Calculate from Level-1 particle times
            times = self._data_manager.get_particle_times(self._data_manager.current_time_idx)
            if len(times) > 1:
                # Calculate IAT
                iat = np.diff(np.sort(times))
                # Remove zero or negative intervals
                iat = iat[iat > 0]
                
                if len(iat) > 0:
                    ax.set_xscale('log')
                    
                    # Create log bins
                    bins = np.logspace(-7, 0, 50)
                    
                    period_hist, _, _ = ax.hist(
                        iat, bins=bins, color='blue', alpha=0.7,
                        label='All Particles (L1)'
                    )

                    flight_times = self._data_manager.get_particle_times()
                    if len(flight_times) > 1:
                        flight_iat = np.diff(np.sort(flight_times))
                        flight_iat = flight_iat[flight_iat > 0]
                        flight_hist, _ = np.histogram(flight_iat, bins=bins)
                        if np.max(flight_hist) > 0 and np.max(period_hist) > 0:
                            bin_centers = np.sqrt(bins[:-1] * bins[1:])
                            scaled = flight_hist / np.max(flight_hist) * np.max(period_hist) * 0.8
                            ax.plot(bin_centers, scaled, 'r--', linewidth=1,
                                    label='Flight (scaled)')
                    
                    ax.set_xlabel('Inter-arrival Time (s)')
                    ax.set_ylabel('Count')
                    ax.set_xlim([1e-7, 1.0])
                    ax.legend()
                    ax.set_title('Inter-arrival Time Distribution (Calc from L1)')
                    return

            ax.text(0.5, 0.5, 'No inter-arrival data available',
                   transform=ax.transAxes, ha='center', va='center')
                   
    def _plot_diode_hist(self, ax):
        """Plot diode shadow histogram."""
        # Get current time diode histogram
        dhist = self._data_manager.get_current_data('dhist')
        
        # Get total diode histogram for scaling
        dhist_total = self._data_manager.get_variable('dhist')
        
        if dhist is not None:
            n_diodes = len(dhist)
            diodes = np.arange(n_diodes)
            
            ax.bar(diodes, dhist, color='blue', alpha=0.7, label='This Period')
            
            # Plot scaled total
            if dhist_total is not None:
                total_hist = np.asarray(dhist_total)
                if total_hist.ndim > 1:
                    total_hist = np.sum(total_hist, axis=0)
                if total_hist.shape == np.asarray(dhist).shape and np.max(total_hist) > 0:
                    scaled = total_hist / np.max(total_hist) * np.max(dhist) * 0.8
                    ax.plot(diodes, scaled, 'r--', linewidth=2, label='Flight (scaled)')
                    
            ax.set_xlabel('Diode Number')
            ax.set_ylabel('Shadow Count')
            ax.legend(loc='lower right')
            ax.set_title('Diode Shadow Histogram')
        else:
            ax.text(0.5, 0.5, 'No diode histogram data available',
                   transform=ax.transAxes, ha='center', va='center')
