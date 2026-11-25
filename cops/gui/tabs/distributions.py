# cops/gui/tabs/distributions.py
"""
Distributions Tab for COPS Browser

Displays particle size distribution (PSD), mass size distribution (MSD),
and shape properties with numeric summary.
"""

from typing import Optional
import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox, 
    QComboBox, QGroupBox, QGridLayout
)
from PyQt6.QtCore import Qt

from ..widgets.plot_canvas import PlotCanvas
from ..data_manager import DataManager


class DistributionsTab(QWidget):
    """
    Tab showing size distributions and particle properties.
    
    Layout:
    - Top: PSD (left), MSD (right)
    - Bottom: Shape properties (left), Numeric summary (right)
    - Controls: Log scale, mass param, min size
    """
    
    def __init__(self, data_manager: DataManager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        
        self._data_manager = data_manager
        
        # Plot options
        self._log_x = True
        self._log_y_psd = True
        self._log_y_msd = False
        self._auto_range = False
        self._min_size = 0  # microns
        
        # Mass parameters (a * D^b)
        self._mass_params = {
            'Brown/Francis': (0.00294, 1.9),
            'Heymsfield 2010': (0.00528, 2.1),
            'Water': (np.pi/6, 3.0),
            'CRYSTAL': (0.0061, 2.05),
        }
        self._current_mass_param = 'Brown/Francis'
        
        self._setup_ui()
        self._connect_signals()
        
    def _setup_ui(self):
        """Set up the UI components."""
        layout = QVBoxLayout(self)
        
        # Main plot area (2x2 grid)
        plot_layout = QGridLayout()
        
        # PSD plot (top-left)
        self.psd_canvas = PlotCanvas(self, width=5, height=4)
        plot_layout.addWidget(self.psd_canvas, 0, 0)
        
        # MSD plot (top-right)
        self.msd_canvas = PlotCanvas(self, width=5, height=4)
        plot_layout.addWidget(self.msd_canvas, 0, 1)
        
        # Shape properties (bottom-left)
        self.shape_canvas = PlotCanvas(self, width=5, height=3)
        plot_layout.addWidget(self.shape_canvas, 1, 0)
        
        # Numeric summary (bottom-right)
        self.summary_group = self._create_summary_panel()
        plot_layout.addWidget(self.summary_group, 1, 1)
        
        layout.addLayout(plot_layout, stretch=1)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Log scale options
        self.log_x_cb = QCheckBox("Log-X")
        self.log_x_cb.setChecked(self._log_x)
        self.log_x_cb.toggled.connect(self._on_log_x_changed)
        control_layout.addWidget(self.log_x_cb)
        
        self.log_y_psd_cb = QCheckBox("Log-Y(PSD)")
        self.log_y_psd_cb.setChecked(self._log_y_psd)
        self.log_y_psd_cb.toggled.connect(self._on_log_y_psd_changed)
        control_layout.addWidget(self.log_y_psd_cb)
        
        self.log_y_msd_cb = QCheckBox("Log-Y(MSD)")
        self.log_y_msd_cb.setChecked(self._log_y_msd)
        self.log_y_msd_cb.toggled.connect(self._on_log_y_msd_changed)
        control_layout.addWidget(self.log_y_msd_cb)
        
        self.auto_range_cb = QCheckBox("AutoRange")
        self.auto_range_cb.setChecked(self._auto_range)
        self.auto_range_cb.toggled.connect(self._on_auto_range_changed)
        control_layout.addWidget(self.auto_range_cb)
        
        control_layout.addStretch()
        
        # Mass parameter selector
        control_layout.addWidget(QLabel("MassParam:"))
        self.mass_combo = QComboBox()
        self.mass_combo.addItems(list(self._mass_params.keys()))
        self.mass_combo.currentTextChanged.connect(self._on_mass_param_changed)
        control_layout.addWidget(self.mass_combo)
        
        # Min size selector
        control_layout.addWidget(QLabel("MinSize:"))
        self.minsize_combo = QComboBox()
        self.minsize_combo.addItems(['None', '50', '100', '200', '500', '1000'])
        self.minsize_combo.currentTextChanged.connect(self._on_min_size_changed)
        control_layout.addWidget(self.minsize_combo)
        
        layout.addLayout(control_layout)
        
    def _create_summary_panel(self) -> QGroupBox:
        """Create the numeric summary panel."""
        group = QGroupBox("Summary")
        layout = QGridLayout(group)
        
        # Labels for values
        self._summary_labels = {}
        
        params = [
            ('Nt', '#/L'),
            ('WC', 'g/m³'),
            ('IWC', 'g/m³'),
            ('LWC', 'g/m³'),
            ('dBZ', ''),
            ('MeanD', 'μm'),
            ('MMD', 'μm'),
            ('MVD', 'μm'),
            ('Accepted', ''),
            ('Rejected', ''),
        ]
        
        for i, (name, unit) in enumerate(params):
            row = i % 5
            col = (i // 5) * 2
            
            label = QLabel(f"{name}:")
            if name == 'MVD':
                label.setToolTip('Volume-weighted mean diameter Dvm (m4/m3), an approximation of the median volume diameter')
            layout.addWidget(label, row, col)
            
            value_label = QLabel("--")
            value_label.setAlignment(Qt.AlignmentFlag.AlignRight)
            self._summary_labels[name] = value_label
            
            if unit:
                layout.addWidget(value_label, row, col + 1)
            else:
                layout.addWidget(value_label, row, col + 1)
                
        return group
        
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
        
    def _on_log_x_changed(self, checked: bool):
        self._log_x = checked
        self.update_plots()
        
    def _on_log_y_psd_changed(self, checked: bool):
        self._log_y_psd = checked
        self.update_plots()
        
    def _on_log_y_msd_changed(self, checked: bool):
        self._log_y_msd = checked
        self.update_plots()
        
    def _on_auto_range_changed(self, checked: bool):
        self._auto_range = checked
        self.update_plots()
        
    def _on_mass_param_changed(self, name: str):
        self._current_mass_param = name
        self.update_plots()
        
    def _on_min_size_changed(self, value: str):
        self._min_size = 0 if value == 'None' else int(value)
        self.update_plots()
        
    def update_plots(self):
        """Update all plots with current data."""
        if not self._data_manager.is_loaded:
            return
            
        idx = self._data_manager.current_time_idx
        
        # Get bin information
        bin_centers = self._data_manager.get_bin_centers()
        bin_edges = self._data_manager.get_bin_edges()
        
        if bin_centers is None:
            self.psd_canvas.clear()
            self.psd_canvas.axes.text(0.5, 0.5, 'No Bin Data', transform=self.psd_canvas.axes.transAxes, ha='center', va='center')
            self.psd_canvas.refresh()
            
            self.msd_canvas.clear()
            self.msd_canvas.axes.text(0.5, 0.5, 'No Bin Data', transform=self.msd_canvas.axes.transAxes, ha='center', va='center')
            self.msd_canvas.refresh()
            
            self.shape_canvas.clear()
            self.shape_canvas.axes.text(0.5, 0.5, 'No Bin Data', transform=self.shape_canvas.axes.transAxes, ha='center', va='center')
            self.shape_canvas.refresh()
            return
            
        # Get concentration data (try multiple variable names)
        conc = None
        for name in ['conc1d_good', 'conc1d', 'n_D', 'n_Deq']:
            conc = self._data_manager.get_current_data(name)
            if conc is not None:
                break
            
        # Get mass distribution
        msd = None
        for name in ['msd_good', 'msdnorm', 'msd']:
            msd = self._data_manager.get_current_data(name)
            if msd is not None:
                break
            
        # Plot PSD
        self._plot_psd(bin_centers, conc, bin_edges)
        
        # Plot MSD  
        self._plot_msd(bin_centers, msd, bin_edges)
        
        # Plot shape properties
        self._plot_shape(bin_centers)
        
        # Update summary
        self._update_summary()
        
    def _plot_psd(self, bin_centers: np.ndarray, conc: Optional[np.ndarray], 
                   bin_edges: Optional[np.ndarray]):
        """Plot particle size distribution."""
        self.psd_canvas.clear()
        ax = self.psd_canvas.axes
        
        if conc is None:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, 
                   ha='center', va='center')
            self.psd_canvas.refresh()
            return
            
        # Apply min size filter
        mask = bin_centers >= self._min_size
        
        # Plot
        if self._log_x:
            ax.set_xscale('log')
        if self._log_y_psd:
            ax.set_yscale('log')
            
        # Draw stairstep style
        if bin_edges is not None and len(bin_edges) > len(conc):
            ax.stairs(conc, bin_edges, color='blue', linewidth=1.5)
            if np.any(mask):
                masked_edges = bin_edges[np.concatenate([mask, [mask[-1]]])]
                masked_conc = conc[mask]
                if len(masked_edges) > len(masked_conc):
                    ax.stairs(masked_conc, masked_edges, color='blue', linewidth=2)
        else:
            ax.plot(bin_centers, conc, 'b-', linewidth=1.5)
            ax.plot(bin_centers[mask], conc[mask], 'b-', linewidth=2)
            
        ax.set_xlabel('Diameter (μm)')
        ax.set_ylabel('Concentration (#/m³/μm)')
        ax.set_title('Particle Size Distribution')
        
        if not self._auto_range:
            ax.set_xlim([bin_centers.min() * 0.9, bin_centers.max() * 1.1])
            
        self.psd_canvas.refresh()
        
    def _plot_msd(self, bin_centers: np.ndarray, msd: Optional[np.ndarray],
                   bin_edges: Optional[np.ndarray]):
        """Plot mass size distribution."""
        self.msd_canvas.clear()
        ax = self.msd_canvas.axes
        
        if msd is None:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                   ha='center', va='center')
            self.msd_canvas.refresh()
            return
            
        mask = bin_centers >= self._min_size
        
        if self._log_x:
            ax.set_xscale('log')
        if self._log_y_msd:
            ax.set_yscale('log')
            
        # Draw
        if bin_edges is not None and len(bin_edges) > len(msd):
            ax.stairs(msd, bin_edges, color='orange', linewidth=1.5)
        else:
            ax.plot(bin_centers, msd, color='orange', linewidth=1.5)
            
        # Add MMD line
        mmd = self._data_manager.get_current_data('MMD')
        if mmd is not None:
            ax.axvline(mmd, color='gray', linestyle='--', label='MMD')  # MMD is in µm
            ax.legend()
            
        ax.set_xlabel('Diameter (μm)')
        ax.set_ylabel('Mass (g/m³/μm)')
        ax.set_title('Mass Size Distribution')
        
        if not self._auto_range:
            ax.set_xlim([bin_centers.min() * 0.9, bin_centers.max() * 1.1])
            
        self.msd_canvas.refresh()
        
    def _plot_shape(self, bin_centers: np.ndarray):
        """Plot shape properties (area ratio, aspect ratio)."""
        self.shape_canvas.clear()
        ax = self.shape_canvas.axes
        
        # Try to get area ratio data
        ar = self._data_manager.get_current_data('mean_area_ratio')
        if ar is None:
            ar = self._data_manager.get_current_data('meanar')
            
        aspect_ratios = [
            ('Rectangle Aspect Ratio', self._data_manager.get_current_data(
                'mean_aspect_ratio_rectangle')),
            ('Ellipse Aspect Ratio', self._data_manager.get_current_data(
                'mean_aspect_ratio_ellipse')),
        ]
        if all(data is None for _, data in aspect_ratios):
            aspect_ratios = [
                ('Aspect Ratio', self._data_manager.get_current_data(
                    'mean_aspect_ratio'))
            ]
        
        if ar is None and all(data is None for _, data in aspect_ratios):
            ax.text(0.5, 0.5, 'No shape data', transform=ax.transAxes,
                   ha='center', va='center')
            self.shape_canvas.refresh()
            return
            
        if self._log_x:
            ax.set_xscale('log')
            
        if ar is not None:
            ax.plot(bin_centers, ar, 'g-', linewidth=1.5, label='Area Ratio')
        for label, data in aspect_ratios:
            if data is not None:
                ax.plot(bin_centers, data, linewidth=1.5, label=label)
            
        ax.set_xlabel('Diameter (μm)')
        ax.set_ylabel('Ratio')
        ax.set_ylim([0, 1.05])
        ax.legend()
        ax.set_title('Shape Properties')
        
        self.shape_canvas.refresh()
        
    def _update_summary(self):
        """Update numeric summary panel."""
        # Get values - try multiple variable names for compatibility
        nt = self._data_manager.get_current_data('Nt')
        if nt is None:
            nt = self._data_manager.get_current_data('conc')  # COPS uses 'conc' for total
            
        wc = self._data_manager.get_current_data('WC')
        iwc = self._data_manager.get_current_data('IWC')
        lwc = self._data_manager.get_current_data('LWC')
        dbz = self._data_manager.get_current_data('dBZ')
        mnd = self._data_manager.get_current_data('MeanD')
        mmd = self._data_manager.get_current_data('MMD')
        mvd = self._data_manager.get_current_data('MVD')
        
        accepted = self._data_manager.get_current_data('count_accepted')
        if accepted is None:
            accepted = self._data_manager.get_current_data('n_accepted')
        if accepted is not None:
            accepted = np.nansum(accepted)
            
        rejected = self._data_manager.get_current_data('count_rejected')
        if rejected is None:
            rejected = self._data_manager.get_current_data('n_rejected')
        if rejected is not None:
            rejected = np.nansum(rejected)
        
        # Update labels
        def fmt(val, fmt_str='.2f'):
            if val is None:
                return '--'
            try:
                return f'{float(val):{fmt_str}}'
            except (TypeError, ValueError):
                return '--'
                
        # get_variable returns canonical units: Nt #/L, water contents g/m³, diameters µm
        self._summary_labels['Nt'].setText(fmt(nt, '.1f'))
        self._summary_labels['WC'].setText(fmt(wc, '.4f'))
        self._summary_labels['IWC'].setText(fmt(iwc, '.4f'))
        self._summary_labels['LWC'].setText(fmt(lwc, '.4f'))
        self._summary_labels['dBZ'].setText(fmt(dbz, '.1f'))
        self._summary_labels['MeanD'].setText(fmt(mnd, '.0f'))
        self._summary_labels['MMD'].setText(fmt(mmd, '.0f'))
        self._summary_labels['MVD'].setText(fmt(mvd, '.0f'))
        self._summary_labels['Accepted'].setText(fmt(accepted, '.0f'))
        self._summary_labels['Rejected'].setText(fmt(rejected, '.0f'))
