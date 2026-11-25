# cops/gui/main_window.py
"""
Main Window for COPS Browser GUI

The main application window containing all tabs and navigation.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QTabWidget,
    QMenuBar, QMenu, QFileDialog, QMessageBox, QPushButton, QHBoxLayout,
    QLabel, QSpinBox
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QIcon

from .data_manager import DataManager
from .widgets.time_navigator import TimeNavigator
from .tabs.distributions import DistributionsTab
from .tabs.particles import ParticlesTab
from .tabs.timing import TimingTab
from .tabs.timeseries import TimeSeriesTab
from .tabs.properties import PropertiesTab
from cops.__version__ import __version__

logger = logging.getLogger(__name__)


class COPSBrowserWindow(QMainWindow):
    """
    Main window for the COPS Browser application.
    
    Provides a tabbed interface for visualizing COPS output data:
    - Distributions: PSD, MSD, shape properties
    - Particles: Image browser
    - Timing/Diodes: Inter-arrival, diode histogram
    - Time Series: Bulk properties over time
    """
    
    def __init__(self, filepath: Optional[str] = None):
        super().__init__()
        
        # Initialize data manager
        self.data_manager = DataManager(self)
        
        # State
        self._dark_mode = False
        
        # Set up the UI
        self._setup_ui()
        self._setup_menu()
        
        # Set window properties
        self.setWindowTitle("COPS Browser")
        self.setMinimumSize(1000, 700)
        self.resize(1200, 800)
        
        # Set window icon
        try:
             # Assume logo is in cops/cops_logo.png, and this file is cops/gui/main_window.py
             current_dir = Path(__file__).parent
             logo_path = current_dir.parent / "cops_logo.png"
             if logo_path.exists():
                 self.setWindowIcon(QIcon(str(logo_path)))
        except Exception as e:
             logger.warning("Failed to load icon: %s", e, exc_info=True)
        
        # Load file if provided
        if filepath:
            self._load_file(filepath)
        
        # Show initial status bar
        self._update_status_bar()
            
    def _setup_ui(self):
        """Set up the main UI layout."""
        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Tab widget
        self.tabs = QTabWidget()
        
        # Create tabs
        self.properties_tab = PropertiesTab(self.data_manager)
        self.distributions_tab = DistributionsTab(self.data_manager)
        self.particles_tab = ParticlesTab(self.data_manager)
        self.timing_tab = TimingTab(self.data_manager)
        self.timeseries_tab = TimeSeriesTab(self.data_manager)
        
        # Add tabs (Requested Order: Properties, Particles, Timing, Distributions, Time Series)
        self.tabs.addTab(self.properties_tab, "File Properties")
        self.tabs.addTab(self.particles_tab, "Particles")
        self.tabs.addTab(self.timing_tab, "Timing/Diodes")
        self.tabs.addTab(self.distributions_tab, "Distributions")
        self.tabs.addTab(self.timeseries_tab, "Time Series")
        
        layout.addWidget(self.tabs, stretch=1)
        
        # Time navigator
        self.time_nav = TimeNavigator(self.data_manager)
        layout.addWidget(self.time_nav)
        
        # Bottom control bar
        control_layout = QHBoxLayout()
        
        # Load button
        self.load_btn = QPushButton("Load File")
        self.load_btn.clicked.connect(self._on_load)
        control_layout.addWidget(self.load_btn)
        
        control_layout.addStretch()
        
        # Export controls
        control_layout.addWidget(QLabel("DPI:"))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 600)
        self.dpi_spin.setValue(150)
        self.dpi_spin.setSingleStep(10)
        control_layout.addWidget(self.dpi_spin)
        
        self.save_btn = QPushButton("Save Image")
        self.save_btn.clicked.connect(self._export_image)
        control_layout.addWidget(self.save_btn)
        
        layout.addLayout(control_layout)
        
        # Connect tab change to update plots
        self.tabs.currentChanged.connect(self._on_tab_changed)
        
        # Connect signals for status bar updates
        self.data_manager.time_changed.connect(self._update_status_bar)
        self.data_manager.data_loaded.connect(self._update_status_bar)
        
    def _setup_menu(self):
        """Set up the menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        # Load action
        load_action = QAction("Load...", self)
        load_action.setShortcut("Ctrl+O")
        load_action.triggered.connect(self._on_load)
        file_menu.addAction(load_action)
        
        file_menu.addSeparator()
        
        # Invert colors action
        invert_action = QAction("Invert Colors", self)
        invert_action.triggered.connect(self._on_invert_colors)
        file_menu.addAction(invert_action)
        
        file_menu.addSeparator()
        
        # Quit action
        quit_action = QAction("Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)
        
        # Help menu
        help_menu = menubar.addMenu("Help")
        
        about_action = QAction("About", self)
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)
        
    def _on_load(self):
        """Handle load file action."""
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Open COPS Output File",
            "",
            "NetCDF Files (*.nc);;All Files (*.*)"
        )
        
        if filepath:
            self._load_file(filepath)
            
    def _load_file(self, filepath: str):
        """Load a COPS output file."""
        success = self.data_manager.load_file(filepath)
        
        if success:
            self.setWindowTitle(f"COPS Browser - {self.data_manager.filename}")
        else:
            QMessageBox.warning(
                self,
                "Load Error",
                f"Failed to load file:\n{filepath}\n\n"
                "Make sure this is a valid COPS output NetCDF file."
            )
            
    def _update_status_bar(self, *args):
        """Update status bar."""
        software_info = f"CLOUD OAP PROCESSING SOFTWARE (COPS) v{__version__}"
        if not self.data_manager.is_loaded:
            self.statusBar().showMessage(f"{software_info}: No file loaded")
        else:
            self.statusBar().showMessage(f"{software_info}: Ready")
            
    def _on_invert_colors(self):
        """Toggle color inversion (dark mode)."""
        self._dark_mode = not self._dark_mode
        self._apply_theme()
        
    def _apply_theme(self):
        """Apply current theme (light/dark)."""
        import matplotlib.pyplot as plt
        
        if self._dark_mode:
            # Dark mode
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #2b2b2b; color: #ffffff; }
                QTabWidget::pane { border: 1px solid #444; }
                QTabBar::tab { background: #333; color: #aaa; padding: 5px; }
                QTabBar::tab:selected { background: #555; color: #fff; }
                QLineEdit, QComboBox, QSpinBox { background: #444; color: #fff; border: 1px solid #555; }
                QPushButton { background: #444; color: #fff; border: 1px solid #555; padding: 3px; }
                QPushButton:hover { background: #555; }
                QMenu { background: #2b2b2b; color: #fff; }
                QMenu::item:selected { background: #444; }
                QMenuBar { background: #2b2b2b; color: #fff; }
                QMenuBar::item:selected { background: #444; }
                QGroupBox { border: 1px solid #555; margin-top: 10px; }
                QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 3px; }
            """)
            plt.style.use('dark_background')
        else:
            # Light mode
            self.setStyleSheet("")
            plt.style.use('default')
            
        # Refresh current tab to update plots
        self._on_tab_changed(self.tabs.currentIndex())
        
    def _on_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            "About COPS Browser",
            "COPS Browser\n\n"
            "A graphical interface for visualizing COPS\n"
            "(Cloud OAP Processing Software) output data.\n\n"
            "Inspired by SODA2 by UCAR/NCAR.\n\n"
            "Part of the COPS package."
        )
        
    def _on_tab_changed(self, index: int):
        """Handle tab change."""
        # Trigger update on the newly visible tab
        current_tab = self.tabs.currentWidget()
        if hasattr(current_tab, 'update_plots'):
            current_tab.update_plots()
        elif hasattr(current_tab, 'update_display'):
            current_tab.update_display()
            
    def _export_image(self):
        """Export current plot to image (PNG/PDF)."""
        current_tab = self.tabs.currentWidget()
        
        # Get the canvas from the current tab
        canvas = None
        if hasattr(current_tab, 'psd_canvas'):
            # Distributions tab - get the main figure
            canvas = current_tab.psd_canvas
        elif hasattr(current_tab, 'canvas'):
            canvas = current_tab.canvas
            
        if canvas is None:
            QMessageBox.warning(self, "Export Error", "No plot to export.")
            return
            
        # Get save path
        default_name = f"cops_{self.tabs.tabText(self.tabs.currentIndex()).lower().replace('/', '_')}.png"
        filepath, filter_used = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            default_name,
            "PNG Image (*.png);;PDF Document (*.pdf)"
        )
        
        if filepath:
            try:
                dpi = self.dpi_spin.value()
                canvas.fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
                QMessageBox.information(
                    self, 
                    "Export Complete",
                    f"Saved to:\n{filepath}"
                )
            except Exception as e:
                QMessageBox.warning(
                    self,
                    "Export Error", 
                    f"Failed to save image:\n{e}"
                )
                
    def closeEvent(self, event):
        """Handle window close."""
        self.data_manager.close()
        event.accept()


class COPSBrowserApp(QApplication):
    """
    COPS Browser Application.
    
    Convenience class that creates and manages the application.
    """
    
    def __init__(self, argv, filepath: Optional[str] = None):
        super().__init__(argv)
        
        # Set application metadata
        self.setApplicationName("COPS Browser")
        self.setApplicationDisplayName("COPS Browser")
        self.setOrganizationName("COPS")
        self.setOrganizationDomain("cops.uioops")
        
        # Set application icon
        try:
             current_dir = Path(__file__).parent
             logo_path = current_dir.parent / "cops_logo.png"
             if logo_path.exists():
                 icon = QIcon(str(logo_path))
                 self.setWindowIcon(icon)
                 # On macOS, setting the dock icon manually via QIcon might be needed if not bundled
                 # self.setWindowIcon is usually enough for the app instance in PyQt6
        except Exception:
             logger.debug("Failed to set the application icon", exc_info=True)
        
        # Create main window
        self.main_window = COPSBrowserWindow(filepath)
        self.main_window.show()
