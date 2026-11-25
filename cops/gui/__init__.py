# cops/gui/__init__.py
"""
COPS GUI - Graphical User Interface for COPS Output Visualization

This package provides a PyQt6-based GUI application for browsing and visualizing
COPS (Cloud OAP Processing Software) output data, including particle images,
size distributions, and time series data.

Usage:
    from cops.gui import COPSBrowserApp
    import sys
    app = COPSBrowserApp(sys.argv)
    sys.exit(app.exec())
"""

from .main_window import COPSBrowserWindow, COPSBrowserApp

__all__ = ['COPSBrowserWindow', 'COPSBrowserApp']
