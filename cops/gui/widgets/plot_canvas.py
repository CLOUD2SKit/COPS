# cops/gui/widgets/plot_canvas.py
"""
Matplotlib Canvas Widget for PyQt6

Provides a reusable matplotlib figure embedded in a PyQt6 widget.
"""

from typing import Optional, Tuple
import numpy as np

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from PyQt6.QtWidgets import QWidget, QVBoxLayout


class PlotCanvas(FigureCanvas):
    """
    A matplotlib canvas that can be embedded in PyQt6 applications.
    
    Parameters
    ----------
    parent : QWidget, optional
        Parent widget
    width : float, optional
        Figure width in inches
    height : float, optional
        Figure height in inches
    dpi : int, optional
        Figure resolution
    """
    
    def __init__(self, parent: Optional[QWidget] = None, 
                 width: float = 10, height: float = 8, dpi: int = 100):
        
        # Create the figure
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        
        # Initialize the canvas
        super().__init__(self.fig)
        self.setParent(parent)
        
        # Set up for interactive use
        self.fig.set_tight_layout(True)
        
        # Store axes for easy access
        self._axes = None
        
    @property
    def axes(self):
        """Get the primary axes."""
        if self._axes is None:
            self._axes = self.fig.add_subplot(111)
        return self._axes
    
    def clear(self):
        """Clear all axes and reset the figure."""
        self.fig.clear()
        self._axes = None
        
    def create_subplots(self, nrows: int = 1, ncols: int = 1, 
                        **kwargs) -> Tuple:
        """
        Create a grid of subplots.
        
        Parameters
        ----------
        nrows : int
            Number of rows
        ncols : int
            Number of columns
        **kwargs
            Additional arguments passed to plt.subplots
            
        Returns
        -------
        tuple
            (fig, axes) tuple
        """
        self.fig.clear()
        axes = self.fig.subplots(nrows, ncols, **kwargs)
        return self.fig, axes
    
    def refresh(self):
        """Redraw the canvas."""
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


class PlotWidget(QWidget):
    """
    A widget containing a matplotlib canvas with optional navigation toolbar.
    
    Parameters
    ----------
    parent : QWidget, optional
        Parent widget
    toolbar : bool, optional
        Whether to include the navigation toolbar
    width : float, optional
        Figure width in inches
    height : float, optional
        Figure height in inches
    dpi : int, optional
        Figure resolution
    """
    
    def __init__(self, parent: Optional[QWidget] = None, 
                 toolbar: bool = False,
                 width: float = 10, height: float = 8, dpi: int = 100):
        super().__init__(parent)
        
        # Create layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Create canvas
        self.canvas = PlotCanvas(self, width, height, dpi)
        
        # Add toolbar if requested
        if toolbar:
            self.toolbar = NavigationToolbar(self.canvas, self)
            layout.addWidget(self.toolbar)
        else:
            self.toolbar = None
            
        # Add canvas
        layout.addWidget(self.canvas)
        
    @property
    def fig(self) -> Figure:
        """Get the figure."""
        return self.canvas.fig
    
    @property
    def axes(self):
        """Get the primary axes."""
        return self.canvas.axes
    
    def clear(self):
        """Clear the canvas."""
        self.canvas.clear()
        
    def refresh(self):
        """Refresh the canvas."""
        self.canvas.refresh()
