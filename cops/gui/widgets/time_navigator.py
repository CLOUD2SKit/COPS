# cops/gui/widgets/time_navigator.py
"""
Time Navigation Widget for COPS Browser

Provides a time bar showing the flight timeline and controls for navigation.
"""

from typing import Optional
import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, 
    QPushButton, QLineEdit, QFrame, QComboBox, QScrollBar
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QPen, QMouseEvent

from ..data_manager import DataManager


class TimeBar(QFrame):
    """
    A custom widget displaying a time bar with markers for current position.
    
    Shows the entire flight timeline as a bar that can be clicked to navigate.
    """
    
    clicked = pyqtSignal(float)  # Emits normalized position (0-1)
    range_selected = pyqtSignal(float, float)  # Emits (start_norm, end_norm)
    
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        
        self.setMinimumHeight(40)
        self.setMaximumHeight(50)
        self.setFrameStyle(QFrame.Shape.Box | QFrame.Shadow.Sunken)
        
        # State
        self._data: Optional[np.ndarray] = None  # Time series to display
        self._current_pos: float = 0.0  # Normalized position (0-1)
        self._range_start: float = 0.0
        self._range_end: float = 1.0
        
        # For drag selection
        self._is_dragging = False
        self._drag_start: float = 0.0
        self._drag_current: float = 0.0
        
        # View range (normalized 0-1)
        self._view_start: float = 0.0
        self._view_end: float = 1.0
        
        # Colors
        self._bg_color = QColor(240, 240, 240)
        self._bar_color = QColor(100, 100, 200)
        self._current_color = QColor(50, 50, 50)
        self._range_start_color = QColor(0, 200, 0)
        self._range_end_color = QColor(200, 0, 0)
        
    def set_data(self, data: np.ndarray, use_log: bool = False):
        """Set the time series data to display."""
        self._data = data
        self._use_log = use_log
        self.update()
        
    def set_current_position(self, pos: float):
        """Set current position (0-1 normalized)."""
        self._current_pos = max(0.0, min(1.0, pos))
        self.update()
        
    def set_range(self, start: float, end: float):
        """Set range selection (0-1 normalized)."""
        self._range_start = max(0.0, min(1.0, start))
        self._range_end = max(0.0, min(1.0, end))
        self.update()
        
    def set_view_range(self, start: float, end: float):
        """Set the visible view range (0-1 normalized)."""
        self._view_start = max(0.0, min(1.0, start))
        self._view_end = max(self._view_start + 1e-6, min(1.0, end))
        self.update()
        
    def paintEvent(self, event):
        """Paint the time bar."""
        super().paintEvent(event)
        
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        w = self.width()
        h = self.height()
        margin = 5
        
        # Background
        painter.fillRect(margin, margin, w - 2*margin, h - 2*margin, self._bg_color)
        
        # Calculate view mapping
        view_width = self._view_end - self._view_start
        if view_width <= 0:
            view_width = 1.0
            
        def norm_to_x(norm_pos):
            """Convert normalized data position (0-1) to widget x coordinate."""
            rel_pos = (norm_pos - self._view_start) / view_width
            return margin + rel_pos * (w - 2*margin)

        # Draw data if available
        if self._data is not None and len(self._data) > 0:
            # Normalize data for display
            data = np.asarray(self._data, dtype=float)
            
            # Determine indices visible in current view
            n_points = len(data)
            idx_start = int(self._view_start * n_points)
            idx_end = int(np.ceil(self._view_end * n_points))
            idx_start = max(0, min(n_points-1, idx_start))
            idx_end = max(idx_start+1, min(n_points, idx_end))
            
            # Extract slice
            view_data = data[idx_start:idx_end]
            
            if len(view_data) > 0:
                valid = np.isfinite(view_data)
                if np.any(valid):
                    # Apply log scale if requested
                    if hasattr(self, '_use_log') and self._use_log:
                        # Log scale on view_data
                        # IMPORTANT: Global min/max might be better for stability, 
                        # but local contrast is often desired in zoom.
                        # Using local min/max for now
                        p_data = np.log10(np.maximum(view_data, 1e-10))
                        
                        # Recalculate valid mask
                        valid = np.isfinite(p_data)
                    else:
                        p_data = view_data

                    if np.any(valid):
                        data_min = np.nanmin(p_data[valid])
                        data_max = np.nanmax(p_data[valid])
                        
                        if data_max > data_min:
                            norm_view_data = (p_data - data_min) / (data_max - data_min)
                        else:
                            norm_view_data = np.zeros_like(p_data) + 0.5
                            
                        # Draw bars
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(self._bar_color)
                        
                        bar_h = h - 2*margin
                        draw_width = w - 2*margin
                        
                        # We need to map index i in view_data to screen x
                        # i varies from 0 to len(view_data)-1
                        # Corresponds to global index idx_start + i
                        # Global norm pos = (idx_start + i) / n_points
                        
                        steps = len(norm_view_data)
                        step_w_global_norm = 1.0 / n_points
                        
                        for i, val in enumerate(norm_view_data):
                            if np.isfinite(val):
                                global_idx = idx_start + i
                                global_norm_start = global_idx / n_points
                                global_norm_end = (global_idx + 1) / n_points
                                
                                x1 = norm_to_x(global_norm_start)
                                x2 = norm_to_x(global_norm_end)
                                
                                # Clamp to drawing area
                                x1 = max(margin, min(w-margin, x1))
                                x2 = max(margin, min(w-margin, x2))
                                
                                rect_w = x2 - x1
                                # if rect_w < 1: 
                                #     continue # Skip sub-pixel bars if desired, or draw minimum 1px line
                                
                                y_height = val * bar_h * 0.8
                                painter.drawRect(int(x1), int(h - margin - y_height), 
                                                max(1, int(rect_w)), 
                                                int(y_height))
        
        # Draw range markers (dashed lines)
        # Only draw if within view
        if self._view_start <= self._range_start <= self._view_end:
            pen = QPen()
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setWidth(2)
            pen.setColor(self._range_start_color)
            painter.setPen(pen)
            x_start = int(norm_to_x(self._range_start))
            if margin <= x_start <= w - margin:
                painter.drawLine(x_start, margin, x_start, h - margin)
            
        if self._view_start <= self._range_end <= self._view_end:
            pen = QPen()
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setWidth(2)
            pen.setColor(self._range_end_color)
            painter.setPen(pen)
            x_end = int(norm_to_x(self._range_end))
            if margin <= x_end <= w - margin:
                painter.drawLine(x_end, margin, x_end, h - margin)
        
        # Current position (solid black line)
        if self._view_start <= self._current_pos <= self._view_end:
            pen = QPen()
            pen.setStyle(Qt.PenStyle.SolidLine)
            pen.setColor(self._current_color)
            pen.setWidth(3)
            painter.setPen(pen)
            x_current = int(norm_to_x(self._current_pos))
            if margin <= x_current <= w - margin:
                painter.drawLine(x_current, margin, x_current, h - margin)
        
        # Draw drag selection overlay
        if self._is_dragging:
            # Clamp drag positions to view
            d_start = max(self._view_start, min(self._view_end, self._drag_start))
            d_curr = max(self._view_start, min(self._view_end, self._drag_current))
            
            x_s = int(norm_to_x(d_start))
            x_c = int(norm_to_x(d_curr))
            
            x_left = min(x_s, x_c)
            width = abs(x_c - x_s)
            
            # Clamp to view area
            x_left = max(margin, x_left)
            width = min(w - margin - x_left, width)
            
            if width > 0:
                painter.setPen(Qt.PenStyle.NoPen)
                fill_color = QColor(0, 0, 255, 50)  # Semi-transparent blue
                painter.setBrush(fill_color)
                painter.drawRect(x_left, margin, width, h - 2*margin)
        
        painter.end()

    def _x_to_global_norm(self, x):
        """Convert widget x to global normalized position."""
        margin = 5
        w = self.width()
        # View width in pixels
        pixel_width = w - 2*margin
        if pixel_width <= 0: return 0.0
        
        # Relative pos in view (0 to 1)
        rel_pos = (x - margin) / pixel_width
        
        # Map to global
        view_width = self._view_end - self._view_start
        global_pos = self._view_start + rel_pos * view_width
        
        return max(0.0, min(1.0, global_pos))

    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press for navigation and selection."""
        if event.button() == Qt.MouseButton.LeftButton:
            pos = self._x_to_global_norm(event.position().x())
            
            # Start drag
            self._is_dragging = True
            self._drag_start = pos
            self._drag_current = pos
            
            # Also emit clicked for instant jumps (unless it becomes a drag)
            self.clicked.emit(pos)
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse move for drag selection."""
        if self._is_dragging:
            pos = self._x_to_global_norm(event.position().x())
            self._drag_current = pos
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        """Handle mouse release."""
        if self._is_dragging and event.button() == Qt.MouseButton.LeftButton:
            self._is_dragging = False
            
            # Check if it was a significant drag or just a click
            drag_dist = abs(self._drag_current - self._drag_start)
            # Threshold needs to consider zoom level. 
            # dragging 1% of *view* might be small global dist if zoomed in.
            # Let's say 5 pixels.
            margin = 5
            w = self.width()
            px_dist = drag_dist / (self._view_end - self._view_start) * (w - 2*margin)
            
            if px_dist > 5: # 5 pixels threshold
                start = min(self._drag_start, self._drag_current)
                end = max(self._drag_start, self._drag_current)
                self.range_selected.emit(start, end)
            
            self.update()


class TimeNavigator(QWidget):
    """
    Complete time navigation widget with bar and controls.
    
    Includes:
    - Time bar showing flight overview
    - Time display/input field
    - Navigation buttons
    - Time format toggle (HMS/SFM)
    """
    
    def __init__(self, data_manager: DataManager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        
        self._data_manager = data_manager
        self._time_format_hms = True  # True for HMS, False for SFM
        self._current_var = 'Count'
        self._available_vars = ['Count', 'Nt', 'WC', 'IWC', 'LWC', 'dBZ', 'TAS']
        
        self._setup_ui()
        self._connect_signals()
        
    def _setup_ui(self):
        """Set up the UI components."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        
        # Time bar layout with scrollbar
        bar_layout = QVBoxLayout()
        bar_layout.setSpacing(0)
        
        self.time_bar = TimeBar()
        self.time_bar.clicked.connect(self._on_bar_clicked)
        self.time_bar.range_selected.connect(self._on_bar_range_selected)
        bar_layout.addWidget(self.time_bar)
        
        # Scroll bar for panning (initially hidden or disabled)
        self.scroll_bar = QScrollBar(Qt.Orientation.Horizontal)
        self.scroll_bar.valueChanged.connect(self._on_scroll_changed)
        bar_layout.addWidget(self.scroll_bar)
        
        layout.addLayout(bar_layout)
        
        # Control row
        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)
        
        # Variable selector
        self.var_combo = QComboBox()
        self.var_combo.addItems(self._available_vars)
        self.var_combo.setCurrentText(self._current_var)
        self.var_combo.setToolTip("Select variable to display in time bar")
        self.var_combo.currentTextChanged.connect(self._on_var_changed)
        control_layout.addWidget(self.var_combo)
        
        # Time input
        self.time_input = QLineEdit()
        self.time_input.setMaximumWidth(100)
        self.time_input.setPlaceholderText("Time")
        control_layout.addWidget(self.time_input)
        
        # Time format toggle
        self.format_btn = QPushButton("HMS")
        self.format_btn.setMaximumWidth(60)
        self.format_btn.clicked.connect(self._toggle_format)
        control_layout.addWidget(self.format_btn)
        
        # Navigation buttons
        # Navigation buttons
        self.first_btn = QPushButton("|←")
        self.first_btn.setMaximumWidth(40)
        self.first_btn.setToolTip("Go to start")
        self.first_btn.clicked.connect(self._go_first)
        control_layout.addWidget(self.first_btn)
        
        self.prev_btn = QPushButton("←")
        self.prev_btn.setMaximumWidth(40)
        self.prev_btn.setToolTip("Previous time step")
        self.prev_btn.clicked.connect(self._go_prev)
        control_layout.addWidget(self.prev_btn)
        
        self.next_btn = QPushButton("→")
        self.next_btn.setMaximumWidth(40)
        self.next_btn.setToolTip("Next time step")
        self.next_btn.clicked.connect(self._go_next)
        control_layout.addWidget(self.next_btn)
        
        self.last_btn = QPushButton("→|")
        self.last_btn.setMaximumWidth(40)
        self.last_btn.setToolTip("Go to end")
        self.last_btn.clicked.connect(self._go_last)
        control_layout.addWidget(self.last_btn)
        
        # Particle count label
        self.particle_label = QLabel("")
        self.particle_label.setMinimumWidth(100)
        control_layout.addWidget(self.particle_label)
        
        # Spacer
        control_layout.addStretch()
        
        # Reset Zoom button
        self.reset_btn = QPushButton("Reset Zoom")
        self.reset_btn.setToolTip("Reset time range to full flight")
        self.reset_btn.clicked.connect(self._on_reset_zoom)
        control_layout.addWidget(self.reset_btn)

        # File info label
        self.file_label = QLabel("")
        control_layout.addWidget(self.file_label)
        
        layout.addLayout(control_layout)
        
    def _connect_signals(self):
        """Connect signals to slots."""
        self._data_manager.data_loaded.connect(self._on_data_loaded)
        self._data_manager.time_changed.connect(self._on_time_changed)
        self._data_manager.time_range_changed.connect(self._on_range_changed)
        
        self.time_input.returnPressed.connect(self._on_time_entered)
        
    def _on_data_loaded(self, filename: str):
        """Handle data loaded event."""
        self.file_label.setText(filename)
        
        self.file_label.setText(filename)
        
        # Update time bar
        self._update_bar_data()
            
        # Reset position and view
        self._update_time_display()
        self.time_bar.set_current_position(0.0)
        self.time_bar.set_range(0.0, 1.0)
        self.time_bar.set_view_range(0.0, 1.0)
        
        # Configure scrollbar
        n = self._data_manager.n_times
        if n > 0:
            self.scroll_bar.blockSignals(True)
            self.scroll_bar.setRange(0, 0)
            self.scroll_bar.setPageStep(n)
            self.scroll_bar.setValue(0)
            self.scroll_bar.blockSignals(False)
        
    def _on_time_changed(self, idx: int):
        """Handle time index change."""
        self._update_time_display()
        
        # Update bar position - center marker in the middle of the bar
        n = self._data_manager.n_times
        if n > 0:
            self.time_bar.set_current_position((idx + 0.5) / n)
            
        # Update particle count label
        _, n_particles = self._data_manager.get_particle_indices_for_time(idx)
        if n_particles > 0:
            self.particle_label.setText(f"Particles: {n_particles}")
        else:
            self.particle_label.setText("")
            
    def _on_range_changed(self, start: int, end: int):
        """Handle time range change."""
        n = self._data_manager.n_times
        if n <= 0: return
        
        # Convert to normalized 0-1
        norm_start = start / n
        norm_end = end / n
        
        # Update TimeBar view and range markers
        self.time_bar.set_view_range(norm_start, norm_end)
        self.time_bar.set_range(norm_start, norm_end)
        
        # Update ScrollBar
        self.scroll_bar.blockSignals(True)
        page_step = end - start
        self.scroll_bar.setRange(0, n - page_step)
        self.scroll_bar.setPageStep(page_step)
        self.scroll_bar.setValue(start)
        self.scroll_bar.blockSignals(False)

    def _on_scroll_changed(self, value: int):
        """Handle scroll bar movement (pan)."""
        n = self._data_manager.n_times
        if n <= 0: return
        
        current_len = self.scroll_bar.pageStep()
        new_start = value
        new_end = new_start + current_len
        
        # Clamp
        new_start = max(0, min(n - current_len, new_start))
        new_end = max(new_start + 1, min(n, new_end))
        
        self._data_manager.set_time_range(new_start, new_end)
        
    def _on_reset_zoom(self):
        """Reset view to full range."""
        self._data_manager.reset_time_range()


    def _on_var_changed(self, var_name: str):
        """Handle variable selection change."""
        self._current_var = var_name
        self._update_bar_data()
        
    def _update_bar_data(self):
        """Update the data shown in the time bar."""
        if not self._data_manager.is_loaded:
            return
        
        data = None
        
        if self._current_var == 'Count':
            # Fast particle count using bincount on image_sec
            # Get image_sec from Level-1/Core data
            dm = self._data_manager
            image_sec = None
            
            if dm._ds_level1 is not None:
                if 'image_sec' in dm._ds_level1:
                    image_sec = dm._ds_level1['image_sec'].values
                elif 'time_sec' in dm._ds_level1:
                    image_sec = dm._ds_level1['time_sec'].values
                    
            if image_sec is not None and len(image_sec) > 0:
                # Get the time array for alignment
                times = dm.time
                if times is not None and len(times) > 0:
                    # Use searchsorted to bin particles into time bins
                    # Particles with image_sec < times[0] go to bin 0
                    # Particles with times[i] <= image_sec < times[i+1] go to bin i
                    bin_indices = np.searchsorted(times, image_sec, side='right') - 1
                    bin_indices = np.clip(bin_indices, 0, len(times) - 1)
                    
                    # Count particles in each bin
                    data = np.bincount(bin_indices, minlength=len(times))
        else:
            data = self._data_manager.get_variable(self._current_var)
            
        # If selected variable is not found, clear bar or show empty
        if data is not None and len(data) > 0:
            # Only use log scale for Nt
            use_log = (self._current_var == 'Nt')
            self.time_bar.set_data(data, use_log=use_log)
        else:
            self.time_bar.set_data(np.array([]))
            
    def _on_bar_clicked(self, pos: float):
        """Handle time bar click."""
        n = self._data_manager.n_times
        if n > 0:
            idx = min(int(pos * n), n - 1)
            self._data_manager.current_time_idx = idx

    def _on_bar_range_selected(self, start_pos: float, end_pos: float):
        """Handle range selection on time bar (zoom)."""
        n = self._data_manager.n_times
        if n > 0:
            start_idx = int(start_pos * n)
            end_idx = int(end_pos * n)
            
            # Ensure valid range
            start_idx = max(0, min(n - 1, start_idx))
            end_idx = max(start_idx + 1, min(n, end_idx))
            
            self._data_manager.set_time_range(start_idx, end_idx)
            
    def _on_time_entered(self):
        """Handle time entered in text field."""
        try:
            text = self.time_input.text().strip()
            time = self._data_manager.time
            
            if time is not None:
                if self._time_format_hms:
                    # Accept both the displayed HH:MM:SS format and compact HHMMSS.
                    if ':' in text:
                        parts = text.split(':')
                        if len(parts) != 3:
                            raise ValueError("HMS time must have three fields")
                        h, m, s = (int(part) for part in parts)
                    else:
                        val = int(text)
                        h = val // 10000
                        m = (val % 10000) // 100
                        s = val % 100

                    if not (0 <= m < 60 and 0 <= s < 60):
                        raise ValueError("Minutes and seconds must be below 60")
                    sfm = h * 3600 + m * 60 + s
                else:
                    sfm = float(text)
                
                # Find nearest time
                idx = np.argmin(np.abs(time - sfm))
                self._data_manager.current_time_idx = idx
                
        except ValueError:
            pass
            
    def _update_time_display(self):
        """Update the time input display."""
        idx = self._data_manager.current_time_idx
        time = self._data_manager.time
        
        if time is not None and len(time) > idx:
            t = time[idx]
            if self._time_format_hms:
                # Convert SFM to HHMMSS
                h = int(t // 3600)
                m = int((t % 3600) // 60)
                s = int(t % 60)
                self.time_input.setText(f"{h:02d}:{m:02d}:{s:02d}")
            else:
                self.time_input.setText(f"{t:.3f}")
                
    def _toggle_format(self):
        """Toggle between HMS and SFM formats."""
        self._time_format_hms = not self._time_format_hms
        self.format_btn.setText("HMS" if self._time_format_hms else "SFM")
        self._update_time_display()
        
    def _go_prev(self):
        """Go to previous time period."""
        self._data_manager.current_time_idx -= 1
        
    def _go_next(self):
        """Go to next time period."""
        self._data_manager.current_time_idx += 1
        
    def _go_first(self):
        """Go to the first time period."""
        self._data_manager.current_time_idx = 0
        
    def _go_last(self):
        """Go to the last time period."""
        n = self._data_manager.n_times
        if n > 0:
            self._data_manager.current_time_idx = n - 1
