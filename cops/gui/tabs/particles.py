# cops/gui/tabs/particles.py
"""
Particles Tab for COPS Browser

Displays particle images with navigation between panels.
"""

from typing import Optional
import numpy as np

from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...constants import HABIT_LABELS as CORE_HABIT_LABELS
from ...ml.schema import (
    LEGACY_SELECTED_DIAMETER_VARIABLE,
    LEGACY_SELECTED_SOURCE_VARIABLE,
    SELECTED_DIAMETER_VARIABLE,
    SELECTED_SOURCE_VARIABLE,
    STATUS_MEANINGS as ML_STATUS_MEANINGS,
)
from ..widgets.plot_canvas import PlotCanvas
from ..data_manager import DataManager


COLOR_MODES = (
    "Monochrome",
    "Habit",
    "Reject code",
    "ML phase",
    "ML category",
)
COLOR_VARIABLES = {
    "Monochrome": None,
    "Habit": "HolroydHabit",
    "Reject code": "ParticleAutoReject",
    "ML phase": None,
    "ML category": None,
}

ML_FAMILIES = (("kNN", "knn"), ("RF", "rf"), ("HGB", "hgb"))
ML_PHASE_LABELS = {"0": "Unknown", "1": "Liquid", "2": "Ice"}
ML_PHASE_COLORS = {"0": "#9E9E9E", "1": "#0072B2", "2": "#D55E00"}
ML_CATEGORY_LABELS = {
    "0": "Unknown",
    "1": "Drops",
    "2": "Columns",
    "3": "Ice",
}
ML_CATEGORY_COLORS = {
    "0": "#9E9E9E",
    "1": "#0072B2",
    "2": "#E69F00",
    "3": "#6A3D9A",
}
ML_STATUS_LABELS = {
    code: meaning.replace("_", " ").capitalize()
    for code, meaning in enumerate(ML_STATUS_MEANINGS.split())
}
ML_DIAMETER_SOURCE_LABELS = {
    "0": "ML correction (saved selection)",
    "1": "Raw D_s fallback",
    "2": "Raw D_s below cutoff",
}

ML_DETAIL_HEADERS = (
    "Record ID",
    "Raw D_s (µm)",
    "ML size (µm)",
    "Selected diameter (µm)",
    "Diameter source",
    "Size status",
    "Phase",
    "Category",
    "Drops score",
    "Columns score",
    "Ice score",
    "Class status",
)

HABIT_LABELS = {
    **CORE_HABIT_LABELS,
    "M": "Zero image",
    "C": "Center-out image",
}
HABIT_COLORS = {
    "s": "#0072B2",
    "l": "#E69F00",
    "o": "#00A6D6",
    "t": "#666666",
    "h": "#6A3D9A",
    "i": "#D55E00",
    "g": "#A6761D",
    "d": "#009E73",
    "a": "#CC79A7",
    "I": "#0000A6",
    "M": "#333333",
    "C": "#7A8B00",
}

REJECT_CODE_LABELS = {
    "0": "Accepted",
    "H": "Accepted hollow",
    "R": "Reaccepted",
    "a": "High aspect ratio",
    "A": "High aspect ratio",
    "t": "High aspect ratio at edge",
    "p": "Low shadowed fraction",
    "h": "Rejected hollow",
    "u": "Unphysical hollow",
    "s": "Split image",
    "z": "Zero-area image",
    "f": "False zero-area image",
    "r": "Low area ratio",
    "D": "Depth-of-field failure",
    "I": "Negative inter-arrival time",
    "S": "Shattering artifact",
}
REJECT_CODE_COLORS = {
    "0": "#009E73",
    "H": "#0072B2",
    "R": "#CC79A7",
    "a": "#E7298A",
    "A": "#E7298A",
    "t": "#A6761D",
    "p": "#7A8B00",
    "h": "#6A3D9A",
    "u": "#004D40",
    "s": "#00A6D6",
    "z": "#666666",
    "f": "#9E9E9E",
    "r": "#0000A6",
    "D": "#333333",
    "I": "#E69F00",
    "S": "#D55E00",
}
UNKNOWN_COLOR = "#9E9E9E"


class ParticlesTab(QWidget):
    """
    Tab showing particle images.
    
    Features:
    - Grid display of particle images
    - Panel navigation (next/previous)
    - Optional divider lines
    - Timestamps under particles
    """
    
    def __init__(self, data_manager: DataManager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        
        self._data_manager = data_manager
        self._current_panel = 0
        self._images_per_panel = 50 
        self._rows_per_window = 3
        self._show_dividers = True
        self._auto_width = True
        self._manual_width = 1000
        self._color_mode = COLOR_MODES[0]
        
        self._setup_ui()
        self._refresh_ml_families()
        self._connect_signals()
        
    def _setup_ui(self):
        """Set up the UI components."""
        layout = QVBoxLayout(self)
        
        # Image display area
        self.canvas = PlotCanvas(self, width=10, height=8)
        scroll = QScrollArea()
        scroll.setWidget(self.canvas)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll, stretch=1)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Navigation buttons
        self.prev_btn = QPushButton("← Previous")
        self.prev_btn.clicked.connect(self._on_prev)
        control_layout.addWidget(self.prev_btn)
        
        # Panel indicator
        self.panel_label = QLabel("Panel 1 of 1")
        control_layout.addWidget(self.panel_label)
        
        self.next_btn = QPushButton("Next →")
        self.next_btn.clicked.connect(self._on_next)
        control_layout.addWidget(self.next_btn)
        
        control_layout.addStretch()
        
        # Show dividers option
        self.dividers_cb = QCheckBox("Show Separators")
        self.dividers_cb.setChecked(self._show_dividers)
        self.dividers_cb.toggled.connect(self._on_dividers_changed)
        control_layout.addWidget(self.dividers_cb)

        # Particle coloring
        control_layout.addWidget(QLabel("Color by:"))
        self.color_combo = QComboBox()
        self.color_combo.addItems(COLOR_MODES)
        self.color_combo.currentTextChanged.connect(self._on_color_mode_changed)
        control_layout.addWidget(self.color_combo)
        
        # Count selector
        control_layout.addWidget(QLabel("Particles/Row:"))
        self.count_spin = QSpinBox()
        self.count_spin.setRange(10, 500)
        self.count_spin.setValue(self._images_per_panel)
        self.count_spin.setSingleStep(10)
        self.count_spin.valueChanged.connect(self._on_count_changed)
        control_layout.addWidget(self.count_spin)

        # Rows selector
        control_layout.addWidget(QLabel("Rows:"))
        self.rows_spin = QSpinBox()
        self.rows_spin.setRange(1, 10)
        self.rows_spin.setValue(self._rows_per_window)
        self.rows_spin.valueChanged.connect(self._on_rows_changed)
        control_layout.addWidget(self.rows_spin)

        # Width selector
        control_layout.addWidget(QLabel("Width:"))
        self.width_spin = QSpinBox()
        self.width_spin.setRange(100, 50000)
        self.width_spin.setValue(self._manual_width)
        self.width_spin.setSingleStep(100)
        self.width_spin.setEnabled(False) # Disabled by default (Auto is on)
        self.width_spin.valueChanged.connect(self._on_width_changed)
        control_layout.addWidget(self.width_spin)

        # Auto Width option
        self.auto_width_cb = QCheckBox("Auto")
        self.auto_width_cb.setChecked(self._auto_width)
        self.auto_width_cb.setToolTip("Automatically expand width to fit content")
        self.auto_width_cb.toggled.connect(self._on_auto_width_changed)
        control_layout.addWidget(self.auto_width_cb)
        
        layout.addLayout(control_layout)

        ml_layout = QHBoxLayout()
        ml_layout.addWidget(QLabel("ML family:"))
        self.ml_family_combo = QComboBox()
        self.ml_family_combo.setToolTip(
            "Stored kNN, random-forest, or histogram-gradient-boosting outputs; "
            "no model inference is run here."
        )
        self.ml_family_combo.currentIndexChanged.connect(
            self._on_ml_family_changed
        )
        ml_layout.addWidget(self.ml_family_combo)

        self.details_cb = QCheckBox("ML details")
        self.details_cb.setToolTip(
            "Show stored raw/ML sizes and uncalibrated synthetic class scores "
            "for the displayed particle records."
        )
        self.details_cb.toggled.connect(self._on_details_toggled)
        ml_layout.addWidget(self.details_cb)

        self.ml_status_label = QLabel("No stored ML outputs")
        self.ml_status_label.setWordWrap(True)
        ml_layout.addWidget(self.ml_status_label, stretch=1)
        layout.addLayout(ml_layout)

        self.ml_details_table = QTableWidget(0, len(ML_DETAIL_HEADERS))
        self.ml_details_table.setHorizontalHeaderLabels(ML_DETAIL_HEADERS)
        self.ml_details_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.ml_details_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.ml_details_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.ml_details_table.verticalHeader().setVisible(False)
        self.ml_details_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.ml_details_table.horizontalHeader().setStretchLastSection(True)
        score_tooltip = (
            "Uncalibrated synthetic class score; do not interpret as a "
            "calibrated probability or detailed habit truth."
        )
        for column, name in enumerate(ML_DETAIL_HEADERS):
            if not name.endswith(" score"):
                continue
            item = self.ml_details_table.horizontalHeaderItem(column)
            if item is not None:
                item.setToolTip(score_tooltip)
        selected_diameter_tooltip = (
            "Diameter and source saved by processing, including any fallback. "
            "The displayed values are independent of the GUI family selector."
        )
        for name in ("Selected diameter (µm)", "Diameter source"):
            self.ml_details_table.horizontalHeaderItem(
                ML_DETAIL_HEADERS.index(name)
            ).setToolTip(selected_diameter_tooltip)
        record_header = self.ml_details_table.horizontalHeaderItem(0)
        if record_header is not None:
            record_header.setToolTip(
                "One-based file record ID (the exact stored source row plus one)."
            )
        self.ml_details_table.cellClicked.connect(self._on_detail_row_clicked)
        self.ml_details_table.setVisible(False)
        layout.addWidget(self.ml_details_table)
        
    def _connect_signals(self):
        """Connect data manager signals."""
        self._data_manager.data_loaded.connect(self._on_data_loaded)
        self._data_manager.time_changed.connect(self._on_time_changed)
        
    def _on_data_loaded(self, filename: str):
        """Handle data loaded."""
        self._current_panel = 0
        self._min_view_width = 100
        self._refresh_ml_families()
        self.update_display()
        
    def _on_time_changed(self, idx: int):
        """Handle time changed."""
        self._current_panel = 0
        self.update_display()
        
    def _on_prev(self):
        """Go to previous panel."""
        if self._current_panel > 0:
            self._current_panel -= 1
            self.update_display()
            
    def _on_next(self):
        """Go to next panel."""
        self._current_panel += 1
        self.update_display()
        
    def _on_dividers_changed(self, checked: bool):
        """Toggle divider display."""
        self._show_dividers = checked
        self.update_display()

    def _on_color_mode_changed(self, mode: str):
        """Change how particle pixels are colored."""
        self._color_mode = mode if mode in COLOR_VARIABLES else COLOR_MODES[0]
        self.update_display()

    def _on_ml_family_changed(self, index: int):
        """Refresh stored ML displays for the selected model family."""
        if index >= 0:
            self.ml_status_label.setText(
                f"Stored {self.ml_family_combo.itemText(index)} outputs; "
                "class scores are uncalibrated."
            )
        self.update_display()

    def _on_details_toggled(self, checked: bool):
        """Show or hide the per-particle stored-output table."""
        self.ml_details_table.setVisible(checked)
        self.update_display()

    def _on_detail_row_clicked(self, row: int, column: int):
        """Identify the exact source particle record selected in the table."""
        item = self.ml_details_table.item(row, 0)
        if item is not None:
            self.ml_status_label.setText(
                f"Selected particle record {item.text()} (1-based file record)."
            )
        
    def _on_count_changed(self, value: int):
        """Handle particle count change."""
        self._images_per_panel = value
        self._current_panel = 0
        self.update_display()

    def _on_rows_changed(self, value: int):
        """Handle rows count change."""
        self._rows_per_window = value
        self._current_panel = 0
        self.update_display()

    def _on_width_changed(self, value: int):
        """Handle manual width change."""
        self._manual_width = value
        self.update_display()

    def _on_auto_width_changed(self, checked: bool):
        """Handle auto width toggle."""
        self._auto_width = checked
        self.width_spin.setEnabled(not checked)
        self.update_display()

    @staticmethod
    def _ml_variable_names(family: str) -> dict[str, str]:
        """Return the frozen Level-1 variable names for one stored ML family."""
        return {
            "raw_size": "D_s",
            "selected_diameter": SELECTED_DIAMETER_VARIABLE,
            "diameter_source": SELECTED_SOURCE_VARIABLE,
            "ml_size": f"D_s_{family}",
            "size_status": f"ml_status_{family}",
            "phase": f"ml_phase_{family}",
            "category": f"ml_source_class_{family}",
            "class_status": f"ml_class_status_{family}",
            "p_drops": f"ml_p_drops_{family}",
            "p_columns": f"ml_p_columns_{family}",
            "p_ice": f"ml_p_ice_{family}",
        }

    def _refresh_ml_families(self):
        """List families having any stored sizing or classification output."""
        variable_names = set(
            getattr(self._data_manager, "particle_variable_names", ())
        )
        previous_family = self.ml_family_combo.currentData()
        available = []
        for label, family in ML_FAMILIES:
            names = self._ml_variable_names(family)
            family_outputs = set(names.values()) - {"D_s", SELECTED_DIAMETER_VARIABLE, SELECTED_SOURCE_VARIABLE}
            if variable_names.intersection(family_outputs):
                available.append((label, family))

        self.ml_family_combo.blockSignals(True)
        self.ml_family_combo.clear()
        for label, family in available:
            self.ml_family_combo.addItem(label, family)
        if previous_family is not None:
            previous_index = self.ml_family_combo.findData(previous_family)
            if previous_index >= 0:
                self.ml_family_combo.setCurrentIndex(previous_index)
        self.ml_family_combo.setEnabled(bool(available))
        self.ml_family_combo.blockSignals(False)

        if available:
            self.ml_status_label.setText(
                f"Stored {self.ml_family_combo.currentText()} outputs; "
                "class scores are uncalibrated."
            )
        else:
            self.ml_status_label.setText("No stored ML outputs")

    def _selected_ml_family(self) -> Optional[str]:
        """Return the lowercase stored-output suffix for the selected family."""
        family = self.ml_family_combo.currentData()
        return str(family) if family is not None else None

    @staticmethod
    def _normalize_particle_code(value) -> str:
        """Normalize NetCDF character and numeric-ASCII codes for display."""
        if value is None or np.ma.is_masked(value):
            return "?"

        if isinstance(value, (bytes, np.bytes_)):
            code = value.decode("ascii", errors="replace")
        elif isinstance(value, (int, np.integer)):
            numeric = int(value)
            if numeric == 0:
                return "0"
            code = chr(numeric) if 32 <= numeric <= 126 else str(numeric)
        elif isinstance(value, (float, np.floating)):
            if np.isnan(value):
                return "?"
            numeric = int(value)
            if value == numeric and 32 <= numeric <= 126:
                code = chr(numeric)
            else:
                code = str(value)
        else:
            code = str(value)

        code = code.replace("\x00", "").strip()
        if not code or code.lower() in {"nan", "none"}:
            return "?"
        return code

    def _active_palette(self) -> tuple[dict[str, str], dict[str, str]]:
        """Return the color and label mappings for the active mode."""
        if self._color_mode == "Habit":
            return HABIT_COLORS, HABIT_LABELS
        if self._color_mode == "Reject code":
            return REJECT_CODE_COLORS, REJECT_CODE_LABELS
        if self._color_mode == "ML phase":
            return ML_PHASE_COLORS, ML_PHASE_LABELS
        if self._color_mode == "ML category":
            return ML_CATEGORY_COLORS, ML_CATEGORY_LABELS
        return {}, {}

    @staticmethod
    def _status_is_success(value) -> bool:
        """Return true only for an explicit finite zero status."""
        if value is None or np.ma.is_masked(value):
            return False
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return False
        return np.isfinite(numeric) and numeric == 0

    @staticmethod
    def _normalize_ml_class_code(value) -> str:
        """Normalize finite integral ML codes without legacy ASCII conversion."""
        if value is None or np.ma.is_masked(value):
            return "?"
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return "?"
        if not np.isfinite(numeric) or not numeric.is_integer():
            return "?"
        return str(int(numeric))

    @staticmethod
    def _array_value(values, index: int):
        """Safely read one value from an optional page-aligned array."""
        if values is None:
            return None
        flattened = np.asanyarray(values).reshape(-1)
        return flattened[index] if index < len(flattened) else None

    def _get_ml_color_codes(
        self,
        time_idx: int,
        page: int,
        page_size: int,
    ) -> tuple[Optional[np.ndarray], Optional[str]]:
        """Read status-gated page-aligned ML codes for the active color mode."""
        family = self._selected_ml_family()
        if family is None:
            return None, "No stored ML family is available; showing monochrome"

        names = self._ml_variable_names(family)
        class_key = "phase" if self._color_mode == "ML phase" else "category"
        required = (names[class_key], names["class_status"])
        available_names = set(self._data_manager.particle_variable_names)
        missing = [name for name in required if name not in available_names]
        if missing:
            return None, f"{', '.join(missing)} unavailable; showing monochrome"

        values = self._data_manager.get_particle_variable(
            names[class_key], time_idx, page=page, page_size=page_size
        )
        statuses = self._data_manager.get_particle_variable(
            names["class_status"], time_idx, page=page, page_size=page_size
        )
        if values is None or statuses is None:
            return None, f"{', '.join(required)} unavailable; showing monochrome"

        valid_codes = (
            set(ML_PHASE_LABELS)
            if self._color_mode == "ML phase"
            else set(ML_CATEGORY_LABELS)
        )
        flat_values = np.asanyarray(values).reshape(-1)
        flat_statuses = np.asanyarray(statuses).reshape(-1)
        codes = []
        for index, raw_value in enumerate(flat_values):
            status = flat_statuses[index] if index < len(flat_statuses) else None
            code = self._normalize_ml_class_code(raw_value)
            if not self._status_is_success(status) or code not in valid_codes:
                code = "0"
            codes.append(code)
        return np.asarray(codes, dtype=object), None

    def _colorize_particle_image(
        self,
        img_data: np.ndarray,
        lengths,
        codes,
    ) -> tuple[np.ndarray, list[str]]:
        """Tint zero-valued particle pixels while preserving a white background."""
        image = np.asarray(img_data)
        rgb = np.ones((*image.shape, 3), dtype=float)
        palette, _ = self._active_palette()
        raw_codes = [] if codes is None else list(np.asarray(codes).reshape(-1))
        normalized_codes = []
        slice_start = 0

        for particle_idx, length in enumerate(lengths):
            slice_end = min(slice_start + int(length), image.shape[0])
            raw_code = raw_codes[particle_idx] if particle_idx < len(raw_codes) else None
            code = self._normalize_particle_code(raw_code)
            normalized_codes.append(code)

            segment = image[slice_start:slice_end]
            particle_pixels = segment == 0
            rgb_segment = rgb[slice_start:slice_end]
            rgb_segment[particle_pixels] = to_rgb(palette.get(code, UNKNOWN_COLOR))
            slice_start = slice_end

        if slice_start < image.shape[0]:
            trailing = image[slice_start:]
            rgb_segment = rgb[slice_start:]
            rgb_segment[trailing == 0] = to_rgb(UNKNOWN_COLOR)

        return rgb, normalized_codes

    @staticmethod
    def _format_numeric(value, decimals: int = 3) -> str:
        """Format one finite scalar or return an em dash."""
        if value is None or np.ma.is_masked(value):
            return "—"
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return "—"
        if not np.isfinite(numeric):
            return "—"
        return f"{numeric:.{decimals}f}"

    @classmethod
    def _format_status(cls, value) -> str:
        """Format an explicit ML status without implying missing means success."""
        if value is None or np.ma.is_masked(value):
            return "Unavailable"
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return f"Failed ({value})"
        if not np.isfinite(numeric):
            return "Failed (non-finite)"
        if numeric.is_integer():
            code = int(numeric)
            meaning = ML_STATUS_LABELS.get(code)
            if meaning is not None:
                return f"{meaning} ({code})"
        code = int(numeric) if numeric.is_integer() else numeric
        return f"Failed ({code})"

    def _classification_text(self, value, status, labels) -> str:
        """Return a categorical result only when its class status succeeded."""
        if status is None or np.ma.is_masked(status):
            return "Unavailable"
        if not self._status_is_success(status):
            return "Unknown"
        if value is None or np.ma.is_masked(value):
            return "Unavailable"
        code = self._normalize_ml_class_code(value)
        return labels.get(code, "Unknown")

    def _diameter_source_text(self, value, selected_diameter) -> str:
        """Describe the stored processing diameter without inventing a fallback."""
        if self._format_numeric(selected_diameter) == "—" or value is None or np.ma.is_masked(value):
            return "Unavailable"
        code = self._normalize_ml_class_code(value)
        return ML_DIAMETER_SOURCE_LABELS.get(code, "Unknown")

    def _build_detail_rows(self, row_specs: list[dict], time_idx: int) -> list[list[str]]:
        """Build formatted table rows from exact page-aligned stored variables."""
        family = self._selected_ml_family()
        if family is None:
            return []

        names = self._ml_variable_names(family)
        available = set(self._data_manager.particle_variable_names)
        if SELECTED_DIAMETER_VARIABLE not in available:
            names["selected_diameter"] = LEGACY_SELECTED_DIAMETER_VARIABLE
            names["diameter_source"] = LEGACY_SELECTED_SOURCE_VARIABLE
        detail_rows = []
        for row_spec in row_specs:
            page = row_spec["page"]
            page_size = self._images_per_panel
            arrays = {
                key: (
                    self._data_manager.get_particle_variable(
                        variable_name,
                        time_idx,
                        page=page,
                        page_size=page_size,
                    )
                    if variable_name in available
                    else None
                )
                for key, variable_name in names.items()
            }

            for index, source_row in enumerate(row_spec["record_ids"]):
                raw_size = self._array_value(arrays["raw_size"], index)
                ml_size = self._array_value(arrays["ml_size"], index)
                selected_diameter = self._array_value(arrays["selected_diameter"], index)
                diameter_source = self._array_value(arrays["diameter_source"], index)
                size_status = self._array_value(arrays["size_status"], index)
                class_status = self._array_value(arrays["class_status"], index)
                phase = self._array_value(arrays["phase"], index)
                category = self._array_value(arrays["category"], index)
                class_success = self._status_is_success(class_status)

                detail_rows.append([
                    str(int(source_row) + 1),
                    self._format_numeric(raw_size),
                    (
                        self._format_numeric(ml_size)
                        if self._status_is_success(size_status)
                        else "—"
                    ),
                    self._format_numeric(selected_diameter),
                    self._diameter_source_text(diameter_source, selected_diameter),
                    self._format_status(size_status),
                    self._classification_text(
                        phase, class_status, ML_PHASE_LABELS
                    ),
                    self._classification_text(
                        category, class_status, ML_CATEGORY_LABELS
                    ),
                    (
                        self._format_numeric(
                            self._array_value(arrays["p_drops"], index), 4
                        )
                        if class_success else "—"
                    ),
                    (
                        self._format_numeric(
                            self._array_value(arrays["p_columns"], index), 4
                        )
                        if class_success else "—"
                    ),
                    (
                        self._format_numeric(
                            self._array_value(arrays["p_ice"], index), 4
                        )
                        if class_success else "—"
                    ),
                    self._format_status(class_status),
                ])
        return detail_rows

    def _populate_details_table(self, row_specs: list[dict], time_idx: int):
        """Fill the optional table with the displayed records' stored outputs."""
        if not self.details_cb.isChecked():
            return
        rows = self._build_detail_rows(row_specs, time_idx)
        self.ml_details_table.setUpdatesEnabled(False)
        self.ml_details_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                self.ml_details_table.setItem(
                    row, column, QTableWidgetItem(value)
                )
        self.ml_details_table.setUpdatesEnabled(True)
                
    def update_display(self):
        """Update particle image display."""
        # Table items are replaced on redraw. A selected table index must not
        # silently become a different source record while keeping its old label.
        self.ml_details_table.clearSelection()
        self.ml_details_table.setCurrentCell(-1, -1)
        family = self._selected_ml_family()
        self.ml_status_label.setText(
            f"Stored {self.ml_family_combo.currentText()} outputs; class scores are uncalibrated."
            if family is not None else "No stored ML outputs"
        )
        if not self._data_manager.is_loaded:
            self.canvas.clear()
            self.canvas.refresh()
            self.ml_details_table.setRowCount(0)
            return
            
        time_idx = self._data_manager.current_time_idx
        
        # Get total particle count for this time step
        _, count = self._data_manager.get_particle_indices_for_time(time_idx)
        
        if count == 0:
            self.canvas.clear()
            ax = self.canvas.axes
            ax.text(0.5, 0.5, 'No particles in this time step', 
                   transform=ax.transAxes, ha='center', va='center')
            self.panel_label.setText("Panel 0 of 0")
            self.ml_details_table.setRowCount(0)
            self.canvas.refresh()
            return
            
        # Calculate total particles per window page
        particles_per_page = self._images_per_panel * self._rows_per_window
        total_pages = (count + particles_per_page - 1) // particles_per_page
        self._current_panel = min(self._current_panel, total_pages - 1)
        
        # Prepare data for all rows
        row_data = []
        row_specs = []
        color_variable = COLOR_VARIABLES[self._color_mode]
        self._color_unavailable_message = None
        
        for r in range(self._rows_per_window):
             # "Page" for fetching is relative to the start of this window
             # But the DataManager accepts page/page_size. 
             # Simpler to calculate start index and fetch custom range, 
             # but API is get_stitched_particle_image(idx, page, page_size).
             # So we can calculate the "virtual page" index if page_size is fixed per row.
             # Virtual page = (window_page * n_rows) + r
             
             virtual_page = (self._current_panel * self._rows_per_window) + r
             
             img_data, lengths = self._data_manager.get_stitched_particle_image(
                time_idx, page=virtual_page, page_size=self._images_per_panel
             )

             record_ids = self._data_manager.get_particle_row_indices(
                 time_idx,
                 page=virtual_page,
                 page_size=self._images_per_panel,
             )

             codes = None
             if self._color_mode in {"ML phase", "ML category"}:
                 codes, unavailable_message = self._get_ml_color_codes(
                     time_idx,
                     page=virtual_page,
                     page_size=self._images_per_panel,
                 )
                 if unavailable_message and self._color_unavailable_message is None:
                     self._color_unavailable_message = unavailable_message
             elif color_variable is not None:
                 codes = self._data_manager.get_particle_variable(
                     color_variable,
                     time_idx,
                     page=virtual_page,
                     page_size=self._images_per_panel,
                 )
             
             if img_data is not None:
                 row_data.append((img_data, lengths, codes, record_ids))
                 row_specs.append({"page": virtual_page, "record_ids": record_ids})
        
        self.display_stitched_rows(row_data, total_pages, count)
        self._populate_details_table(row_specs, time_idx)
        
    @staticmethod
    def _format_record_ids(record_ids) -> str:
        """Compactly format exact source rows as one-based file record IDs."""
        display_ids = [int(value) + 1 for value in np.asarray(record_ids).reshape(-1)]
        if not display_ids:
            return "none"
        if len(display_ids) == 1:
            return str(display_ids[0])
        if np.all(np.diff(display_ids) == 1):
            return f"{display_ids[0]}-{display_ids[-1]}"
        if len(display_ids) <= 8:
            return ", ".join(str(value) for value in display_ids)
        leading = ", ".join(str(value) for value in display_ids[:4])
        trailing = ", ".join(str(value) for value in display_ids[-2:])
        return f"{leading}, …, {trailing} ({len(display_ids)} records)"

    def display_stitched_rows(self, row_data: list, total_pages: int, total_particles: int):
        """Display rows using exact one-based source-record labels."""
        self.canvas.clear()
        
        if not row_data:
            self.canvas.refresh()
            return
            
        n_rows = len(row_data)
        
        # Use subplots
        self.canvas.clear() # clear axes ref
        self.canvas.fig.clf()
        axes = self.canvas.fig.subplots(n_rows, 1, squeeze=False)
        # Squeeze=False ensures axes is always 2D array [row][col]
        
        # Determine maximum width (slices) across all rows
        max_slices = 0
        if row_data:
            max_slices = max(img_data.shape[0] for img_data, _, _, _ in row_data)
        
        # Consistent Scaling Logic:
        # To keep scale consistent among windows, we shouldn't shrink the x-range 
        # (zoom in) just because the current window has short strips.
        # We maintain a reference width that only grows.
        
        # Initialize if needed (start small to allow maximizing zoom initially)
        if not hasattr(self, '_min_view_width'):
            self._min_view_width = 100
            
        # Update view width if current data needs more space (Auto Mode)
        if self._auto_width:
            self._min_view_width = max(self._min_view_width, max_slices)
            current_width = self._min_view_width
            # Update spinner to reflect current auto width (optional, but good feedback)
            self.width_spin.blockSignals(True)
            self.width_spin.setValue(int(current_width))
            self.width_spin.blockSignals(False)
        else:
            current_width = self._manual_width
        
        start_global = self._current_panel * (self._images_per_panel * self._rows_per_window)
        
        # Get all particle times for this time step (precise)
        time_idx = self._data_manager.current_time_idx
        particle_times = self._data_manager.get_particle_times(time_idx)
        
        # Fallback time if precise times unavailable
        t_val = self._data_manager.time[time_idx]

        displayed_codes = []
        metadata_unavailable = False
        
        for i, (img_data, lengths, codes, record_ids) in enumerate(row_data):
            ax = axes[i][0]
            
            # Align plot to the left (West)
            ax.set_anchor('W')
            
            # Transpose for correct orientation (Slice on X, Diode on Y)
            # img_data is (Slice, Diode). We want Slice horizontal.
            if self._color_mode == "Monochrome" or codes is None:
                ax.imshow(
                    img_data.T,
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                    aspect="equal",
                    origin="lower",
                    interpolation="nearest",
                )
                metadata_unavailable |= self._color_mode != "Monochrome"
            else:
                color_image, row_codes = self._colorize_particle_image(
                    img_data, lengths, codes
                )
                ax.imshow(
                    np.transpose(color_image, (1, 0, 2)),
                    aspect="equal",
                    origin="lower",
                    interpolation="nearest",
                )
                for code in row_codes:
                    if code not in displayed_codes:
                        displayed_codes.append(code)
            # interpolation='nearest' prevents blurry edges
            
            # Enforce common x-limit to ensure consistent scale
            ax.set_xlim(0, current_width)
            
            # Add separators
            if self._show_dividers and len(lengths) > 0:
                positions = np.cumsum(lengths)
                if len(positions) > 1:
                    positions = positions[:-1]
                    for pos in positions:
                        ax.axvline(x=pos - 0.5, color='blue', linestyle='--', linewidth=0.8, alpha=0.7)
            
            # Add a label tied to the exact page-aligned source records.
            row_start = start_global + i * self._images_per_panel
            ax.set_ylabel("Diode")
            if i == n_rows - 1:
                ax.set_xlabel("Slice")
            else:
                 ax.set_xticks([]) # Hide x ticks for inner plots
            
            # User requested: "Time in second to the left title... followed by particle number in red"
            # Update: "add ns to the second... particle number combined... font color in red"
            
            # Get precise time for the first particle in this row if available
            row_time = t_val
            if len(particle_times) > row_start:
                row_time = particle_times[row_start]
            
            combined_label = (
                f"Time: {row_time:.6f}s Records: "
                f"{self._format_record_ids(record_ids)}"
            )
            
            ax.text(0.0, 1.02, combined_label, transform=ax.transAxes, 
                   fontsize=10, color='red', ha='left', va='bottom', fontweight='bold')
        
        displayed_record_ids = np.concatenate([
            np.asarray(record_ids, dtype=int).reshape(-1)
            for _, _, _, record_ids in row_data
        ])
        self.canvas.fig.suptitle(
            f"Particle records {self._format_record_ids(displayed_record_ids)}"
        )
        
        # Update panel label
        self.panel_label.setText(f"Window {self._current_panel + 1} of {total_pages}")

        bottom_margin = 0.02
        if displayed_codes:
            palette, labels = self._active_palette()
            handles = [
                Patch(
                    facecolor=palette.get(code, UNKNOWN_COLOR),
                    edgecolor="black",
                    label=f"{code}: {labels.get(code, 'Unknown')}",
                )
                for code in displayed_codes
            ]
            ncols = min(4, len(handles))
            legend_rows = (len(handles) + ncols - 1) // ncols
            bottom_margin = 0.045 + 0.035 * legend_rows
            self.canvas.fig.legend(
                handles=handles,
                loc="lower left",
                bbox_to_anchor=(0.05, 0.005),
                ncols=ncols,
                fontsize=8,
                frameon=False,
            )
        elif metadata_unavailable:
            variable_name = COLOR_VARIABLES[self._color_mode]
            unavailable_message = self._color_unavailable_message
            if unavailable_message is None:
                unavailable_message = (
                    f"{variable_name} unavailable; showing monochrome"
                )
            self.canvas.fig.text(
                0.5,
                0.01,
                unavailable_message,
                ha="center",
                va="bottom",
                fontsize=9,
                color="dimgray",
            )
            bottom_margin = 0.06

        self.canvas.fig.tight_layout(rect=(0, bottom_margin, 1, 0.95))
        self.canvas.refresh()
