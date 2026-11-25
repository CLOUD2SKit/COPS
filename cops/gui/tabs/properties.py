import logging

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QTreeWidget, QTreeWidgetItem, QHeaderView,
    QPushButton, QHBoxLayout, QMenu, QLabel, QComboBox
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QColor, QBrush
import xarray as xr
import numpy as np

logger = logging.getLogger(__name__)


class PropertiesTab(QWidget):
    """
    Tab to display comprehensive file properties using a foldable tree structure.
    Shows Dimensions, Variables (with attributes), Global Attributes, and nested Groups.
    Includes a dropdown combo box for quick group selection.
    """
    
    # Colors for active group highlighting (dark blue bg, white text — works in dark mode)
    ACTIVE_BG = QColor(30, 80, 160)        # Dark blue background
    ACTIVE_FG = QColor(255, 255, 255)      # White text
    
    def __init__(self, data_manager):
        super().__init__()
        self._data_manager = data_manager
        self._is_expanded = False
        self._available_groups = []  # List of (path, label) tuples
        self._data_manager.data_loaded.connect(self._on_data_loaded)
        self._setup_ui()
        
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Top row: controls + group selector
        top_layout = QHBoxLayout()
        
        # Expand/Collapse toggle (left)
        self.toggle_btn = QPushButton("Expand All")
        self.toggle_btn.setMaximumWidth(100)
        self.toggle_btn.clicked.connect(self._toggle_expand)
        top_layout.addWidget(self.toggle_btn)
        
        # Group selector
        top_layout.addWidget(QLabel("Active Group:"))
        
        self.group_combo = QComboBox()
        self.group_combo.setMinimumWidth(200)
        self.group_combo.setToolTip("Select which data group to load")
        self.group_combo.currentIndexChanged.connect(self._on_group_combo_changed)
        top_layout.addWidget(self.group_combo, stretch=1)
        
        # Active group info label
        self.info_label = QLabel("Active Group: None")
        self.info_label.setStyleSheet("font-style: italic; margin-left: 10px;")
        top_layout.addWidget(self.info_label)
        
        layout.addLayout(top_layout)
        
        # Tree widget for hierarchical data
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Item", "Value / details"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setAlternatingRowColors(True)
        
        # Use teal for row selection, distinct from the dark blue active group highlight
        self.tree.setStyleSheet("""
            QTreeWidget::item:selected {
                background-color: rgb(0, 128, 128);
                color: white;
            }
        """)
        
        # Enable context menu (keep as alternative)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_context_menu)
        
        layout.addWidget(self.tree)

    def _on_data_loaded(self, filename: str):
        """Handle data loaded event — scan groups and update UI."""
        self._scan_groups()
        self._update_combo()
        self.update_info()
    
    def _scan_groups(self):
        """Scan the NetCDF file for all valid data groups."""
        self._available_groups = []
        
        filepath = self._data_manager.filepath
        if not filepath:
            return
            
        try:
            import netCDF4
            with netCDF4.Dataset(str(filepath), 'r') as root:
                self._walk_groups(root, "")
        except Exception:
            pass
    
    def _walk_groups(self, group_obj, prefix):
        """Recursively find groups that contain data variables."""
        for gname, subgroup in group_obj.groups.items():
            path = f"{prefix}/{gname}" if prefix else gname
            
            # Check if this group has data variables (not just metadata)
            has_data = len(subgroup.variables) > 0
            
            if has_data:
                # Create a descriptive label
                n_vars = len(subgroup.variables)
                n_dims = len(subgroup.dimensions)
                label = f"{path}  ({n_vars} vars, {n_dims} dims)"
                self._available_groups.append((path, label))
            
            # Recurse into subgroups
            self._walk_groups(subgroup, path)
    
    def _update_combo(self):
        """Update the combo box with available groups."""
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        
        current_group = self._data_manager.group_name
        selected_idx = 0
        
        for i, (path, label) in enumerate(self._available_groups):
            self.group_combo.addItem(label, userData=path)
            if path == current_group:
                selected_idx = i
        
        if self._available_groups:
            self.group_combo.setCurrentIndex(selected_idx)
        
        self.group_combo.blockSignals(False)
    
    def _on_group_combo_changed(self, index: int):
        """Handle group selection from combo box."""
        if index < 0 or index >= len(self._available_groups):
            return
            
        group_path = self._available_groups[index][0]
        current_group = self._data_manager.group_name
        
        if group_path == current_group:
            return  # Already active
        
        self._set_active_group(group_path)

    def update_info(self):
        """Update display with current dataset info."""
        # Save expansion state before clearing
        expanded_paths = self._get_expanded_paths()
        
        self.tree.clear()
        
        if not self._data_manager.is_loaded:
            self.info_label.setText("Active Group: None")
            return
        
        # Update active group info label
        grp = self._data_manager.group_name or "Root/Default"
        self.info_label.setText(f"Active: {grp}  (Select from Dropdown or Right-Click group to Activate)")
            
        filepath = self._data_manager.filepath
        if not filepath:
            return

        try:
            import netCDF4
            
            root_item = QTreeWidgetItem(self.tree, [f"File: {self._data_manager.filename}", str(filepath)])
            root_item.setExpanded(True)
            
            # Open once and traverse
            active_group = self._data_manager.group_name
            with netCDF4.Dataset(str(filepath), 'r') as nc:
                self._populate_group(root_item, nc, active_group=active_group)
            
            # Restore per-node expansion state
            if expanded_paths:
                self._restore_expanded_paths(expanded_paths)
            
        except ImportError:
             QTreeWidgetItem(self.tree, ["Error", "netCDF4 library not found"])
        except Exception as e:
            QTreeWidgetItem(self.tree, ["Error reading file structure", str(e)])
            import traceback
            traceback.print_exc()

    def _get_expanded_paths(self):
        """Collect paths of all expanded tree items."""
        expanded = set()
        
        def _walk(item, path=""):
            label = item.text(0)
            current = f"{path}/{label}" if path else label
            if item.isExpanded():
                expanded.add(current)
            for i in range(item.childCount()):
                _walk(item.child(i), current)
        
        for i in range(self.tree.topLevelItemCount()):
            _walk(self.tree.topLevelItem(i))
        
        return expanded
    
    def _restore_expanded_paths(self, expanded_paths):
        """Restore expansion state from saved paths."""
        def _walk(item, path=""):
            label = item.text(0)
            current = f"{path}/{label}" if path else label
            if current in expanded_paths:
                item.setExpanded(True)
            for i in range(item.childCount()):
                _walk(item.child(i), current)
        
        for i in range(self.tree.topLevelItemCount()):
            _walk(self.tree.topLevelItem(i))

    def _populate_group(self, parent_item, group_obj, group_path="", active_group=None):
        """Recursively populate group info using netCDF4 object."""
        
        try:
            # 1. Dimensions
            if group_obj.dimensions:
                dim_root = QTreeWidgetItem(parent_item, ["Dimensions", f"{len(group_obj.dimensions)}"])
                for dname, dim in group_obj.dimensions.items():
                    info = f"{dim.size}"
                    if dim.isunlimited():
                         info += " (unlimited)"
                    QTreeWidgetItem(dim_root, [str(dname), info])
            
            # 2. Global Attributes
            attrs = group_obj.ncattrs()
            if attrs:
                attr_root = QTreeWidgetItem(parent_item, ["Global Attributes", f"{len(attrs)}"])
                for k in attrs:
                    try:
                        v = group_obj.getncattr(k)
                        self._add_attribute(attr_root, k, v)
                    except Exception:
                        logger.debug("Could not display global attribute %s", k, exc_info=True)
                    
            # 3. Variables
            if group_obj.variables:
                var_root = QTreeWidgetItem(parent_item, ["Variables", f"{len(group_obj.variables)}"])
                
                sorted_vars = sorted(group_obj.variables.items(), key=lambda x: x[0])
                
                for vname, var in sorted_vars:
                    dims_str = ", ".join(map(str, var.dimensions))
                    dtype_str = str(var.dtype)
                    info = f"{dtype_str} ({dims_str})"
                    v_item = QTreeWidgetItem(var_root, [str(vname), info])
                    
                    v_attrs = var.ncattrs()
                    for k in v_attrs:
                        try:
                             val = var.getncattr(k)
                             self._add_attribute(v_item, k, val)
                        except Exception:
                            logger.debug("Could not display attribute %s for variable %s", k, vname, exc_info=True)

            # 4. Sub-groups
            if group_obj.groups:
                 group_root = QTreeWidgetItem(parent_item, ["Groups", f"{len(group_obj.groups)}"])
                 group_root.setExpanded(True)
                 for gname, subgroup in group_obj.groups.items():
                     sub_path = f"{group_path}/{gname}" if group_path else gname
                     
                     g_item = QTreeWidgetItem(group_root, [str(gname), "Group"])
                     
                     # Highlight if this is the active group
                     if active_group and sub_path == active_group:
                         self._highlight_item(g_item)
                     
                     # Recurse
                     self._populate_group(g_item, subgroup, 
                                          group_path=sub_path, 
                                          active_group=active_group)
                     
        except Exception as e:
            QTreeWidgetItem(parent_item, ["Error reading group content", str(e)])

    def _highlight_item(self, item):
        """Apply active-group highlighting to a tree item."""
        bold_font = QFont()
        bold_font.setBold(True)
        item.setFont(0, bold_font)
        item.setFont(1, bold_font)
        item.setForeground(0, QBrush(self.ACTIVE_FG))
        item.setBackground(0, QBrush(self.ACTIVE_BG))
        item.setBackground(1, QBrush(self.ACTIVE_BG))
        item.setText(1, "Group ★ Active")
    
    def _add_attribute(self, parent, key, value):
        """Helper to safely add attribute text."""
        try:
            val_str = str(value)
            display_val = val_str
            if len(display_val) > 200:
                display_val = display_val[:200] + "..."
            QTreeWidgetItem(parent, [str(key), display_val])
        except Exception:
            logger.debug("Could not display attribute %s", key, exc_info=True)
            QTreeWidgetItem(parent, [str(key), "<error displaying value>"])

    def _toggle_expand(self):
        """Toggle between expand all and collapse all."""
        self._is_expanded = not self._is_expanded
        if self._is_expanded:
            self.tree.expandAll()
            self.toggle_btn.setText("Collapse All")
        else:
            self.tree.collapseAll()
            root = self.tree.topLevelItem(0)
            if root:
                root.setExpanded(True)
            self.toggle_btn.setText("Expand All")

    def _show_context_menu(self, position):
        """Show context menu for group selection (alternative to combo box)."""
        item = self.tree.itemAt(position)
        if not item:
            return
            
        # Check if item represents a group
        if not item.text(1).startswith("Group"):
            return
            
        # Reconstruct path
        path_parts = []
        curr = item
        while curr:
            t0 = curr.text(0)
            t1 = curr.text(1)
            
            if t1.startswith("Group"):
                path_parts.insert(0, t0)
            elif t0.startswith("File:"):
                break
                
            curr = curr.parent()
            
        if not path_parts:
            return
            
        group_path = "/".join(path_parts)
        
        current_group = self._data_manager.group_name
        is_active = (current_group == group_path)
        
        menu = QMenu()
        action_text = f"★ Active: {group_path}" if is_active else f"Set '{group_path}' as Active Group"
        action = menu.addAction(action_text)
        
        if is_active:
            action.setEnabled(False)
        else:
            action.triggered.connect(lambda: self._set_active_group(group_path))
            
        menu.exec(self.tree.viewport().mapToGlobal(position))
        
    def _set_active_group(self, group_path):
        """Set the active data group."""
        if not self._data_manager.filepath:
            return
        
        # Capture filepath as string before queueing - load_file's close() resets _filepath
        fp = str(self._data_manager.filepath)
        
        # Trigger reload with specific group
        # Using QTimer to allow menu to close smoothly before potentially heavy reload
        QTimer.singleShot(10, lambda: self._data_manager.load_file(fp, group=group_path))
