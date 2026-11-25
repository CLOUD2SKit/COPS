# cops/gui/data_manager.py
"""
Data Manager for COPS Browser GUI

Handles loading and caching of COPS Level-2 data from NetCDF files.
Provides signals for data changes and manages current time index.
"""

import logging
from typing import Optional
import numpy as np
import xarray as xr
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

logger = logging.getLogger(__name__)


class DataManager(QObject):
    """
    Manages COPS output data for the GUI application.
    
    Signals:
        data_loaded: Emitted when a new file is loaded successfully
        time_changed: Emitted when the current time index changes
        time_range_changed: Emitted when the time range selection changes
    """
    
    # Signals
    data_loaded = pyqtSignal(str)  # Emits filename
    time_changed = pyqtSignal(int)  # Emits new time index
    time_range_changed = pyqtSignal(int, int)  # Emits (start_idx, end_idx)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # Data storage
        self._ds_level2: Optional[xr.Dataset] = None
        self._ds_level1: Optional[xr.Dataset] = None
        self._ds_core: Optional[xr.Dataset] = None
        self._ds_header: Optional[xr.Dataset] = None
        self._filepath: Optional[Path] = None
        self._group_name: Optional[str] = None
        self._parent_group_name: Optional[str] = None
        
        # Current state
        self._current_time_idx: int = 0
        self._time_range: tuple = (0, 0)  # (start_idx, end_idx)
        
    @property
    def is_loaded(self) -> bool:
        """Check if data is loaded."""
        return self._ds_level2 is not None or self._ds_level1 is not None
    
    @property
    def filepath(self) -> Optional[Path]:
        """Get current file path."""
        return self._filepath
    
    @property
    def filename(self) -> str:
        """Get current filename."""
        return self._filepath.name if self._filepath else ""
    
    @property
    def group_name(self) -> Optional[str]:
        """Get current group name."""
        return self._group_name
    
    @property
    def ds(self) -> Optional[xr.Dataset]:
        """Get the Level-2 dataset."""
        return self._ds_level2

    @property
    def time_start_date(self) -> Optional[str]:
        """Get the UTC start date associated with relative time values."""
        if self._ds_level2 is not None:
            for name in ('time', 'time_sec', 'segment'):
                if name in self._ds_level2.dims:
                    start_date = (
                        self._ds_level2[name].attrs.get('start_date')
                        if name in self._ds_level2.variables else None
                    ) or self._ds_level2.attrs.get('start_date')
                    return str(start_date) if start_date else None

        if self._ds_level1 is not None:
            for name in ('time_sec', 'image_sec'):
                if name in self._ds_level1.variables:
                    start_date = (
                        self._ds_level1[name].attrs.get('start_date')
                        or self._ds_level1.attrs.get('start_date')
                    )
                    return str(start_date) if start_date else None
        return None
    
    @property
    def time(self) -> Optional[np.ndarray]:
        """Get time coordinate array."""
        if self._ds_level2 is not None:
            # Check various time dimension names
            for dim in ['time', 'time_sec', 'segment']:
                if dim in self._ds_level2.dims:
                    if dim in self._ds_level2.coords:
                        return self._ds_level2[dim].values
                    else:
                        return np.arange(self._ds_level2.sizes[dim])
        
        if self._ds_level1 is not None:
             ts_var = None
             if 'time_sec' in self._ds_level1:
                 ts_var = self._ds_level1['time_sec']
             elif 'image_sec' in self._ds_level1:
                 ts_var = self._ds_level1['image_sec']
             
             if ts_var is not None:
                times = ts_var.values
                if len(times) == 0:
                    return np.array([])
                    
                # Create 1Hz time array
                min_t = np.floor(times.min())
                max_t = np.ceil(times.max())
                if max_t < min_t:
                    return np.array([])
                return np.arange(min_t, max_t + 1)
            
        return None
    
    @property
    def time_dim(self) -> Optional[str]:
        """Get the name of the time dimension."""
        if self._ds_level2 is not None:
            for dim in ['time', 'time_sec', 'segment']:
                if dim in self._ds_level2.dims:
                    return dim
        elif self._ds_level1 is not None:
            return 'time_sec' # Synthetic
            
        return None
    
    @property
    def n_times(self) -> int:
        """Get number of time periods."""
        if self.time is None:
            return 0
        return len(self.time)
    
    @property
    def current_time_idx(self) -> int:
        """Get current time index."""
        return self._current_time_idx
    
    @current_time_idx.setter
    def current_time_idx(self, value: int):
        """Set current time index."""
        if self.time is None:
            return
        # Clamp to valid range
        value = max(0, min(value, self.n_times - 1))
        if value != self._current_time_idx:
            self._current_time_idx = value
            self.time_changed.emit(value)
    
    @property
    def time_range(self) -> tuple:
        """Get current time range (start_idx, end_idx)."""
        return self._time_range
    
    def set_time_range(self, start_idx: int, end_idx: int):
        """Set time range for analysis."""
        if self.time is None:
            return
        start_idx = max(0, min(start_idx, self.n_times - 1))
        end_idx = max(start_idx + 1, min(end_idx, self.n_times))
        if (start_idx, end_idx) != self._time_range:
            self._time_range = (start_idx, end_idx)
            self.time_range_changed.emit(start_idx, end_idx)
    
    def reset_time_range(self):
        """Reset time range to full extent."""
        if self.time is not None:
            self.set_time_range(0, self.n_times)
    
    def load_file(self, filepath: str, group: Optional[str] = None) -> bool:
        """
        Load a COPS output NetCDF file.
        
        Parameters
        ----------
        filepath : str
            Path to the NetCDF file
        group : str, optional
            Group name within the file (e.g., '2DS-V/level-2')
            
        Returns
        -------
        bool
            True if loading was successful
        """
        try:
            # Close existing data first
            self.close()
            
            self._filepath = Path(filepath)
            self._group_name = group
            
            # Load the main dataset (Level-2 or Level-1 fallback)
            main_ds = None
            if group:
                main_ds = xr.open_dataset(filepath, group=group, decode_times=False)
                self._group_name = group
            else:
                # Try to auto-detect the group
                import netCDF4 as nc
                with nc.Dataset(filepath, 'r') as root:
                    # Priority 1: Level-2
                    for grp_name in root.groups:
                        grp = root.groups[grp_name]
                        for level_name in ['level2', 'level-2']:
                            if level_name in grp.groups:
                                self._group_name = f"{grp_name}/{level_name}"
                                break
                        if self._group_name:
                            break
                    
                    # Priority 2: Level-1 (if no Level-2 found)
                    if not self._group_name:
                         for grp_name in root.groups:
                            grp = root.groups[grp_name]
                            for level_name in ['level1', 'level-1', 'L1', 'level-1b', 'core']:
                                if level_name in grp.groups:
                                    self._group_name = f"{grp_name}/{level_name}"
                                    break
                            if self._group_name:
                                break

                if self._group_name:
                    main_ds = xr.open_dataset(filepath, group=self._group_name, decode_times=False)
                else:
                    # Try loading from root
                    main_ds = xr.open_dataset(filepath, decode_times=False)

            # Classify the main dataset
            if main_ds is not None:
                # Check for Level-2 characteristics (Time dimension)
                is_l2 = False
                for tdim in ['time', 'time_sec', 'segment']:
                    if tdim in main_ds.dims or (tdim in main_ds.coords and main_ds[tdim].ndim==1):
                        is_l2 = True
                        break
                
                if is_l2:
                    self._ds_level2 = main_ds
                    self._ds_level1 = None # Ensure L1 is cleared if L2 is loaded
                    
                    # Deduce parent for L1/Core
                    if self._group_name:
                        parts = self._group_name.split('/')
                        if len(parts) > 1:
                            self._parent_group_name = parts[0]
                        else:
                            self._parent_group_name = None
                    else:
                        self._parent_group_name = None # Root is L2
                    
                    # Attempt to load siblings
                    self._load_auxiliary_data(filepath, self._parent_group_name)

                else:
                    # Assume it is Level-1 or Core (Particle dimension)
                    # Check for particle dim OR common core variables
                    is_l1_core = False
                    
                    # 1. Dimension Check
                    for pdim in ['particle', 'particle_index', 'index', 'event', 'buffer', 'Images']:
                        if pdim in main_ds.dims:
                            is_l1_core = True
                            break
                    
                    # 2. Variable Check (if dim check failed)
                    if not is_l1_core:
                         core_vars = ['image', 'slice', 'c_image', 'raw_image', 'image_sec', 'image_ns']
                         if any(v in main_ds for v in core_vars):
                             is_l1_core = True

                    if is_l1_core:
                        self._ds_level1 = main_ds
                        self._ds_level2 = None # No L2 available
                        
                        # Set header/pixels for image processing
                        diode_count = None
                        
                        # A. Check dimensions first (most reliable if present)
                        if 'diode' in self._ds_level1.sizes:
                            diode_count = self._ds_level1.sizes['diode']
                        
                        # B. Check for 'pixels' variable (could be vector)
                        if diode_count is None:
                            p_var = None
                            if 'pixels' in self._ds_level1:
                                p_var = self._ds_level1['pixels']
                            
                            # Try parent group
                            if p_var is None and self._group_name:
                               parts = self._group_name.split('/')
                               if len(parts) > 1:
                                   parent_grp = parts[0]
                                   try:
                                       with xr.open_dataset(filepath, group=parent_grp, decode_times=False) as pds:
                                           if 'pixels' in pds:
                                               val = pds['pixels'].values
                                               if np.ndim(val) > 0:
                                                   diode_count = len(val)
                                               else:
                                                   diode_count = int(val)
                                   except Exception:
                                       pass
                            
                            if diode_count is None and p_var is not None:
                                val = p_var.values
                                if np.ndim(val) > 0:
                                    diode_count = len(val)
                                else:
                                    diode_count = int(val)
                        
                        # C. Default fallback
                        if diode_count is None:
                            # Standard for 2DS/HVPS if not specified
                            diode_count = 128
                            
                        # Assign simple scalar to 'pixels'
                        self._ds_level1['pixels'] = int(diode_count)
                        
                        self._ds_header = self._ds_level1

                        # Try to load separate Core if available
                        if self._group_name:
                             parts = self._group_name.split('/')
                             if len(parts) > 1:
                                 parent = parts[0]
                                 self._load_auxiliary_data(filepath, parent, skip_l1=True)
                             elif 'level-1' in self._group_name:
                                 self._load_auxiliary_data(filepath, None, skip_l1=True)
                        else:
                             self._load_auxiliary_data(filepath, None, skip_l1=True)

                        # Logic to handle "Core-Only" files where root IS the core data
                        # If we have ds_level1 (the main loaded ds) but no ds_core...
                        if self._ds_core is None and self._ds_level1 is not None:
                            # Check if ds_level1 has core-like variables ('image', 'slice', 'c_image' etc)
                            core_vars = ['image', 'slice', 'c_image', 'raw_image']
                            has_core = any(v in self._ds_level1 for v in core_vars)
                            if has_core:
                                # It's actually Core data (or combined L1/Core)
                                self._ds_core = self._ds_level1

                    else:
                        # Unknown format - assume generic Level-2 or custom structure
                        # print("Warning: Dataset does not look like standard COPS Level-2 or Level-1")
                        self._ds_level2 = main_ds # Fallback
            
            # Reset state
            self._current_time_idx = 0
            # time_range depends on n_times which depends on self.time logic (needs update)
            self._time_range = (0, self.n_times)
            
            # Emit signal
            self.data_loaded.emit(self.filename)
            
            return True
            
        except Exception as e:
            logger.exception("Error loading file: %s", e)
            self._ds_level2 = None
            self._ds_level1 = None
            self._ds_core = None
            self._ds_header = None
            self._filepath = None
            self._group_name = None
            self._parent_group_name = None
            return False
    
    def _load_auxiliary_data(self, filepath, parent_group, skip_l1=False):
        """Helper to load sibling groups."""
        l1_group = f"{parent_group}/level-1" if parent_group else "level-1"
        core_group = f"{parent_group}/core" if parent_group else "core"
        
        if not skip_l1:
            try:
                self._ds_level1 = xr.open_dataset(filepath, group=l1_group, decode_times=False)
                
                # Normalize pixels
                pixel_dim = None
                for dim in ['diode', 'Pixels', 'pixels']:
                    if dim in self._ds_level1.sizes:
                        pixel_dim = dim
                        break
                
                if pixel_dim and 'pixels' not in self._ds_level1:
                     self._ds_level1['pixels'] = self._ds_level1.sizes[pixel_dim]

                self._ds_header = self._ds_level1
            except Exception:
                self._ds_level1 = None

        try:
            self._ds_core = xr.open_dataset(filepath, group=core_group, decode_times=False)
        except Exception:
            self._ds_core = None
    
    def get_variable(self, name: str, time_idx: Optional[int] = None) -> Optional[np.ndarray]:
        """
        Get a variable from the dataset, converted to canonical display units.

        Canonical units (conversion is based on the source variable's 'units'
        attribute; values without a recognized units attribute pass through):
        - Nt / conc:                #/L
        - WC / IWC / LWC:           g/m³
        - PSD (conc1d, n_D, ...):   #/m³/µm
        - MSD (msd, mass):          g/m³/µm
        - MeanD / MVD / MMD:        µm  (MVD is m4/m3, the volume-weighted
                                    mean diameter Dvm; MMD is the bin center
                                    where cumulative mass reaches 50%)
        - dBZ:                      dBZ (Z in mm⁶/m³)

        Parameters
        ----------
        name : str
            Variable name
        time_idx : int, optional
            Time index. If None, returns all times.

        Returns
        -------
        np.ndarray or None
        """
        # Aliases/Mappings (Requested -> [Candidate Variables])
        aliases = {
            'Nt': ['conc', 'conc_total', 'nt'],
            'WC': ['TWC', 'twc', 'water_content', 'mass_content'],
            'IWC': ['iwc', 'ice_water_content'],
            'LWC': ['lwc', 'liquid_water_content'],
            'dBZ': ['dbz', 'reflectivity'],
            'tas': ['tas', 'true_air_speed'],
            'TAS': ['tas', 'true_air_speed'],
            'count_accepted': ['count', 'num_particles'],
            'count_rejected': ['REJ_count', 'rejected_particles'],
            'conc1d_good': ['n_D', 'conc_spectral', 'conc1d', 'n_d'],
            'conc1d': ['n_D', 'conc_spectral', 'conc1d', 'n_d'],
            'activetime': ['active_sample_time', 'sum_IntArr', 'active_time', 'time_active'],
            'msd': ['mass', 'mass_spectral', 'msd_good'],
        }

        # 1. Try direct retrieval
        if self._ds_level2 is not None and name in self._ds_level2:
             var = self._ds_level2[name]
        
        # 2. Try aliases
        elif name in aliases:
            found = False
            if self._ds_level2 is not None:
                for candidate in aliases[name]:
                    if candidate in self._ds_level2:
                        var = self._ds_level2[candidate]
                        found = True
                        break
            if found:
                pass # var is set
            else:
                var = None # Fall through to derived

        else:
             var = None

        # 3. Derived variables logic (if var is still None)
        if var is None:
            if name == 'WC' and self._ds_level2 is not None and 'mass' in self._ds_level2:
                # Integrate spectral mass density over bins:
                # COPS 'mass' is g/cm⁴, so sum(mass * dD_cm) is g/cm³, ×1e6 → g/m³
                mass_var = self._ds_level2['mass']
                dD_cm = self._get_bin_widths_cm()
                if mass_var.ndim == 2 and dD_cm is not None and len(dD_cm) == mass_var.shape[1]:
                    dD = xr.DataArray(dD_cm, dims=(mass_var.dims[1],))
                    var = (mass_var * dD).sum(dim=mass_var.dims[1]) * 1e6  # [g/m³]
            elif name == 'dhist':
                # Derived Diode Histogram from Level-1
                if self._ds_level1 is not None and 'ParticleDiodeStats' in self._ds_level1:
                    p_stats = self._ds_level1['ParticleDiodeStats']
                    
                    if time_idx is not None:
                         # Specific time
                         particle_indices = self._get_particle_indices_for_time(time_idx)
                         if particle_indices.size > 0:
                             # Sum over these particles
                             subset = p_stats.isel(particle=particle_indices)
                             var = subset.sum(dim='particle')
                         else:
                             # Empty
                             var = np.zeros(p_stats.shape[1])
                    else:
                         # Total flight histogram (sum of all particles)
                         var = p_stats.sum(dim='particle')
                    
                    # Return values immediately (dhist is usually just an array, not time-series capable in same way)
                    if hasattr(var, 'values'):
                        return var.values
                    return var

        # 4. Calculate from PSD if available (for Level-1/Core files)
        # If var is still None, try to calculate from spectral concentration
        if var is None:
            # COPS spectral concentration 'n_D' is a distribution function in cm⁻⁴
            # (#/cm³ per cm of bin width); integrate with bin widths, don't just sum.
            conc_var = None
            for cname in ['conc1d', 'n_D', 'conc1d_good', 'conc_spectral']:
                 # Use internal get (avoid infinite loop) to get the raw variable
                 # But we need time slicing handled by get_variable...
                 # Let's peek directly into level2 or level1
                 if self._ds_level2 is not None and cname in self._ds_level2:
                     conc_var = self._ds_level2[cname]
                 elif self._ds_level1 is not None and cname in self._ds_level1:
                     conc_var = self._ds_level1[cname]

                 if conc_var is not None:
                     break
                     
            if conc_var is not None:
                bins = self.get_bin_centers()
                dD_cm = self._get_bin_widths_cm()

                if bins is not None and dD_cm is not None and len(dD_cm) == len(bins):
                    # Apply slicing to conc_var if needed
                    # If conc_var is DataArray with time dim
                    time_dim = self.time_dim
                    if isinstance(conc_var, xr.DataArray) and time_dim and time_dim in conc_var.dims:
                        if time_idx is not None:
                            conc_var = conc_var.isel({time_dim: time_idx})

                    conc_units = ''
                    if isinstance(conc_var, xr.DataArray):
                        conc_units = str(conc_var.attrs.get('units', '')).lower().replace(' ', '')

                    # Get values
                    if hasattr(conc_var, 'values'):
                        conc_vals = conc_var.values
                    else:
                        conc_vals = conc_var

                    # Convert to per-bin counts in #/cm³:
                    # COPS n_D is cm⁻⁴ (per cm of bin width) → multiply by bin width in cm
                    if conc_units in ('cm-4', '1/cm4', 'cm^-4', ''):
                        counts = conc_vals * dD_cm  # [#/cm³ per bin]
                    else:
                        counts = conc_vals  # assume already bin-integrated #/cm³

                    # Calculate bulk stats
                    axis = -1
                    D = bins # microns

                    total_conc = np.nansum(counts, axis=axis)  # [#/cm³]

                    if name == 'Nt':
                        var = total_conc * 1e3  # [#/L]

                    elif name in ['MeanD', 'MVD']:
                        moment1 = np.nansum(counts * D, axis=axis)
                        with np.errstate(divide='ignore', invalid='ignore'):
                            var = moment1 / total_conc  # [µm]
                            if name == 'MVD':
                                # m4/m3 = volume-weighted mean diameter Dvm (MVD approximation)
                                m3 = np.nansum(counts * (D**3), axis=axis)
                                m4 = np.nansum(counts * (D**4), axis=axis)
                                var = m4 / m3  # [µm]

                    elif name == 'MMD':
                        mass_proxy = counts * (D**3)
                        finite_mass = np.where(
                            np.isfinite(mass_proxy), mass_proxy, 0.0
                        )
                        cumulative_mass = np.cumsum(finite_mass, axis=axis)
                        total_mass = cumulative_mass[..., -1]
                        half_mass = np.expand_dims(0.5 * total_mass, axis=axis)
                        median_idx = np.argmax(
                            cumulative_mass >= half_mass, axis=axis
                        )
                        var = np.where(
                            total_mass > 0.0, D[median_idx], np.nan
                        )  # [µm]

                    elif name == 'WC':
                        # Brown-Francis piecewise, D in microns, threshold 100 microns
                        D_cm = D * 1e-4
                        a = np.where(D < 100.0, 0.482, 0.00294)
                        b = np.where(D < 100.0, 3.0, 1.9)
                        mass_g = a * (D_cm ** b)
                        var = np.nansum(counts * mass_g, axis=axis) * 1e6  # g/cm³ → [g/m³]

                    elif name == 'dBZ':
                        # Rayleigh: Z = Σ N·D⁶ with N in #/m³ and D in mm → [mm⁶/m³]
                        D_mm = D / 1000.0
                        Z = np.nansum((counts * 1e6) * (D_mm**6), axis=axis)
                        with np.errstate(divide='ignore'):
                            var = 10.0 * np.log10(Z)

        if var is None:
            return None

        # Apply Time Slicing
        time_dim = self.time_dim

        # Check if var is actually a DataArray or just values (if we derived it)
        if isinstance(var, xr.DataArray):
            var = self._to_canonical(name, var)
            if time_idx is not None and time_dim and time_dim in var.dims:
                var = var.isel({time_dim: time_idx})
            return var.values
        else:
            # Derived values (numpy) are already in canonical units,
            # with time_idx applied to the source above
            return np.asarray(var)
    
    def get_current_data(self, name: str) -> Optional[np.ndarray]:
        """Get variable at current time index."""
        return self.get_variable(name, self._current_time_idx)
    
    def get_time_range_data(self, name: str) -> Optional[np.ndarray]:
        """Get variable for current time range."""
        if self._ds_level2 is None or name not in self._ds_level2:
            return None
        
        var = self._ds_level2[name]
        start, end = self._time_range
        time_dim = self.time_dim
        
        if time_dim and time_dim in var.dims:
            var = var.isel({time_dim: slice(start, end)})
            
        return var.values
    
    @staticmethod
    def _to_canonical(name: str, var: xr.DataArray) -> xr.DataArray:
        """
        Scale a retrieved variable to the canonical display units documented in
        get_variable(), based on its 'units' attribute. Unrecognized or missing
        units pass through unchanged.
        """
        units = str(var.attrs.get('units', '')).lower().replace('^', '').replace(' ', '')
        if name in ('Nt', 'conc', 'conc_total', 'nt'):
            if units in ('cm-3', '1/cm3'):
                return var * 1e3      # #/cm³ → #/L
            if units in ('m-3', '1/m3'):
                return var * 1e-3     # #/m³ → #/L
        elif name in ('conc1d', 'conc1d_good', 'n_D', 'n_Deq', 'conc_spectral'):
            if units in ('cm-4', '1/cm4'):
                return var * 100.0    # #/cm³/cm → #/m³/µm
        elif name in ('msd', 'msd_good', 'msdnorm', 'mass'):
            if units in ('g/cm4', 'gcm-4'):
                return var * 100.0    # g/cm³/cm → g/m³/µm
        elif name in ('WC', 'TWC', 'IWC', 'LWC', 'wc', 'twc', 'iwc', 'lwc'):
            if units in ('g/cm3', 'gcm-3'):
                return var * 1e6      # g/cm³ → g/m³
        return var

    def _get_bin_widths_cm(self) -> Optional[np.ndarray]:
        """Get size bin widths in centimeters (COPS 'bin_dD' is in mm)."""
        for ds in (self._ds_level2, self._ds_level1):
            if ds is not None and 'bin_dD' in ds:
                return ds['bin_dD'].values * 0.1  # mm → cm
        edges = self.get_bin_edges()  # µm
        if edges is not None:
            return np.diff(edges) * 1e-4  # µm → cm
        return None

    def _bin_var_to_um(self, name: str) -> Optional[np.ndarray]:
        """Fetch a bin coordinate variable and convert it to microns."""
        for ds in (self._ds_level2, self._ds_level1):
            if ds is not None and name in ds:
                arr = ds[name]
                units = str(arr.attrs.get('units', '')).lower()
                vals = arr.values
                if 'mm' in name or units.startswith('milli') or units == 'mm':
                    return vals * 1000
                if units in ('um', 'micrometer', 'micrometers', 'micron', 'microns') or 'um' in name:
                    return vals
                # No units metadata: assume mm if values are small
                return vals * 1000 if vals.max() < 50 else vals
        return None

    def get_bin_centers(self) -> Optional[np.ndarray]:
        """Get size bin centers in microns."""
        # Try various common variable names
        for name in ['bin_center', 'bin_center_um', 'bin_center_mm', 'midbins']:
            arr = self._bin_var_to_um(name)
            if arr is not None:
                return arr
        return None

    def get_bin_edges(self) -> Optional[np.ndarray]:
        """Get size bin edges in microns."""
        for name in ['bin_edges', 'bin_edges_um', 'bin_edges_mm', 'endbins']:
            arr = self._bin_var_to_um(name)
            if arr is not None:
                return arr
        return None
    
    def _get_particle_indices_for_time(self, time_idx: int) -> np.ndarray:
        """Return exact particle indices for a time bin in file order."""
        if self._ds_level1 is None:
            return np.array([], dtype=int)
        
        # Get target time using the time property (handles L2 and L1-synthetic)
        times = self.time
        if times is None or time_idx < 0 or time_idx >= len(times):
            return np.array([], dtype=int)
            
        target_time = times[time_idx]

        if 'time_sec' in self._ds_level1:
            l1_times = self._ds_level1['time_sec'].values
        elif 'image_sec' in self._ds_level1:
            l1_times = self._ds_level1['image_sec'].values
        else:
            return np.array([], dtype=int)

        if time_idx < len(times) - 1:
            end_time = times[time_idx + 1]
        else:
            end_time = target_time + 1.0

        return np.flatnonzero((l1_times >= target_time) & (l1_times < end_time))

    def get_particle_indices_for_time(self, time_idx: int) -> tuple[int, int]:
        """Return the first index and exact particle count for a time bin."""
        particle_indices = self._get_particle_indices_for_time(time_idx)
        if particle_indices.size == 0:
            return 0, 0
        return int(particle_indices[0]), int(particle_indices.size)

    @property
    def particle_variable_names(self) -> tuple[str, ...]:
        """Names stored in the loaded Level-1 group, without reading their arrays."""
        return tuple(self._ds_level1.variables) if self._ds_level1 is not None else ()

    def get_particle_row_indices(
        self, time_idx: int, page: int = 0, page_size: Optional[int] = None,
    ) -> np.ndarray:
        """Exact zero-based file rows on the displayed particle page."""
        indices = self._get_particle_indices_for_time(time_idx)
        if page_size is None:
            return indices
        if page < 0 or page_size <= 0:
            return np.array([], dtype=int)
        start = page * page_size
        return indices[start:start + page_size]

    def get_particle_variable(
        self,
        name: str,
        time_idx: int,
        page: int = 0,
        page_size: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """Return a Level-1 particle variable aligned with the displayed page."""
        if self._ds_level1 is None or name not in self._ds_level1:
            return None

        particle_indices = self.get_particle_row_indices(time_idx, page, page_size)

        variable = self._ds_level1[name]
        return np.asarray(variable.isel({variable.dims[0]: particle_indices}).values)

    def get_particle_images(self, time_idx: int, page: int = 0, page_size: int = 20) -> tuple[list, list]:
        """
        Get particle images for a specific time index (paginated).
        
        Returns:
            (images, timestamps) tuple.
            images: list of 2D numpy arrays
            timestamps: list of float timestamps
        """
        if self._ds_level1 is None or self._ds_core is None:
            return [], []
            
        from cops.io import get_multi_particle_image
        
        particle_indices = self._get_particle_indices_for_time(time_idx)
        if particle_indices.size == 0:
            return [], []

        page_start = page * page_size
        page_indices = particle_indices[page_start : page_start + page_size]
        count = page_indices.size
        
        if count <= 0:
            return [], []
            
        try:
            # Get images
            # get_multi_particle_image returns a single large image with all particles
            # But the GUI expects individual images?
            # Actually get_multi_particle_image returns one stitched image. 
            # The ParticlesTab currently expects a list of images.
            # I can either update ParticlesTab to handle one image or split it here.
            # Or use get_ith_particle_image in a loop which might be slow but simpler for list logic.
            # However, get_multi_particle_image is optimized using slice access.
            
            # Let's use get_ith_particle_image for now as it maps better to the grid view logic 
            # I wrote in ParticlesTab (which iterates and puts them in separate axes).
            # Optimization: could implement batch getter later.
            
            from cops.io import get_ith_particle_image
            
            images = []
            times = []
            
            if 'time_sec' in self._ds_level1:
                l1_times = self._ds_level1['time_sec'].values
            elif 'image_sec' in self._ds_level1:
                l1_times = self._ds_level1['image_sec'].values
            else:
                l1_times = np.zeros(self._ds_level1.sizes.get('particle', 0))
            
            # header needs pixels value
            if 'pixels' not in self._ds_header and 'diode' in self._ds_header.sizes:
                 self._ds_header['pixels'] = self._ds_header.sizes['diode']

            for i in page_indices:
                img = get_ith_particle_image(self._ds_header, self._ds_core, int(i))
                images.append(img.values)
                times.append(l1_times[i])
                
            return images, times
            
        except Exception as e:
            logger.exception("Error extracting images: %s", e)
            return [], []

    def get_stitched_particle_image(self, time_idx: int, page: int = 0, page_size: int = 50) -> tuple[Optional[np.ndarray], list[int]]:
        """
        Get a single stitched image of multiple particles and their lengths (in slices).
        
        Returns:
            (image_data, lengths)
            image_data: 2D numpy array (slice, diode) or None
            lengths: list of lengths (in slices) for each particle in the image
        """
        if self._ds_level1 is None or self._ds_core is None:
            return None, []
            
        from cops.io import get_multi_particle_image
        
        particle_indices = self._get_particle_indices_for_time(time_idx)
        if particle_indices.size == 0:
            return None, []

        page_start = page * page_size
        page_indices = particle_indices[page_start : page_start + page_size]
        if page_indices.size == 0:
            return None, []
            
        try:
            # header needs pixels value
            if 'pixels' not in self._ds_header and 'diode' in self._ds_header.sizes:
                 self._ds_header['pixels'] = self._ds_header.sizes['diode']
                 
            # Get lengths
            # Need to get lengths for chosen particles
            # image_len is in ds_core (usually level-1 or core has it)
            # Actually image_len is usually in core group in COPS files?
            # Let's check where image_len is. usually in core.
            if 'image_len' in self._ds_core:
                lengths = self._ds_core['image_len'].values[page_indices]
            elif 'image_len' in self._ds_level1:
                lengths = self._ds_level1['image_len'].values[page_indices]
            else:
                lengths = []

            if page_indices.size == 1 or np.all(np.diff(page_indices) == 1):
                img_da = get_multi_particle_image(
                    self._ds_header,
                    self._ds_core,
                    start_particle=int(page_indices[0]),
                    n_particle=int(page_indices.size),
                    plot=False,
                    show_separators=True
                )
                image_data = img_da.values
            else:
                from cops.io import get_ith_particle_image
                images = [
                    get_ith_particle_image(self._ds_header, self._ds_core, int(i)).values
                    for i in page_indices
                ]
                image_data = np.concatenate(images, axis=0)

            return image_data, lengths
            
        except Exception as e:
            logger.exception("Error extracting stitched image: %s", e)
            return None, []

    def get_particle_times(self, time_idx: Optional[int] = None) -> np.ndarray:
        """
        Get particle timestamps for a specific time index or the whole file.
        Returns array of times in seconds.
        """
        if self._ds_level1 is None:
            return np.array([])

        if 'time_sec' in self._ds_level1:
            time_var = self._ds_level1['time_sec']
        elif 'image_sec' in self._ds_level1:
            time_var = self._ds_level1['image_sec']
        else:
            return np.array([])

        if time_idx is None:
            particle_indices = slice(None)
            n_p = time_var.size
        else:
            particle_indices = self._get_particle_indices_for_time(time_idx)
            n_p = particle_indices.size

        if n_p == 0:
            return np.array([])
        
        # If we have precise time (ns), use that
        if 'time_ns' in self._ds_level1:
             # Combine sec and ns? Or usually time_sec is float?
             # COPS usually has time_sec as double or int + time_ns
             # Let's check dtype
             if time_var.dtype.kind in 'iu': # integer
                ts = time_var.values[particle_indices].astype(float)
                ns = self._ds_level1['time_ns'].values[particle_indices]
                return ts + ns * 1e-9
        
        if 'image_ns' in self._ds_level1:
             if time_var.dtype.kind in 'iu':
                ts = time_var.values[particle_indices].astype(float)
                ns = self._ds_level1['image_ns'].values[particle_indices]
                return ts + ns * 1e-9

        return time_var.values[particle_indices]

    def close(self):
        """Close the dataset and clean up."""
        if self._ds_level2 is not None:
            self._ds_level2.close()
            self._ds_level2 = None
        if self._ds_level1 is not None:
            self._ds_level1.close()
            self._ds_level1 = None
        if self._ds_core is not None:
            self._ds_core.close()
            self._ds_core = None
        if self._ds_header is not None:
            # Only close if it's a different object than L1
            if self._ds_header is not self._ds_level1:
                try:
                    self._ds_header.close()
                except Exception:
                    pass
            self._ds_header = None
        
        # Reset all state
        self._filepath = None
        self._group_name = None
        self._parent_group_name = None
        self._current_time_idx = 0
        self._time_range = (0, 0)
