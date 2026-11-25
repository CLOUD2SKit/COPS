"""Product-specific NetCDF metadata names and compatibility with older outputs.

Only dataset attributes are translated. INI keys, particle variable names and
the JSON records used to calculate provenance signatures keep their schemas.
"""

from .errors import StaleOutputError


_SIZING_NAMES = (
    "families", "bundle_path", "model_probe", "fallback", "min_n_s",
    "population_mode", "entire_family", "edge_family", "bundle_name",
    "bundle_manifest_sha256", "routed_probe", "feature_schema_id",
    "feature_schema_id_edge", "runtime_required_sklearn", "bundle_format_version",
    "training_data_note", "population_counts", "diagnostic_interval_note",
    "support_flag_counts_predicted", "outputs", "outputs_signature",
)
_LEGACY_NAMES = {f"ml_sizing_{name}": f"ml_{name}" for name in _SIZING_NAMES}
_LEGACY_NAMES.update({
    f"ml_classification_{name}": f"ml_class_{name}"
    for name in ("families", "bundle_path", "model_probe")
})
_LEGACY_NAMES.update({
    "selected_diameter_selection": "effective_diameter_selection",
    "selected_diameter_selection_signature": "effective_diameter_selection_signature",
    "selected_diameter_source_counts": "effective_diameter_source_counts",
    "level2_selected_diameter_source_counts": "level2_effective_diameter_source_counts",
})
_SIZING_PREFIXES = ("status_counts_", "model_sha256_", "diagnostic_halfwidth_log_")


def read_ml_attribute(attrs, name, default=None):
    """Read a canonical name or its legacy alias; refuse conflicting identities."""
    legacy = _LEGACY_NAMES.get(name)
    if name in attrs:
        if legacy is not None and legacy in attrs and attrs[name] != attrs[legacy]:
            raise StaleOutputError(f"conflicting ML metadata attributes {name} and {legacy}")
        return attrs[name]
    return attrs.get(legacy, default) if legacy is not None else default


def canonical_ml_attributes(attrs):
    """Return attributes with known legacy ML names translated for new output."""
    renamed = {legacy: name for name, legacy in _LEGACY_NAMES.items()}
    result = {}
    for key, value in attrs.items():
        name = renamed.get(key, key)
        for suffix in _SIZING_PREFIXES:
            if key.startswith(f"ml_{suffix}"):
                name = f"ml_sizing_{key[3:]}"
                break
        if name == "ml_sizing_diagnostic_interval_note" and isinstance(value, str):
            value = value.replace(
                "ml_diagnostic_halfwidth_log_<family>_<population>",
                "ml_sizing_diagnostic_halfwidth_log_<family>_<population>")
        if name in result and result[name] != value:
            raise StaleOutputError(f"conflicting ML metadata for {name}")
        result[name] = value
    return result
