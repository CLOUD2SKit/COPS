"""Stored-field schema for optional ML source-class classification.

Classification reuses the sizing model families, particle eligibility status codes, and
split-population meanings.  The three model outputs are synthetic source-class scores;
the broad liquid/ice phase is a separate derived quantity.
"""

from __future__ import annotations

from .. import schema as shared_schema


FAMILIES = shared_schema.FAMILIES
CLASS_NAMES = ("drops", "columns", "ice")

PROBABILITY_VARIABLE = {
    family: {name: f"ml_p_{name}_{family}" for name in CLASS_NAMES}
    for family in FAMILIES
}
ICE_PHASE_PROBABILITY_VARIABLE = {
    family: f"ml_p_ice_phase_{family}" for family in FAMILIES
}
CLASS_VARIABLE = {family: f"ml_source_class_{family}" for family in FAMILIES}
PHASE_VARIABLE = {family: f"ml_phase_{family}" for family in FAMILIES}
STATUS_VARIABLE = {family: f"ml_class_status_{family}" for family in FAMILIES}
POPULATION_VARIABLE = "ml_class_population"

CLASS_UNKNOWN = 0
CLASS_DROPS = 1
CLASS_COLUMNS = 2
CLASS_ICE = 3
CLASS_CODE = {
    "unknown": CLASS_UNKNOWN,
    "drops": CLASS_DROPS,
    "columns": CLASS_COLUMNS,
    "ice": CLASS_ICE,
}
CLASS_MEANINGS = "unknown drops columns ice"

PHASE_UNKNOWN = 0
PHASE_LIQUID = 1
PHASE_ICE = 2
PHASE_CODE = {
    "unknown": PHASE_UNKNOWN,
    "liquid": PHASE_LIQUID,
    "ice": PHASE_ICE,
}
PHASE_MEANINGS = "unknown liquid ice"

# Eligibility/status and population routing are deliberately identical to ML sizing
# (both come from the shared :mod:`cops.ml.schema`).
STATUS_PREDICTED = shared_schema.STATUS_PREDICTED
STATUS_INCOMPLETE_IMAGE = shared_schema.STATUS_INCOMPLETE_IMAGE
STATUS_TOUCHING_EDGE = shared_schema.STATUS_TOUCHING_EDGE
STATUS_INVALID_STORED_SIZE = shared_schema.STATUS_INVALID_STORED_SIZE
STATUS_EMPTY_MASK = shared_schema.STATUS_EMPTY_MASK
STATUS_NONFINITE_PREDICTOR = shared_schema.STATUS_NONFINITE_PREDICTOR
STATUS_NONFINITE_PREDICTION = shared_schema.STATUS_NONFINITE_PREDICTION
STATUS_UNSUPPORTED_POPULATION = shared_schema.STATUS_UNSUPPORTED_POPULATION
STATUS_CONTRADICTORY_FLAGS = shared_schema.STATUS_CONTRADICTORY_FLAGS
STATUS_MEANINGS = shared_schema.STATUS_MEANINGS

POPULATION_UNSUPPORTED = shared_schema.POPULATION_UNSUPPORTED
POPULATION_ENTIRE_IN = shared_schema.POPULATION_ENTIRE_IN
POPULATION_EDGE = shared_schema.POPULATION_EDGE
POPULATION_CODE = shared_schema.POPULATION_CODE
POPULATION_MEANINGS = shared_schema.POPULATION_MEANINGS
