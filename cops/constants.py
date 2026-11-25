"""
Physical constants and configuration defaults for COPS particle analysis.

This module centralizes constants used throughout the analysis pipeline,
improving code readability and maintainability.

History:
--------
- 2025-12-30: Yongjie Huang, created during refactoring of size_distribution_segment.
"""

# Physical constants
# ------------------
ICE_DENSITY = 0.91  # g/cm³, bulk ice density used in effective radius calculations

# Mass-Area relations
# -----------------------
# Reference:
#   Baker, B., and R. P. Lawson, 2006: Improvement in Determination of Ice Water Content from 
#       Two-Dimensional Particle Imagery. Part I: Image-to-Mass Relationships. 
#       J. Appl. Meteor. Climatol., 45, 1282–1290, https://doi.org/10.1175/JAM2398.1
#   Mass-Area relation: m = a * A^b
BAKER_LAWSON_COEFF = 0.115 / 1000 
BAKER_LAWSON_EXP = 1.218

# Default atmospheric conditions
# ------------------------------
DEFAULT_PRESSURE = 500  # hPa, used when pressure data unavailable
DEFAULT_TEMPERATURE = -5  # °C, used when temperature data unavailable

# Probe categories
# ----------------
# Maps probe_choice integer to (probe_type, probe_description)
PROBE_CATEGORIES = {
    1: ('HVPS', 'SPEC HVPS'),
    2: ('2DS', 'SPEC 2DS'),
    3: ('HVPS4', 'SPEC HVPS4'),
    4: ('Fast2DS', 'SPEC Fast2DS'),
    5: ('CIP', 'DMT CIP'),
    6: ('PIP', 'DMT PIP'),
    7: ('CIP25', 'DMT CIP25'),
    8: ('CIP_grey', 'DMT CIP grey'),
    9: ('2DC', 'PMS 2DC'),
}

# Maps decoder-facing SPIF header values to COPS configuration filename stems.
PROBE_CONFIG_NAME_BY_HEADER = {
    ('CIP', 15): 'CIP',
    ('CIP', 25): 'CIP25',
    ('CIPGS', 15): 'CIP_grey',
}

# Diameter categories
# -------------------
# Maps diameter_choice integer to xarray Dataset variable name
DIAMETER_CATEGORIES = {
    1: ('D_t',  'Max distance in the time dimension'),
    2: ('D_p',  'Max distance in the photodiode-array dimension'),
    3: ('D_m',  'Mean of D_p and D_t'),
    4: ('D_h',  'Hypotenuse of triangle formed by D_p and D_t, sqrt(D_p^2 + D_t^2)'),
    5: ('D_eq', 'Diameter of circle with area equivalent to particle area'),
    6: ('D_s',  'Diameter of minimum enclosing circle'),
    7: ('D_korolev', 'Korolev-out-of-focus-corrected diameter'),
    # Optional ML corrections of D_s (cops.ml; require [ml_sizing] with the family enabled).
    # Particles without a valid prediction use the configured per-particle fallback (D_s).
    8: ('D_s_knn', 'kNN ML-corrected minimum enclosing circle diameter, D_s*exp(y_hat)'),
    9: ('D_s_rf', 'Random-forest ML-corrected minimum enclosing circle diameter, D_s*exp(y_hat)'),
    10: ('D_s_hgb', 'Gradient-boosting ML-corrected minimum enclosing circle diameter, D_s*exp(y_hat)'),
    # Split-population mixed selection: entire-in particles from ml_entire_family, center-in
    # edge particles from ml_edge_family (requires ml_population_mode = split).
    11: ('D_s_ml', 'Mixed-family ML-corrected minimum enclosing circle diameter, D_s*exp(y_hat)'),
}

# diameter_choice values that select an ML family (cops.ml.schema.FAMILIES)
ML_DIAMETER_FAMILIES = {8: 'knn', 9: 'rf', 10: 'hgb'}
# diameter_choice that selects the mixed entire-in/edge family pair (D_s_ml)
ML_MIXED_DIAMETER_CHOICE = 11

# Quality control rejection codes
# --------------------------------
# Codes indicating ACCEPTED particles
ACCEPTED_CODES = ['0', 'H', 'R']

# Individual rejection codes
REJECT_CODE_ACCEPTED = '0'            # Accepted particle
REJECT_CODE_HOLLOW_ACCEPTED = 'H'     # Accepted hollow particle (valid hole)
REJECT_CODE_HIGH_ASPECT_RATIO = 'a'   # Aspect ratio > 6
REJECT_CODE_EDGE_TOUCH = 't'          # Aspect ratio > 5 + touching edge
REJECT_CODE_LOW_SHADOWING = 'p'       # < 25% shadowed diodes
REJECT_CODE_HOLLOW = 'h'              # Rejected hollow particle (no valid edge)
REJECT_CODE_HOLLOW_UNPHYSICAL = 'u'   # Rejected hollow particle (exceeds area hole ratio)
REJECT_CODE_SPLIT = 's'               # Split image
REJECT_CODE_ZERO_AREA = 'z'           # Zero area image (also 'f')
REJECT_CODE_DOF_FAILURE = 'D'         # DMT depth-of-field requirement not met
REJECT_CODE_NEGATIVE_IAT = 'I'        # Negative inter-arrival time
REJECT_CODE_LOW_AREA_RATIO = 'r'      # Area ratio < 0.2
REJECT_CODE_SHATTERING = 'S'          # Shattering artifact
REJECT_CODE_REACCEPTED = 'R'          # Reaccepted after shattering check

# Area ratio thresholds
# ---------------------
AREA_RATIO_MIN = 0.2  # Minimum acceptable area ratio
AREA_RATIO_MAX = 1.0  # Maximum area ratio (physically constrained)

# Phase classification thresholds
# -------------------------------
# Fixed small-particle water threshold from the SODA2 water-rejection rule.
# phase_area_ratio_floor is an additional configurable classification floor;
# it does not replace this baseline in mixed-phase or morphology-only regimes.
SODA2_TINY_AREA_RATIO_THRESHOLD = 0.40

# Sample area methods
# -------------------
SA_METHODS = {
    0: 'Center-in',
    1: 'Entire-in',
    2: 'Using Heymsfield & Parrish (1978) correction'
}


# Habit classifications
# ---------------------
HABITS = ['s', 'l', 'o', 't', 'h', 'i', 'g', 'd', 'a', 'I']
HABIT_LABELS = {
    's': 'Sphere',
    'l': 'Linear',
    'o': 'Oriented',
    't': 'Tiny',
    'h': 'Hexagonal',
    'i': 'Irregular',
    'g': 'Graupel',
    'd': 'Dendrite',
    'a': 'Aggregate',
    'I': 'Ice'
}

# Unit conversion factors
# -----------------------
UM_TO_MM = 1e-3   # Micrometers to millimeters
MM_TO_CM = 0.1    # Millimeters to centimeters
M3_TO_CM3 = 1e6   # Cubic meters to cubic centimeters
G_TO_KG = 1e-3    # Grams to kilograms
