"""Small hand-checkable particle images for COPS Level-1 validation.

Conventions:
- Visual ``X`` marks particle pixels.
- Visual ``.`` marks background pixels.
- Stored image values follow COPS/SPIF convention: particle=0, background=1.
- Each visual mask is embedded at the upper-left of a 128 x 128 image.
- Pixel dimensions use a square diode size of 10 um unless noted otherwise.

The expected values here are deliberately limited to properties that can be
verified by hand from the pixel geometry. ``N_s`` and ``D_s`` follow the COPS
minimum-enclosing-circle convention: diameter = 2 * radius + 1 pixel.
"""

from __future__ import annotations

import math
from typing import Any


PARTICLE_MASK = 0
BACKGROUND = 1
DIODE_SIZE_UM = 10.0
DIODE_SIZE_MM = DIODE_SIZE_UM * 1e-3
IMAGE_LENGTH = 128
IMAGE_SHAPE = (IMAGE_LENGTH, IMAGE_LENGTH)


def _d_eq(area_pixels: float) -> float:
    return 2.0 * math.sqrt(area_pixels / math.pi)


def _physical_um(pixels: float) -> float:
    return pixels * DIODE_SIZE_UM


SYNTHETIC_PARTICLE_CASES: list[dict[str, Any]] = [
    {
            "name": "empty_128x128",
        "rows": [
            "......",
            "......",
            "......",
            "......",
            "......",
            "......",
        ],
        "expected_parameters": {
            "shadowed_area": 0,
            "slice_length": 0,
            "diode_length": 0,
            "touching_image_edge": 0,
            "center_in": 0,
            "all_in": 0,
            "hollow_status": -1,
            "reject_status": "z",
            "aspect_ratio": 0.0,
            "percent_shadow_area": 0.0,
        },
        # Empty-particle D_s is intentionally not listed because the current
        # Level-1 wrapper adds one pixel to the empty enclosing-circle diameter.
        "expected_level1": {},
    },
    {
        "name": "single_center",
        "rows": [
            ".......",
            ".......",
            ".......",
            "...X...",
            ".......",
            ".......",
            ".......",
        ],
        "expected_parameters": {
            "shadowed_area": 1,
            "slice_length": 1,
            "diode_length": 1,
            "touching_image_edge": 0,
            "center_in": 1,
            "all_in": 1,
            "hollow_status": 0,
            "reject_status": "0",
            "aspect_ratio": 1.0,
            "percent_shadow_area": 100.0,
        },
        "expected_level1": {
            "N_p": 1.0,
            "N_t": 1.0,
            "N_eq": _d_eq(1),
            "N_s": 1.0,
            "N_h": math.sqrt(2.0),
            "N_m": 1.0,
            "area_pixels": 1.0,
            "perimeter": 1.0,
            "D_p": _physical_um(1.0),
            "D_t": _physical_um(1.0),
            "D_eq": _physical_um(_d_eq(1)),
            "D_s": _physical_um(1.0),
            "D_h": _physical_um(math.sqrt(2.0)),
            "D_m": _physical_um(1.0),
            "ParticleArea": DIODE_SIZE_MM**2,
            "ParticleAutoReject": "0",
            "ParticleIsHollow": 0,
        },
    },
    {
        "name": "square_2x2_center",
        "rows": [
            ".......",
            ".......",
            "..XX...",
            "..XX...",
            ".......",
            ".......",
            ".......",
        ],
        "expected_parameters": {
            "shadowed_area": 4,
            "slice_length": 2,
            "diode_length": 2,
            "touching_image_edge": 0,
            "center_in": 1,
            "all_in": 1,
            "hollow_status": 0,
            "reject_status": "0",
            "aspect_ratio": 1.0,
            "percent_shadow_area": 100.0,
        },
        "expected_level1": {
            "N_p": 2.0,
            "N_t": 2.0,
            "N_eq": _d_eq(4),
            "N_s": 2.0 * math.sqrt(0.5) + 1.0,
            "N_h": math.sqrt(8.0),
            "N_m": 2.0,
            "area_pixels": 4.0,
            "perimeter": 4.0,
            "D_p": _physical_um(2.0),
            "D_t": _physical_um(2.0),
            "D_eq": _physical_um(_d_eq(4)),
            "D_s": _physical_um(2.0 * math.sqrt(0.5) + 1.0),
            "D_h": _physical_um(math.sqrt(8.0)),
            "D_m": _physical_um(2.0),
            "ParticleArea": 4.0 * DIODE_SIZE_MM**2,
            "ParticleAutoReject": "0",
            "ParticleIsHollow": 0,
        },
    },
    {
        "name": "rectangle_3x2_center",
        "rows": [
            ".......",
            ".......",
            "..XX...",
            "..XX...",
            "..XX...",
            ".......",
            ".......",
        ],
        "expected_parameters": {
            "shadowed_area": 6,
            "slice_length": 3,
            "diode_length": 2,
            "touching_image_edge": 0,
            "center_in": 1,
            "all_in": 1,
            "hollow_status": 0,
            "reject_status": "0",
            "aspect_ratio": 1.5,
            "percent_shadow_area": 100.0,
        },
        "expected_level1": {
            "N_p": 2.0,
            "N_t": 3.0,
            "N_eq": _d_eq(6),
            "N_s": 2.0 * math.sqrt(1.25) + 1.0,
            "N_h": math.sqrt(13.0),
            "N_m": 2.5,
            "area_pixels": 6.0,
            "perimeter": 6.0,
            "D_p": _physical_um(2.0),
            "D_t": _physical_um(3.0),
            "D_eq": _physical_um(_d_eq(6)),
            "D_s": _physical_um(2.0 * math.sqrt(1.25) + 1.0),
            "D_h": _physical_um(math.sqrt(13.0)),
            "D_m": _physical_um(2.5),
            "ParticleArea": 6.0 * DIODE_SIZE_MM**2,
            "ParticleAutoReject": "0",
            "ParticleIsHollow": 0,
        },
    },
    {
        "name": "edge_touching_left_3x2",
        "rows": [
            ".......",
            ".......",
            "XX.....",
            "XX.....",
            "XX.....",
            ".......",
            ".......",
        ],
        "expected_parameters": {
            "shadowed_area": 6,
            "slice_length": 3,
            "diode_length": 2,
            "touching_image_edge": 1,
            "center_in": 0,
            "all_in": 0,
            "hollow_status": 0,
            "reject_status": "0",
            "aspect_ratio": 1.5,
            "percent_shadow_area": 100.0,
        },
        "expected_level1": {
            "N_p": 2.0,
            "N_t": 3.0,
            "N_eq": _d_eq(6),
            "N_s": 2.0 * math.sqrt(1.25) + 1.0,
            "N_h": math.sqrt(13.0),
            "N_m": 2.5,
            "area_pixels": 6.0,
            "perimeter": 6.0,
            "D_p": _physical_um(2.0),
            "D_t": _physical_um(3.0),
            "D_eq": _physical_um(_d_eq(6)),
            "D_s": _physical_um(2.0 * math.sqrt(1.25) + 1.0),
            "D_h": _physical_um(math.sqrt(13.0)),
            "D_m": _physical_um(2.5),
            "ParticleArea": 6.0 * DIODE_SIZE_MM**2,
            "ParticleAutoReject": "0",
            "ParticleIsHollow": 0,
        },
    },
    {
        "name": "line_1x6_center",
        "rows": [
            "........",
            "........",
            "........",
            ".XXXXXX.",
            "........",
            "........",
            "........",
            "........",
        ],
        "expected_parameters": {
            "shadowed_area": 6,
            "slice_length": 1,
            "diode_length": 6,
            "touching_image_edge": 0,
            "center_in": 1,
            "all_in": 1,
            "hollow_status": 0,
            "reject_status": "0",
            "aspect_ratio": 1.0 / 6.0,
            "percent_shadow_area": 100.0,
        },
        "expected_level1": {
            "N_p": 6.0,
            "N_t": 1.0,
            "N_eq": _d_eq(6),
            "N_s": 6.0,
            "N_h": math.sqrt(37.0),
            "N_m": 3.5,
            "area_pixels": 6.0,
            "perimeter": 6.0,
            "D_p": _physical_um(6.0),
            "D_t": _physical_um(1.0),
            "D_eq": _physical_um(_d_eq(6)),
            "D_s": _physical_um(6.0),
            "D_h": _physical_um(math.sqrt(37.0)),
            "D_m": _physical_um(3.5),
            "ParticleArea": 6.0 * DIODE_SIZE_MM**2,
            "ParticleAutoReject": "0",
            "ParticleIsHollow": 0,
        },
    },
    {
        "name": "hollow_ring_5x5",
        "rows": [
            ".........",
            ".........",
            "..XXXXX..",
            "..X...X..",
            "..X...X..",
            "..X...X..",
            "..XXXXX..",
            ".........",
            ".........",
        ],
        "expected_parameters": {
            "shadowed_area": 16,
            "slice_length": 5,
            "diode_length": 5,
            "touching_image_edge": 0,
            "center_in": 1,
            "all_in": 1,
            "hollow_status": 1,
            "reject_status": "H",
            "aspect_ratio": 1.0,
            "percent_shadow_area": 64.0,
        },
        "expected_level1": {
            "N_p": 5.0,
            "N_t": 5.0,
            "N_eq": _d_eq(16),
            "N_s": 2.0 * math.sqrt(8.0) + 1.0,
            "N_h": math.sqrt(50.0),
            "N_m": 5.0,
            "area_pixels": 16.0,
            "perimeter": 16.0,
            "D_p": _physical_um(5.0),
            "D_t": _physical_um(5.0),
            "D_eq": _physical_um(_d_eq(16)),
            "D_s": _physical_um(2.0 * math.sqrt(8.0) + 1.0),
            "D_h": _physical_um(math.sqrt(50.0)),
            "D_m": _physical_um(5.0),
            "ParticleArea": 16.0 * DIODE_SIZE_MM**2,
            "ParticleAutoReject": "H",
            "ParticleIsHollow": 1,
        },
    },
    {
        "name": "split_two_blocks",
        "rows": [
            "........",
            "..XX....",
            "..XX....",
            "........",
            "........",
            "..XX....",
            "..XX....",
            "........",
        ],
        "expected_parameters": {
            "shadowed_area": 8,
            "slice_length": 6,
            "diode_length": 2,
            "touching_image_edge": 0,
            "center_in": 1,
            "all_in": 1,
            "hollow_status": 2,
            "reject_status": "s",
            "aspect_ratio": 3.0,
            "percent_shadow_area": 100.0 * 8.0 / 12.0,
        },
        "expected_level1": {
            "N_p": 2.0,
            "N_t": 6.0,
            "N_eq": _d_eq(8),
            "N_s": 2.0 * math.sqrt(6.5) + 1.0,
            "N_h": math.sqrt(40.0),
            "N_m": 4.0,
            "area_pixels": 8.0,
            "D_p": _physical_um(2.0),
            "D_t": _physical_um(6.0),
            "D_eq": _physical_um(_d_eq(8)),
            "D_s": _physical_um(2.0 * math.sqrt(6.5) + 1.0),
            "D_h": _physical_um(math.sqrt(40.0)),
            "D_m": _physical_um(4.0),
            "ParticleArea": 8.0 * DIODE_SIZE_MM**2,
            "ParticleAutoReject": "s",
            "ParticleIsHollow": 2,
        },
    },
]


def case_to_array(case: dict[str, Any], np_module: Any) -> Any:
    """Convert visual rows into a full 128 x 128 numeric image."""
    image = np_module.full(IMAGE_SHAPE, BACKGROUND, dtype=np_module.uint8)
    rows = case["rows"]
    if len(rows) > IMAGE_LENGTH or any(len(row) > IMAGE_LENGTH for row in rows):
        raise ValueError(f"{case['name']} visual rows do not fit in {IMAGE_SHAPE}")

    for irow, row in enumerate(rows):
        for icol, char in enumerate(row):
            image[irow, icol] = PARTICLE_MASK if char == "X" else BACKGROUND

    return image
