import importlib.util
import sys
import types

import numpy as np
import pytest

xr = pytest.importorskip("xarray")

if importlib.util.find_spec("nrc_spifpy") is None:
    root = types.ModuleType("nrc_spifpy")
    scripts = types.ModuleType("nrc_spifpy.scripts")
    extract = types.ModuleType("nrc_spifpy.scripts.extract")
    extract.call_spifcore = lambda *args, **kwargs: None
    sys.modules["nrc_spifpy"] = root
    sys.modules["nrc_spifpy.scripts"] = scripts
    sys.modules["nrc_spifpy.scripts.extract"] = extract
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cops.analysis import get_particle_parameters, process_ith_particle_image

from synthetic_particle_cases import (
    DIODE_SIZE_MM,
    IMAGE_LENGTH,
    PARTICLE_MASK,
    SYNTHETIC_PARTICLE_CASES,
    case_to_array,
)


_LEVEL1_ABS_TOLERANCE = {
    # OpenCV minEnclosingCircle intentionally pads the radius by about 1e-4
    # pixels, while the fixture stores the hand-derived geometric truth.
    "N_s": 3e-4,
    "D_s": 3e-2,
}


def _as_dataarray(case):
    return xr.DataArray(case_to_array(case, np), dims=("slice", "diode"))


@pytest.mark.parametrize(
    "case",
    SYNTHETIC_PARTICLE_CASES,
    ids=[case["name"] for case in SYNTHETIC_PARTICLE_CASES],
)
def test_synthetic_cases_use_128_by_128_images(case):
    image = _as_dataarray(case)
    assert image.sizes["slice"] == IMAGE_LENGTH
    assert image.sizes["diode"] == IMAGE_LENGTH


@pytest.mark.parametrize(
    "case",
    SYNTHETIC_PARTICLE_CASES,
    ids=[case["name"] for case in SYNTHETIC_PARTICLE_CASES],
)
def test_synthetic_get_particle_parameters_truth(case):
    image = _as_dataarray(case)
    actual = get_particle_parameters(
        image, DIODE_SIZE_MM, particle_mask=PARTICLE_MASK
    )

    for key, expected in case["expected_parameters"].items():
        if isinstance(expected, float):
            assert actual[key] == pytest.approx(expected)
        else:
            assert actual[key] == expected


@pytest.mark.parametrize(
    "case",
    [
        case
        for case in SYNTHETIC_PARTICLE_CASES
        if case["expected_level1"]
    ],
    ids=[
        case["name"]
        for case in SYNTHETIC_PARTICLE_CASES
        if case["expected_level1"]
    ],
)
def test_synthetic_process_ith_particle_image_level1_truth(case):
    image = _as_dataarray(case)
    actual = process_ith_particle_image(
        0,
        0.0,
        0,
        0,
        0.0,
        image,
        DIODE_SIZE_MM,
        image.sizes["diode"],
        particle_mask=PARTICLE_MASK,
        iRectEllipse=0,
        iCalcAllDiodeStats=0,
    )

    for key, expected in case["expected_level1"].items():
        if isinstance(expected, float):
            assert actual[key] == pytest.approx(
                expected,
                abs=_LEVEL1_ABS_TOLERANCE.get(key, 1e-9),
            )
        else:
            assert actual[key] == expected
