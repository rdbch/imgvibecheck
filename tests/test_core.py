"""Framework-free core: input layouts, window geometry, backend loading."""

import subprocess
import sys

import pytest

OLD_SLIDE_COSTS = [
    ((1, 60, 60, 32, 4, 256), 8340480.0),
    ((2, 100, 120, 15, 3, 64), 9770000.0),
    ((1, 200, 200, 64, 8, 1024), 182886400.0),
]


def test_infer_layout_rules():
    from imgvibecheck.inputs import Layout, infer_layout

    assert infer_layout((5, 7)) == Layout(False, None)
    assert infer_layout((5, 7, 3)) == Layout(False, 2)
    assert infer_layout((3, 5, 7)) == Layout(False, 0)
    assert infer_layout((3, 5, 3)) == Layout(False, 2)  # channels-last wins ties
    assert infer_layout((6, 5, 7)) == Layout(True, None)
    assert infer_layout((2, 3, 5, 7)) == Layout(True, 1)
    assert infer_layout((2, 5, 7, 4)) == Layout(True, 3)
    with pytest.raises(ValueError, match="unsupported image shape"):
        infer_layout((2, 2, 2, 2, 2))


def test_slide_cost_matches_old_formula():
    from imgvibecheck.utils import NUMPY_SLIDE, slide_cost

    for args, expected in OLD_SLIDE_COSTS:
        assert slide_cost(*args, NUMPY_SLIDE) == expected


def test_slide_falls_back_when_not_applicable():
    from imgvibecheck.utils import feasible_method

    assert feasible_method("slide", 1, 64, 256, kernel_size=16, stride=16) == "bincount"  # no overlap
    assert feasible_method("slide", 1, 64, 2041**2, kernel_size=16, stride=2) == "sort"  # huge histograms
    assert feasible_method("slide", 1, 64, 256, kernel_size=16, stride=2) == "slide"


def test_backend_loading():
    from imgvibecheck import backends

    assert backends.list_backends() == ["numpy", "torch", "jax"]
    assert backends.available_backends()[0] == "numpy"
    assert backends.resolve("auto", "torch") == "torch"
    with pytest.raises(ValueError, match="unknown backend"):
        backends.load("tensorflow")


def test_import_does_not_load_optional_frameworks():
    code = "import sys, imgvibecheck; print('torch' in sys.modules, 'jax' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False False"
