"""ivc.set_torch_compile: the compiled torch pipelines match NumPy, and the flag switches cleanly."""

import subprocess
import sys

import numpy as np
import pytest
from conftest import HAS_TORCH, torch_devices_without_mps

import imgvibecheck as ivc

pytestmark = pytest.mark.skipif(not HAS_TORCH, reason="needs torch")

METRICS = ["entropy", "edge_density", "delentropy", "laplacian"]
ATOL = 2e-5


@pytest.fixture
def torch_compile():
    """Compilation on for the test, off afterwards; fails the test if any device fell back to eager."""
    from imgvibecheck.backends.torch import compiled

    ivc.set_torch_compile(True)
    yield compiled
    ivc.set_torch_compile(False)
    assert not compiled._FAILED, compiled._FAILED


@pytest.fixture(scope="module")
def images():
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:48, 0:56]
    base = 127 + 80 * np.sin(x / 5.0 + y / 9.0)
    img = base[None, ..., None] + rng.normal(0, 30, (2, 48, 56, 3))
    return np.clip(img, 0, 255).astype(np.uint8)  # (N, H, W, C)


def as_torch(a, device):
    import torch

    return torch.from_numpy(np.ascontiguousarray(a)).to(device)


@pytest.mark.parametrize("device", torch_devices_without_mps())
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
def test_compiled_matches_numpy(torch_compile, images, device, metric, dtype):
    img = images if dtype == "uint8" else images.astype(np.float32) / 255
    x = as_torch(img, device)
    params = {"bins": 24} if metric == "delentropy" else {}
    for blur in (None, 1.0) if dtype == "uint8" else (None,):  # blurred uint8 rounds: the FMA-sensitive case
        ref = getattr(ivc, metric)(img, backend="numpy", blur=blur, **params)
        got = getattr(ivc, metric)(x, blur=blur, **params)
        assert got.device.type == device
        np.testing.assert_allclose(got.cpu().numpy(), ref, atol=ATOL)
    for kw in ({"kernel_size": 9, "stride": 4}, {"kernel_size": 7, "stride": 1, "padding": "same"}):
        ref = getattr(ivc.maps, metric)(img, backend="numpy", **kw, **params)
        got = getattr(ivc.maps, metric)(x, **kw, **params)
        assert got.shape == ref.shape
        np.testing.assert_allclose(got.cpu().numpy(), ref, atol=ATOL)
    # a single image (another input shape) and a normalized score (another parameter set)
    ref = getattr(ivc, metric)(img[0], backend="numpy", normalize=True, **params)
    np.testing.assert_allclose(getattr(ivc, metric)(x[0], normalize=True, **params).item(), ref, atol=ATOL)


@pytest.mark.parametrize("device", torch_devices_without_mps())
def test_too_many_sizes_warns_once_and_runs_eagerly(torch_compile, images, device, monkeypatch):
    """Past MAX_SHAPES input sizes per parameter set, new sizes run uncompiled with one warning."""
    monkeypatch.setattr(torch_compile, "MAX_SHAPES", 1)
    monkeypatch.setattr(torch_compile, "_WARNED_SHAPES", False)
    before = set(torch_compile._KERNELS)
    kw = {"kernel_size": 7, "stride": 2, "padding": "same", "threshold": 0.15}

    def score_three_sizes():
        for h, w in ((40, 50), (33, 47), (29, 31)):
            img = images[:, :h, :w]
            x = as_torch(img, device)
            got = ivc.maps.edge_density(x, **kw).cpu().numpy()
            np.testing.assert_allclose(got, ivc.maps.edge_density(img, backend="numpy", **kw), atol=ATOL)
            got = ivc.entropy(x, bins=100).cpu().numpy()
            np.testing.assert_allclose(got, ivc.entropy(img, backend="numpy", bins=100), atol=ATOL)

    with pytest.warns(RuntimeWarning, match="different input sizes") as record:
        score_three_sizes()
    assert sum("different input sizes" in str(w.message) for w in record) == 1  # once per process
    new = [k for key, k in torch_compile._KERNELS.items() if key not in before and k.device_type == device]
    assert new and all(len(k.copies) <= 1 for k in new)  # nothing compiled past the limit


@pytest.mark.parametrize("device", torch_devices_without_mps())
def test_compiled_kernels_are_used(torch_compile, images, device):
    x = as_torch(images, device)
    ivc.edge_density(x)
    kernels = [k for k in torch_compile._KERNELS.values() if k.device_type == device and k.copies]
    assert {k.fn.__name__ for k in kernels} >= {"to_gray", "chunk_score"}


def test_flag_off_restores_eager(images):
    from imgvibecheck.backends.torch import compiled

    ivc.set_torch_compile(True)
    ivc.set_torch_compile(False)
    assert not compiled.enabled(as_torch(images, "cpu").device)
    n = len(compiled._KERNELS)
    ivc.laplacian(images, backend="torch", device="cpu", blur=1.3)
    assert len(compiled._KERNELS) == n  # nothing compiled or even created with the flag off


def test_flag_type_checked():
    with pytest.raises(TypeError):
        ivc.set_torch_compile("yes")


def test_setter_does_not_import_torch():
    code = (
        "import sys, imgvibecheck as ivc; ivc.set_torch_compile(True); ivc.set_torch_compile(False); "
        "print('torch' in sys.modules, 'jax' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["False", "False"]
