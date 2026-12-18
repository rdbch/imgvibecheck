"""Native torch "slide" map method (CPU and CUDA; MPS keeps the host NumPy kernel)."""

import numpy as np
import pytest
from conftest import torch_devices_without_mps

import imgvibecheck as ivc

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("device", torch_devices_without_mps())
@pytest.mark.parametrize("padding", ["valid", "same"])
def test_torch_slide_matches_numpy(rng, device, padding):
    imgs = rng.integers(0, 256, (5, 41, 53), dtype=np.uint8)
    ref = ivc.maps.entropy(imgs, kernel_size=9, stride=2, padding=padding, method="slide", backend="numpy")
    got = ivc.maps.entropy(torch.from_numpy(imgs).to(device), kernel_size=9, stride=2, padding=padding, method="slide")
    np.testing.assert_allclose(got.cpu().numpy(), ref, atol=2e-5)


def test_torch_slide_is_native(rng, monkeypatch):
    import imgvibecheck.backends.numpy.histogram as nh

    monkeypatch.setattr(nh, "slide_sums", lambda *a, **k: pytest.fail("host route used"))
    ivc.maps.entropy(
        torch.from_numpy(rng.integers(0, 256, (64, 64), dtype=np.uint8)), kernel_size=9, stride=2, method="slide"
    )


@pytest.mark.parametrize("device", torch_devices_without_mps())
def test_torch_slide_drift(rng, device):
    img = rng.integers(0, 256, (512, 512), dtype=np.uint8)
    ref = ivc.maps.entropy(img, kernel_size=32, stride=1, method="slide", backend="numpy")
    got = ivc.maps.entropy(torch.from_numpy(img).to(device), kernel_size=32, stride=1, method="slide")
    np.testing.assert_allclose(got.cpu().numpy(), ref, atol=2e-5)
