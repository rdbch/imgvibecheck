"""Cross-backend parity, output types and devices."""

import numpy as np
import pytest
from conftest import ACCEL_BACKENDS, BACKENDS, HAS_JAX, HAS_TORCH, to_framework, to_numpy, torch_devices

import imgvibecheck as ivc

METRICS = ["entropy", "edge_density", "delentropy", "laplacian"]
HISTOGRAM_METRICS = ("entropy", "delentropy")
ATOL = 2e-5


@pytest.fixture
def batch(rng):
    y, x = np.mgrid[0:70, 0:90]
    base = 127 + 80 * np.sin(x / 7.0 + y / 11.0)
    img = base[None, None] + rng.normal(0, 30, (3, 3, 70, 90))
    return np.clip(img, 0, 255).astype(np.uint8)  # (N, C, H, W)


@pytest.mark.parametrize("backend", ACCEL_BACKENDS)
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
def test_global_parity(batch, backend, metric, dtype):
    img = batch if dtype == "uint8" else batch.astype(np.float32) / 255
    ref = getattr(ivc, metric)(img, backend="numpy")
    got = getattr(ivc, metric)(img, backend=backend)
    np.testing.assert_allclose(to_numpy(got), ref, atol=ATOL)


@pytest.mark.parametrize("backend", ACCEL_BACKENDS)
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("method", ["auto", "bincount", "sort", "boxfilter", "slide"])
@pytest.mark.parametrize("padding", ["valid", "same"])
def test_map_parity(batch, backend, metric, method, padding):
    params = {"bins": 24} if metric == "delentropy" else {}
    kw = dict(kernel_size=11, stride=4, padding=padding, **params)
    if metric in HISTOGRAM_METRICS:  # only histogram metrics take a map method
        kw["method"] = method
    ref = getattr(ivc.maps, metric)(batch, backend="numpy", **kw)
    got = getattr(ivc.maps, metric)(batch, backend=backend, **kw)
    assert got.shape == ref.shape
    np.testing.assert_allclose(to_numpy(got), ref, atol=ATOL)


@pytest.mark.parametrize("device", torch_devices())
@pytest.mark.parametrize("metric", METRICS)
def test_torch_devices(batch, device, metric):
    import torch

    t = torch.from_numpy(batch).to(device)
    ref = getattr(ivc.maps, metric)(batch, kernel_size=16, stride=8, backend="numpy")
    out = getattr(ivc.maps, metric)(t, kernel_size=16, stride=8)
    assert isinstance(out, torch.Tensor) and out.device.type == torch.device(device).type
    assert out.dtype == torch.float32
    np.testing.assert_allclose(to_numpy(out), ref, atol=ATOL)


# ------------------------------------------------------------ output matching
@pytest.mark.parametrize("kind", BACKENDS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_output_matches_input_framework(rgb, kind, backend):
    x = to_framework(rgb, kind)
    score = ivc.entropy(x, backend=backend)
    cmap = ivc.maps.entropy(x, kernel_size=16, backend=backend)
    if kind == "numpy":
        assert isinstance(score, float)
        assert isinstance(cmap, np.ndarray)
    elif kind == "torch":
        import torch

        assert isinstance(score, torch.Tensor) and score.ndim == 0
        assert isinstance(cmap, torch.Tensor)
    else:
        import jax

        assert isinstance(score, jax.Array) and score.ndim == 0
        assert isinstance(cmap, jax.Array)
    assert float(score) == pytest.approx(ivc.entropy(rgb, backend="numpy"), abs=ATOL)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_auto_keeps_tensors_in_their_framework(rgb):
    import torch

    from imgvibecheck.backends import resolve

    assert resolve("auto", "torch") == "torch"
    out = ivc.entropy(torch.from_numpy(rgb).permute(2, 0, 1))
    assert isinstance(out, torch.Tensor)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_requires_grad_input(rgb):
    import torch

    t = torch.from_numpy(rgb / 255.0).float().permute(2, 0, 1).requires_grad_()
    out = ivc.edge_density(t)
    assert not out.requires_grad


@pytest.mark.skipif(not HAS_JAX, reason="jax not installed")
def test_jax_float64_input_is_accepted(rgb):
    out = ivc.entropy(rgb / 255.0, backend="jax")
    assert float(out) == pytest.approx(ivc.entropy(rgb / 255.0, backend="numpy"), abs=ATOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_uint16_input(backend, rng):
    img = rng.integers(0, 65536, (40, 40), dtype=np.uint16)
    ref = ivc.entropy(img.astype(np.float32) / 65535, backend="numpy")
    assert float(to_numpy(ivc.entropy(img, backend=backend))) == pytest.approx(ref, abs=ATOL)


@pytest.mark.parametrize("backend", ACCEL_BACKENDS)
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
def test_blur_parity(batch, backend, dtype):
    img = batch if dtype == "uint8" else batch.astype(np.float32) / 255
    for metric in METRICS:
        kw = {"blur": 1.3, "blur_ksize": 5}
        ref = getattr(ivc, metric)(img, backend="numpy", **kw)
        np.testing.assert_allclose(to_numpy(getattr(ivc, metric)(img, backend=backend, **kw)), ref, atol=ATOL)
        ref_map = getattr(ivc.maps, metric)(img, kernel_size=16, stride=8, backend="numpy", **kw)
        got_map = getattr(ivc.maps, metric)(img, kernel_size=16, stride=8, backend=backend, **kw)
        np.testing.assert_allclose(to_numpy(got_map), ref_map, atol=ATOL)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
@pytest.mark.parametrize("metric", METRICS)
def test_torch_cpu_chunked_batches_match(rng, metric):
    import torch

    from imgvibecheck.backends.torch.convert import split_batch

    imgs = rng.integers(0, 256, (5, 600, 600), dtype=np.uint8)  # 1.8M px: scored in chunks of 1M px
    t = torch.from_numpy(imgs)
    assert len(split_batch(t)) == 3
    for blur in (None, 1.0):
        ref = getattr(ivc, metric)(imgs, blur=blur, backend="numpy")
        np.testing.assert_allclose(to_numpy(getattr(ivc, metric)(t, blur=blur)), ref, atol=ATOL)
