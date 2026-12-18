"""Native JAX "slide" map method (CPU and GPU), float32 with a compensated running sum."""

import numpy as np
import pytest

import imgvibecheck as ivc

jax = pytest.importorskip("jax")


def jax_platforms():
    platforms = ["cpu"]
    try:
        if jax.devices("gpu"):
            platforms.append("gpu")
    except RuntimeError:
        pass
    return platforms


def entropy_from_sums(sums, kernel_size):
    kk = kernel_size * kernel_size
    return np.maximum(np.log2(kk) - np.asarray(sums, dtype=np.float64) / kk, 0.0)


@pytest.mark.parametrize("platform", jax_platforms())
@pytest.mark.parametrize("padding", ["valid", "same"])
def test_jax_slide_matches_numpy(rng, platform, padding):
    imgs = rng.integers(0, 256, (5, 41, 53), dtype=np.uint8)
    ref = ivc.maps.entropy(imgs, kernel_size=9, stride=2, padding=padding, method="slide", backend="numpy")
    x = jax.device_put(imgs, jax.devices(platform)[0])
    got = ivc.maps.entropy(x, kernel_size=9, stride=2, padding=padding, method="slide")
    np.testing.assert_allclose(np.asarray(got), ref, atol=2e-5)


def test_jax_slide_is_native(rng, monkeypatch):
    import imgvibecheck.backends.numpy.histogram as nh

    monkeypatch.setattr(nh, "slide_sums", lambda *a, **k: pytest.fail("host route used"))
    x = jax.device_put(rng.integers(0, 256, (64, 64), dtype=np.uint8), jax.devices("cpu")[0])
    ivc.maps.entropy(x, kernel_size=9, stride=2, method="slide")


@pytest.mark.parametrize("platform", jax_platforms())
def test_jax_slide_drift(rng, platform):
    img = rng.integers(0, 256, (512, 512), dtype=np.uint8)
    ref = ivc.maps.entropy(img, kernel_size=32, stride=1, method="slide", backend="numpy")
    x = jax.device_put(img, jax.devices(platform)[0])
    got = ivc.maps.entropy(x, kernel_size=32, stride=1, method="slide")
    np.testing.assert_allclose(np.asarray(got), ref, atol=2e-5)


@pytest.mark.parametrize("platform", jax_platforms())
@pytest.mark.parametrize("k", [32, 64])
def test_jax_slide_drift_single_band(rng, platform, k):
    """One band slides all 512 - k + 1 rows sequentially: the float32 running sum must not drift.

    The tight absolute tolerance (no relative slack) guards the compensated sum: a plain float32
    sum is off by ~2.6e-6 (k=32) and ~1.8e-5 (k=64) here, the compensated one by < 1e-6.
    """
    from imgvibecheck.backends.jax import histogram as jh
    from imgvibecheck.backends.numpy import histogram as nh

    img = rng.integers(0, 256, (1, 512, 512), dtype=np.uint8)
    s = 1
    out = 512 - k + 1
    ref = nh.slide_sums(img, 256, k, s, out, out, bands=1)
    got = jh.slide_sums(jax.device_put(img, jax.devices(platform)[0]), 256, k, s, out, out, bands=1)
    assert got.shape == ref.shape
    np.testing.assert_allclose(entropy_from_sums(got, k), entropy_from_sums(ref, k), rtol=0, atol=2e-6)


@pytest.mark.parametrize("platform", jax_platforms())
@pytest.mark.parametrize("bands", [1, 7, None])
def test_jax_slide_sums_bands(rng, platform, bands):
    from imgvibecheck.backends.jax import histogram as jh
    from imgvibecheck.backends.numpy import histogram as nh

    imgs = rng.integers(0, 256, (5, 41, 53), dtype=np.uint8)
    k, s = 9, 2
    out_h, out_w = (41 - k) // s + 1, (53 - k) // s + 1
    ref = nh.slide_sums(imgs, 256, k, s, out_h, out_w, bands=bands)
    got = jh.slide_sums(jax.device_put(imgs, jax.devices(platform)[0]), 256, k, s, out_h, out_w, bands=bands)
    assert got.shape == ref.shape
    np.testing.assert_allclose(entropy_from_sums(got, k), entropy_from_sums(ref, k), atol=2e-5)
