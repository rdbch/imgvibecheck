"""Metric correctness on the numpy reference backend."""

import math

import numpy as np
import pytest

import imgvibecheck as ivc


def entropy_bits(values) -> float:
    _, c = np.unique(np.asarray(values).ravel(), return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def naive_entropy_map(idx: np.ndarray, k: int, s: int) -> np.ndarray:
    h, w = idx.shape
    out = np.empty(((h - k) // s + 1, (w - k) // s + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = entropy_bits(idx[i * s : i * s + k, j * s : j * s + k])
    return out


# ------------------------------------------------------------------ known values
@pytest.mark.parametrize("metric", ["entropy", "edge_density", "delentropy", "laplacian"])
def test_constant_image_is_zero(metric):
    img = np.full((40, 50), 77, np.uint8)
    assert getattr(ivc, metric)(img, backend="numpy") == 0.0
    assert np.all(getattr(ivc.maps, metric)(img, kernel_size=8, backend="numpy") == 0.0)


def test_entropy_two_levels_is_one_bit():
    img = np.zeros((32, 32), np.uint8)
    img[:, 16:] = 255
    for bins in (2, 16, 256):
        assert ivc.entropy(img, bins=bins, backend="numpy") == pytest.approx(1.0)


def test_entropy_uniform_histogram():
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert ivc.entropy(img, backend="numpy") == pytest.approx(8.0)
    assert ivc.entropy(img, backend="numpy", normalize=True) == pytest.approx(1.0)
    assert ivc.entropy(img, backend="numpy", bins=16) == pytest.approx(4.0)


def test_entropy_matches_unique_counts(rgb):
    gray = np.asarray(__import__("PIL.Image", fromlist=["Image"]).fromarray(rgb).convert("L"))
    assert ivc.entropy(rgb, backend="numpy") == pytest.approx(entropy_bits(gray))


def test_entropy_float_matches_uint8(rgb):
    gray = rgb[..., 0]
    assert ivc.entropy(gray / 255.0, backend="numpy") == pytest.approx(ivc.entropy(gray, backend="numpy"))


def test_delentropy_ramp():
    # horizontal ramp: Sobel gx = 8 inside, 0 on the two reflected border columns; gy = 0
    img = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    p = np.array([254, 2]) / 256
    expected = 0.5 * float(-(p * np.log2(p)).sum())
    assert ivc.delentropy(img, backend="numpy") == pytest.approx(expected)


def test_delentropy_keeps_strong_edges():
    # a full black/white step gives |gx| = 1020: must land in the histogram, not be dropped
    img = np.zeros((16, 32), np.uint8)
    img[:, 16:] = 255
    p = np.array([30, 2]) / 32  # per row: 30 flat pixels (borders reflect to 0), 2 at gx = +1020
    expected = 0.5 * float(-(p * np.log2(p)).sum())
    assert ivc.delentropy(img, backend="numpy") == pytest.approx(expected)


def test_delentropy_normalize_range(rng):
    img = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    v = ivc.delentropy(img, bins=64, normalize=True, backend="numpy")
    assert 0 < v <= 1


def test_edge_density_step_edge():
    img = np.zeros((20, 40), np.uint8)
    img[:, 20:] = 255
    # the two columns adjacent to the step have magnitude 1, everything else 0
    assert ivc.edge_density(img, backend="numpy") == pytest.approx(2 / 40)
    mean_mag = ivc.edge_density(img, threshold=None, backend="numpy")
    assert mean_mag == pytest.approx(2 / 40)
    assert ivc.edge_density(img / 255.0, backend="numpy") == pytest.approx(2 / 40)


def test_edge_density_threshold_tie_is_not_an_edge():
    img = np.zeros((10, 10), np.uint8)
    img[5, 5] = 51  # its 4 direct neighbours get magnitude exactly 2 * 51 / 1020 == 0.1
    assert ivc.edge_density(img, threshold=0.1, backend="numpy") == 0.0
    assert ivc.edge_density(img, threshold=0.0999, backend="numpy") == pytest.approx(0.04)


# ---------------------------------------------------------------------- maps
@pytest.mark.parametrize("method", ["bincount", "sort", "boxfilter", "slide", "auto"])
@pytest.mark.parametrize("k,s", [(8, 4), (7, 3), (5, 1), (16, 16)])
def test_entropy_map_matches_naive(rng, method, k, s):
    img = rng.integers(0, 12, (37, 45), dtype=np.uint8) * 20
    expected = naive_entropy_map(img, k, s)
    got = ivc.maps.entropy(img, kernel_size=k, stride=s, method=method, backend="numpy")
    np.testing.assert_allclose(got, expected, atol=1e-9)


@pytest.mark.parametrize("method", ["bincount", "sort", "boxfilter", "slide"])
def test_delentropy_map_methods_agree(rgb, method):
    ref = ivc.maps.delentropy(rgb, bins=32, kernel_size=12, stride=5, method="sort", backend="numpy")
    got = ivc.maps.delentropy(rgb, bins=32, kernel_size=12, stride=5, method=method, backend="numpy")
    np.testing.assert_allclose(got, ref, atol=1e-9)


@pytest.mark.parametrize("bands", [1, 7, None, 1000])  # one band, uneven, auto, one band per output row
@pytest.mark.parametrize("padding", ["valid", "same"])
def test_slide_bands_batches_and_padding(rng, bands, padding):
    from imgvibecheck.backends.numpy.convert import pad_reflect
    from imgvibecheck.backends.numpy.histogram import slide_sums
    from imgvibecheck.utils import map_geometry

    imgs = rng.integers(0, 256, (5, 41, 53), dtype=np.uint8)  # N=5: (3, H, W) would read as one RGB image
    k, s = 9, 2
    ref = ivc.maps.entropy(imgs, kernel_size=k, stride=s, padding=padding, method="sort", backend="numpy")
    np.testing.assert_allclose(
        ivc.maps.entropy(imgs, kernel_size=k, stride=s, padding=padding, method="slide", backend="numpy"),
        ref,
        atol=1e-9,
    )
    geom = map_geometry(41, 53, k, s, padding)
    padded = pad_reflect(imgs, geom.pad)
    sums = slide_sums(padded, 256, k, s, geom.out_h, geom.out_w, bands=min(bands or 1, geom.out_h) if bands else None)
    np.testing.assert_allclose(np.maximum(np.log2(k * k) - sums / (k * k), 0), ref, atol=1e-9)


def test_map_over_whole_image_equals_global(rgb):
    h = rgb.shape[0]
    for metric in ("entropy", "delentropy", "edge_density", "laplacian"):
        crop = rgb[:h, :h]
        g = getattr(ivc, metric)(crop, backend="numpy")
        m = getattr(ivc.maps, metric)(crop, kernel_size=h, backend="numpy")
        assert m.shape == (1, 1)
        assert m[0, 0] == pytest.approx(g)


@pytest.mark.parametrize("k,s", [(8, 4), (9, 2), (32, 16), (5, 1)])
@pytest.mark.parametrize("padding", ["valid", "same"])
def test_map_shapes(rgb, k, s, padding):
    h, w = rgb.shape[:2]
    out = ivc.maps.entropy(rgb, kernel_size=k, stride=s, padding=padding, backend="numpy")
    if padding == "valid":
        assert out.shape == ((h - k) // s + 1, (w - k) // s + 1)
    else:
        assert out.shape == (math.ceil(h / s), math.ceil(w / s))


def test_same_padding_stride1_is_full_resolution(rgb):
    out = ivc.maps.edge_density(rgb, kernel_size=9, stride=1, padding="same", backend="numpy")
    assert out.shape == rgb.shape[:2]


def test_default_stride_is_half_kernel(rgb):
    a = ivc.maps.entropy(rgb, kernel_size=16, backend="numpy")
    b = ivc.maps.entropy(rgb, kernel_size=16, stride=8, backend="numpy")
    np.testing.assert_array_equal(a, b)


def test_edge_density_map_mean_window(rgb):
    feat_full = ivc.maps.edge_density(rgb, kernel_size=1, stride=1, backend="numpy")
    m = ivc.maps.edge_density(rgb, kernel_size=8, stride=8, backend="numpy")
    np.testing.assert_allclose(m[1, 2], feat_full[8:16, 16:24].mean())


# ----------------------------------------------------------------- laplacian
def test_laplacian_matches_opencv(rgb):
    cv2 = pytest.importorskip("cv2")
    from PIL import Image

    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    expected = cv2.Laplacian(gray, cv2.CV_64F, ksize=1).var() / 255**2
    assert ivc.laplacian(rgb, backend="numpy") == pytest.approx(expected, rel=1e-12)
    assert ivc.laplacian(gray / 255.0, backend="numpy") == pytest.approx(expected, rel=1e-6)


def test_laplacian_checkerboard_is_the_maximum():
    y, x = np.mgrid[0:64, 0:64]
    board = (((x + y) % 2) * 255).astype(np.uint8)
    assert ivc.laplacian(board, backend="numpy") == pytest.approx(16.0)
    assert ivc.laplacian(board, normalize=True, backend="numpy") == pytest.approx(1.0)
    assert ivc.maps.laplacian(board, kernel_size=8, normalize=True, backend="numpy") == pytest.approx(1.0)


def test_laplacian_map_is_window_variance(rgb):
    cv2 = pytest.importorskip("cv2")
    from PIL import Image

    lap = cv2.Laplacian(np.asarray(Image.fromarray(rgb).convert("L")), cv2.CV_64F, ksize=1) / 255
    m = ivc.maps.laplacian(rgb, kernel_size=8, stride=8, backend="numpy")
    assert m[1, 2] == pytest.approx(lap[8:16, 16:24].var(), rel=1e-9)
