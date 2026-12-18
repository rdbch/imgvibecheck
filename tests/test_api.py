"""Inputs, layouts, class API, set statistics, CLI."""

import json

import numpy as np
import pytest
from PIL import Image

import imgvibecheck as ivc
from imgvibecheck.cli import main


@pytest.fixture
def png(tmp_path, rgb):
    p = tmp_path / "img.png"
    Image.fromarray(rgb).save(p)
    return p


# ------------------------------------------------------------------- inputs
def test_pil_and_array_agree(png, rgb):
    ref = ivc.entropy(rgb, backend="numpy")
    assert ivc.entropy(Image.open(png), backend="numpy") == ref
    assert ivc.entropy(Image.fromarray(rgb), backend="numpy") == ref


def test_paths_are_rejected(png):
    for bad in (png, str(png)):
        with pytest.raises(TypeError, match="does not load files"):
            ivc.entropy(bad)
        with pytest.raises(TypeError, match="does not load files"):
            ivc.describe(bad)


def test_rgb_conversion_is_bit_identical_to_pil(rgb):
    from imgvibecheck.backends import numpy as numpy_backend
    from imgvibecheck.inputs import infer_layout

    gray = numpy_backend.prepare(rgb, infer_layout(rgb.shape), None)[0]
    np.testing.assert_array_equal(gray, np.asarray(Image.fromarray(rgb).convert("L")))


@pytest.mark.parametrize(
    "transform",
    [
        lambda x: x,  # HWC
        lambda x: np.moveaxis(x, -1, 0),  # CHW
        lambda x: np.concatenate([x, np.full_like(x[..., :1], 9)], -1),  # RGBA, alpha ignored
    ],
)
def test_single_image_layouts(rgb, transform):
    assert ivc.entropy(transform(rgb), backend="numpy") == ivc.entropy(rgb, backend="numpy")


def test_batch_layouts_and_consistency(rgb):
    imgs = np.stack([rgb, rgb[::-1], rgb[:, ::-1] // 2])  # (N, H, W, C)
    singles = np.array([ivc.entropy(i, backend="numpy") for i in imgs])
    np.testing.assert_allclose(ivc.entropy(imgs, backend="numpy"), singles)
    np.testing.assert_allclose(ivc.entropy(np.moveaxis(imgs, -1, 1), backend="numpy"), singles)

    maps = ivc.maps.entropy(imgs, kernel_size=16, backend="numpy")
    assert maps.shape[0] == 3
    np.testing.assert_allclose(maps[1], ivc.maps.entropy(imgs[1], kernel_size=16, backend="numpy"))


def test_grayscale_batch(rgb):
    gray = rgb[..., 0]
    batch = np.stack([gray] * 5)  # (N, H, W) with N not in {1, 3, 4}
    out = ivc.entropy(batch, backend="numpy")
    assert out.shape == (5,)


# ------------------------------------------------------------------- errors
def test_errors(rgb):
    with pytest.raises(TypeError, match="score function"):
        ivc.describe([rgb], metric=len)
    with pytest.raises(TypeError, match="unexpected keyword"):
        ivc.entropy(rgb, binz=3)
    with pytest.raises(ValueError, match="larger than the image"):
        ivc.maps.entropy(rgb, kernel_size=500)
    with pytest.raises(ValueError, match="padding"):
        ivc.maps.entropy(rgb, padding="full")
    with pytest.raises(ValueError, match="method"):
        ivc.maps.entropy(rgb, method="magic")
    with pytest.raises(ValueError, match="bins"):
        ivc.entropy(rgb, bins=1)
    with pytest.raises(ValueError, match="unknown backend"):
        ivc.entropy(rgb, backend="tensorflow")
    with pytest.raises(ValueError, match="unsupported image shape"):
        ivc.entropy(np.zeros((2, 2, 2, 2, 2)))


# --------------------------------------------------------------- class API
def test_analyzer_matches_functional(rgb):
    a = ivc.Delentropy(backend="numpy", bins=64)
    assert a(rgb) == ivc.delentropy(rgb, backend="numpy", bins=64)
    np.testing.assert_array_equal(
        a.get_map(rgb, kernel_size=16, stride=4),
        ivc.maps.delentropy(rgb, kernel_size=16, stride=4, backend="numpy", bins=64),
    )
    assert a(rgb, bins=8) == ivc.delentropy(rgb, backend="numpy", bins=8)
    assert a.backend == "numpy"
    assert "Delentropy(" in repr(a)


def test_introspection():
    assert ivc.available_backends()[0] == "numpy"
    assert set(ivc.list_metrics(backend="numpy")) >= {"entropy", "edge_density", "delentropy", "laplacian"}


def test_class_overrides_do_not_stick(rgb):
    e = ivc.Entropy(bins=64, backend="numpy")
    assert e(rgb, bins=8) == ivc.entropy(rgb, bins=8, backend="numpy")
    assert e.params["bins"] == 64 and e(rgb) == ivc.entropy(rgb, bins=64, backend="numpy")
    with pytest.raises(ValueError, match="bins"):
        e(rgb, bins=1)
    with pytest.raises(TypeError, match="unexpected parameter"):
        e(rgb, binz=3)


def test_class_get_map_matches_maps(rgb):
    d = ivc.Delentropy(bins=64, backend="numpy")
    np.testing.assert_array_equal(
        d.get_map(rgb, kernel_size=16, stride=4),
        ivc.maps.delentropy(rgb, kernel_size=16, stride=4, bins=64, backend="numpy"),
    )
    assert d.backend == "numpy" and "Delentropy(bins=64" in repr(d)


def test_describe_accepts_instances():
    imgs = [np.full((20, 20), i * 30, np.uint8) for i in range(3)]
    a = ivc.describe(imgs, ivc.Entropy(bins=16, backend="numpy"))
    b = ivc.describe(imgs, ivc.entropy, bins=16, backend="numpy")
    assert a.per_image == b.per_image and a.params == {"bins": 16, "normalize": False}


# ---------------------------------------------------------------- set stats
def test_get_set_description(rgb):
    imgs = [rgb // (i + 1) for i in range(4)]
    expected = np.array([ivc.entropy(i, backend="numpy") for i in imgs])

    d = ivc.describe(imgs, backend="numpy")
    assert d.count == 4 and list(d.per_image) == ["#0", "#1", "#2", "#3"]
    np.testing.assert_allclose(list(d.per_image.values()), expected)
    assert d.mean == pytest.approx(expected.mean())
    assert d.std == pytest.approx(expected.std())
    assert d.min <= d.median <= d.max
    assert json.dumps(d.to_dict())

    # batch array, lazy generator of PIL images, named mapping
    assert ivc.describe(np.stack(imgs), backend="numpy").per_image == pytest.approx(d.per_image)
    gen = (Image.fromarray(i) for i in imgs)
    assert ivc.describe(gen, backend="numpy").per_image == d.per_image
    named = ivc.describe({"a": imgs[0], "b": imgs[1]}, backend="numpy")
    assert named.per_image == {"a": d.per_image["#0"], "b": d.per_image["#1"]}

    with pytest.raises(ValueError, match="no images"):
        ivc.describe([])

    # threaded scoring keeps the input order and the exact scores
    many = [rgb // (i + 1) for i in range(20)]
    seq = ivc.describe(many, backend="numpy", num_workers=1)
    par = ivc.describe(iter(many), backend="numpy", num_workers=4)
    assert list(par.per_image.items()) == list(seq.per_image.items())


# ---------------------------------------------------------------------- CLI
def test_cli_single_and_set(png, rgb, tmp_path, capsys):
    assert main(["profile", str(png), "-b", "numpy", "-k", "16", "-s", "8", "-f", "json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["score"] == pytest.approx(ivc.entropy(rgb, backend="numpy"))
    assert out["map"]["shape"] == list(ivc.maps.entropy(rgb, kernel_size=16, stride=8, backend="numpy").shape)

    assert main(["profile", str(tmp_path), "-b", "numpy", "-m", "edge_density", "-p", "threshold=0.2"]) == 0
    assert "edge_density over 1 images" in capsys.readouterr().out

    # directory / glob expansion and threaded decoding live in the CLI
    for i in range(1, 4):
        Image.fromarray(rgb // (i + 1)).save(tmp_path / f"{i}.png")
    (tmp_path / "notes.txt").write_text("not an image")
    assert main(["profile", str(tmp_path / "*.png"), "-b", "numpy", "-j", "2", "-f", "json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["count"] == 4 and list(out["per_image"]) == sorted(out["per_image"])
    assert out["per_image"][str(png)] == pytest.approx(ivc.entropy(rgb, backend="numpy"))
    assert main(["profile", str(tmp_path / "*.jpg")]) == 2
    assert main(["profile", str(png), "-m", "nope"]) == 2

    assert main(["profile", str(tmp_path / "missing.png")]) == 2
    assert main(["metrics"]) == 0
    assert main(["backends"]) == 0


# --------------------------------------------------------------------- blur
def _reference_blur(img: np.ndarray, sigma: float, ksize: int) -> np.ndarray:
    r = ksize // 2
    t = np.arange(ksize) - r
    w = np.exp(-(t**2) / (2 * sigma**2))
    w /= w.sum()
    p = np.pad(img.astype(np.float64), r, mode="reflect")
    p = np.apply_along_axis(lambda v: np.convolve(v, w, mode="valid"), 0, p)
    return np.apply_along_axis(lambda v: np.convolve(v, w, mode="valid"), 1, p)


@pytest.mark.parametrize("sigma,ksize", [(1.0, 3), (1.0, None), (2.5, 9)])
def test_blur_matches_reference(rgb, sigma, ksize):
    from imgvibecheck.api._validate import resolve_blur
    from imgvibecheck.backends import numpy as numpy_backend

    spec = resolve_blur(sigma, ksize)
    gray = rgb[..., 0]
    ref = _reference_blur(gray / 255.0, *spec)
    np.testing.assert_allclose(numpy_backend.blur((gray / 255.0).astype(np.float32)[None], *spec)[0], ref, atol=1e-6)
    out_u8 = numpy_backend.blur(gray[None], *spec)[0]
    assert out_u8.dtype == np.uint8
    np.testing.assert_array_equal(out_u8, np.clip(np.rint(_reference_blur(gray, *spec)), 0, 255))


def test_blur_default_ksize_and_effect(rng):
    from imgvibecheck.api._validate import resolve_blur

    assert resolve_blur(1.0, None) == (1.0, 7)
    assert resolve_blur(None, None) is None
    noise = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    for metric in ("edge_density", "delentropy"):
        assert getattr(ivc, metric)(noise, blur=1.0, backend="numpy") < getattr(ivc, metric)(noise, backend="numpy")
    assert ivc.entropy(noise, blur=1.0, blur_ksize=1, backend="numpy") == ivc.entropy(noise, backend="numpy")


def test_blur_errors(rgb):
    with pytest.raises(ValueError, match="blur must be"):
        ivc.entropy(rgb, blur=-1)
    with pytest.raises(ValueError, match="odd"):
        ivc.entropy(rgb, blur=1.0, blur_ksize=4)
    with pytest.raises(ValueError, match="requires blur"):
        ivc.entropy(rgb, blur_ksize=3)
    with pytest.raises(ValueError, match="too large"):
        ivc.entropy(rgb[:8, :8], blur=5.0)


def test_blur_in_classes_describe_and_cli(tmp_path, png, rgb, capsys):
    a = ivc.Delentropy(backend="numpy", blur=1.0, blur_ksize=3)
    expected = ivc.delentropy(rgb, backend="numpy", blur=1.0, blur_ksize=3)
    assert a(rgb) == expected
    assert a.get_map(rgb, kernel_size=16).shape == ivc.maps.entropy(rgb, kernel_size=16, backend="numpy").shape
    assert "blur=1.0, blur_ksize=3" in repr(ivc.Delentropy(backend="numpy", blur=1.0, blur_ksize=3))

    d = ivc.describe([rgb], ivc.delentropy, backend="numpy", blur=1.0, blur_ksize=3)
    assert d.per_image["#0"] == expected and (d.blur, d.blur_ksize) == (1.0, 3)

    assert (
        main(["profile", str(png), "-b", "numpy", "-m", "delentropy", "--blur", "1", "--blur-ksize", "3", "-f", "json"])
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["score"] == pytest.approx(expected) and out["blur"] == {"sigma": 1.0, "ksize": 3}


def test_edge_density_get_map_rejects_method(rgb):
    with pytest.raises(TypeError):
        ivc.EdgeDensity(backend="numpy").get_map(rgb, kernel_size=8, method="sort")


def test_histogram_map_method_none_rejected(rgb):
    with pytest.raises(ValueError, match="method must be one of"):
        ivc.maps.entropy(rgb, kernel_size=8, method=None, backend="numpy")


def test_laplacian_class_and_describe(rgb):
    lap = ivc.Laplacian(normalize=True, backend="numpy")
    assert lap(rgb) == ivc.laplacian(rgb, normalize=True, backend="numpy")
    np.testing.assert_array_equal(
        lap.get_map(rgb, kernel_size=16, stride=8),
        ivc.maps.laplacian(rgb, kernel_size=16, stride=8, normalize=True, backend="numpy"),
    )
    with pytest.raises(TypeError):
        lap.get_map(rgb, kernel_size=8, method="sort")
    d = ivc.describe([rgb, rgb // 2], ivc.laplacian, backend="numpy")
    assert d.metric == "laplacian" and d.count == 2 and d.params == {"normalize": False}
