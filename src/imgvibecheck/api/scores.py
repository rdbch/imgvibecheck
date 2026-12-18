"""Global complexity scores: one function per metric."""

from __future__ import annotations

from typing import Any

from ._run import run
from ._validate import check_bins, check_threshold, resolve_blur


def entropy(
    image: Any,
    *,
    bins: int = 256,
    normalize: bool = False,
    blur: float | None = None,
    blur_ksize: int | None = None,
    backend: str = "auto",
    device: Any = None,
):
    """Shannon entropy (bits) of the grayscale intensity histogram.

    Args:
        image: PIL image, numpy array, torch tensor or jax array with layout (H, W), (H, W, C),
            (C, H, W), (N, H, W), (N, C, H, W) or (N, H, W, C).
        bins: histogram bins, 2 to 65536. The range is ``[0, log2(bins)]``.
        normalize: map the score to ``[0, 1]``.
        blur: sigma of an optional Gaussian pre-blur (None: no blur). uint8 images are blurred
            in float and rounded back to uint8, like OpenCV.
        blur_ksize: odd blur kernel size, defaults to ``2 * ceil(3 * blur) + 1``.
            ``blur=1.0, blur_ksize=3`` is ``cv2.GaussianBlur(img, (3, 3), 1.0)``: identical
            for float images, within 1 gray level for uint8 (OpenCV uses fixed point).
        backend: "auto", "numpy", "torch" or "jax".
        device: device for the torch/jax backend (e.g. "cuda:1"); defaults to the
            input tensor's device, or the best available one.

    Returns:
        A float for a single PIL / numpy image, an (N,) array for a batch. Torch/jax inputs
        return torch/jax arrays on the same device.
    """
    check_bins(bins, 65536, "entropy supports at most 65536 bins")
    params = {"bins": bins, "normalize": normalize}
    return run(image, "entropy", params, backend=backend, device=device, blur=resolve_blur(blur, blur_ksize))


def delentropy(
    image: Any,
    *,
    bins: int = 2041,
    normalize: bool = False,
    blur: float | None = None,
    blur_ksize: int | None = None,
    backend: str = "auto",
    device: Any = None,
):
    """Delentropy (Larkin, 2016): half the entropy of the joint histogram of the Sobel gradients.

    Gradients are 3x3 Sobel with reflected borders (same as ``cv2.Sobel``). For uint8 images they
    are integers in [-1020, 1020], and the default ``bins=2041`` gives one bin per gradient value,
    so strong edges are never dropped. Fewer bins coarsen the histogram (faster, lower values).
    ``bins`` is per axis, 2 to 2048; the range is ``[0, log2(bins)]``.

    Other arguments as in :func:`entropy`.
    """
    check_bins(bins, 2048, "delentropy supports at most 2048 bins per axis")
    params = {"bins": bins, "normalize": normalize}
    return run(image, "delentropy", params, backend=backend, device=device, blur=resolve_blur(blur, blur_ksize))


def edge_density(
    image: Any,
    *,
    threshold: float | None = 0.1,
    normalize: bool = False,
    blur: float | None = None,
    blur_ksize: int | None = None,
    backend: str = "auto",
    device: Any = None,
):
    """Fraction of edge pixels, from the Sobel gradient magnitude.

    The magnitude is scaled so a black-to-white step edge gives 1 (max sqrt(2)). A pixel is an
    edge when its magnitude exceeds ``threshold``; with ``threshold=None`` the mean magnitude is
    returned instead (``normalize=True`` then divides by sqrt(2)).

    Other arguments as in :func:`entropy`.
    """
    check_threshold(threshold)
    params = {"threshold": threshold, "normalize": normalize}
    return run(image, "edge_density", params, backend=backend, device=device, blur=resolve_blur(blur, blur_ksize))


def laplacian(
    image: Any,
    *,
    normalize: bool = False,
    blur: float | None = None,
    blur_ksize: int | None = None,
    backend: str = "auto",
    device: Any = None,
):
    """Variance of the 4-neighbour Laplacian ``[[0,1,0],[1,-4,1],[0,1,0]]``: sharpness / fine detail.

    Reflected borders and intensities in [0, 1], so for a uint8 image this equals
    ``cv2.Laplacian(gray, cv2.CV_64F, ksize=1).var() / 255**2``. Range ``[0, 16]``;
    ``normalize=True`` maps it to ``[0, 1]``. With ``blur`` it becomes a Laplacian-of-Gaussian.

    Other arguments as in :func:`entropy`.
    """
    return run(
        image,
        "laplacian",
        {"normalize": normalize},
        backend=backend,
        device=device,
        blur=resolve_blur(blur, blur_ksize),
    )
