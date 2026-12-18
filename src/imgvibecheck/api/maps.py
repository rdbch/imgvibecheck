"""Sliding-window complexity maps: one function per metric."""

from __future__ import annotations

from typing import Any

from ._run import run
from ._validate import check_bins, check_map_args, check_threshold, resolve_blur


def entropy(
    image: Any,
    *,
    bins: int = 256,
    kernel_size: int = 32,
    stride: int | None = None,
    padding: str = "valid",
    method: str = "auto",
    normalize: bool = False,
    blur: float | None = None,
    blur_ksize: int | None = None,
    backend: str = "auto",
    device: Any = None,
):
    """Local Shannon entropy (bits) of the intensity histogram over sliding windows.

    Args:
        kernel_size: window size (windows are ``kernel_size`` x ``kernel_size``).
        stride: window step, defaults to ``kernel_size // 2``.
        padding: "valid" -> ((H - k) // s + 1, (W - k) // s + 1) windows fully inside the image;
            "same" -> (ceil(H / s), ceil(W / s)) with reflect padding, i.e. a full-resolution map
            for ``stride=1``.
        method: windowed-histogram algorithm: "auto", "bincount", "sort", "boxfilter" or "slide".
            All give identical results.
        normalize, blur, blur_ksize, backend, device: as in :func:`imgvibecheck.entropy`.

    Returns:
        (H', W') map for a single image, (N, H', W') for a batch, in the input's framework
        (numpy for PIL images).
    """
    check_bins(bins, 65536, "entropy supports at most 65536 bins")
    stride = check_map_args(kernel_size, stride, padding, method)
    params = {"bins": bins, "normalize": normalize}
    map_args = (kernel_size, stride, padding, method)
    return run(
        image, "entropy", params, backend=backend, device=device, blur=resolve_blur(blur, blur_ksize), map_args=map_args
    )


def delentropy(
    image: Any,
    *,
    bins: int = 2041,
    kernel_size: int = 32,
    stride: int | None = None,
    padding: str = "valid",
    method: str = "auto",
    normalize: bool = False,
    blur: float | None = None,
    blur_ksize: int | None = None,
    backend: str = "auto",
    device: Any = None,
):
    """Local delentropy over sliding windows; see :func:`imgvibecheck.delentropy`.

    Args:
        kernel_size: window size (windows are ``kernel_size`` x ``kernel_size``).
        stride: window step, defaults to ``kernel_size // 2``.
        padding: "valid" -> ((H - k) // s + 1, (W - k) // s + 1) windows fully inside the image;
            "same" -> (ceil(H / s), ceil(W / s)) with reflect padding, i.e. a full-resolution map
            for ``stride=1``.
        method: windowed-histogram algorithm: "auto", "bincount", "sort", "boxfilter" or "slide".
            All give identical results.
        normalize, blur, blur_ksize, backend, device: as in :func:`imgvibecheck.entropy`.

    Returns:
        (H', W') map for a single image, (N, H', W') for a batch, in the input's framework
        (numpy for PIL images).
    """
    check_bins(bins, 2048, "delentropy supports at most 2048 bins per axis")
    stride = check_map_args(kernel_size, stride, padding, method)
    params = {"bins": bins, "normalize": normalize}
    map_args = (kernel_size, stride, padding, method)
    return run(
        image,
        "delentropy",
        params,
        backend=backend,
        device=device,
        blur=resolve_blur(blur, blur_ksize),
        map_args=map_args,
    )


def edge_density(
    image: Any,
    *,
    threshold: float | None = 0.1,
    kernel_size: int = 32,
    stride: int | None = None,
    padding: str = "valid",
    normalize: bool = False,
    blur: float | None = None,
    blur_ksize: int | None = None,
    backend: str = "auto",
    device: Any = None,
):
    """Local edge density over sliding windows; see :func:`imgvibecheck.edge_density`.

    Args:
        kernel_size: window size (windows are ``kernel_size`` x ``kernel_size``).
        stride: window step, defaults to ``kernel_size // 2``.
        padding: "valid" -> ((H - k) // s + 1, (W - k) // s + 1) windows fully inside the image;
            "same" -> (ceil(H / s), ceil(W / s)) with reflect padding, i.e. a full-resolution map
            for ``stride=1``.
        normalize, blur, blur_ksize, backend, device: as in :func:`imgvibecheck.entropy`.

    Returns:
        (H', W') map for a single image, (N, H', W') for a batch, in the input's framework
        (numpy for PIL images).
    """
    check_threshold(threshold)
    stride = check_map_args(kernel_size, stride, padding, None, histogram=False)
    params = {"threshold": threshold, "normalize": normalize}
    map_args = (kernel_size, stride, padding, None)
    return run(
        image,
        "edge_density",
        params,
        backend=backend,
        device=device,
        blur=resolve_blur(blur, blur_ksize),
        map_args=map_args,
    )


def laplacian(
    image: Any,
    *,
    kernel_size: int = 32,
    stride: int | None = None,
    padding: str = "valid",
    normalize: bool = False,
    blur: float | None = None,
    blur_ksize: int | None = None,
    backend: str = "auto",
    device: Any = None,
):
    """Local variance of the Laplacian over sliding windows; see :func:`imgvibecheck.laplacian`.

    Args:
        kernel_size, stride, padding: as in :func:`edge_density`.
        normalize, blur, blur_ksize, backend, device: as in :func:`imgvibecheck.entropy`.

    Returns:
        (H', W') map for a single image, (N, H', W') for a batch, in the input's framework
        (numpy for PIL images).
    """
    stride = check_map_args(kernel_size, stride, padding, None, histogram=False)
    return run(
        image,
        "laplacian",
        {"normalize": normalize},
        backend=backend,
        device=device,
        blur=resolve_blur(blur, blur_ksize),
        map_args=(kernel_size, stride, padding, None),
    )
