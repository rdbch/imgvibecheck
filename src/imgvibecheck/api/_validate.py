"""Argument validation shared by the score and map functions."""

from __future__ import annotations

import math

from ..utils import MAP_METHODS, PADDINGS, default_stride


def check_bins(bins, maximum: int | None = None, too_many: str = "") -> None:
    """``bins`` must be an int >= 2 and at most ``maximum``; ``too_many`` is the error for exceeding it."""
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValueError(f"bins must be an integer >= 2, got {bins!r}")
    if maximum is not None and bins > maximum:
        raise ValueError(too_many)


def check_threshold(t) -> None:
    if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or t < 0):
        raise ValueError(f"threshold must be a non-negative number or None, got {t!r}")


def resolve_blur(blur: float | None, blur_ksize: int | None) -> tuple[float, int] | None:
    """Validate the Gaussian pre-blur options -> (sigma, ksize) or None."""
    if blur is None:
        if blur_ksize is not None:
            raise ValueError("blur_ksize requires blur (the Gaussian sigma)")
        return None
    if isinstance(blur, bool) or not isinstance(blur, (int, float)) or blur <= 0:
        raise ValueError(f"blur must be a positive sigma or None, got {blur!r}")
    if blur_ksize is None:
        blur_ksize = 2 * math.ceil(3 * blur) + 1
    if isinstance(blur_ksize, bool) or not isinstance(blur_ksize, int) or blur_ksize < 1 or blur_ksize % 2 == 0:
        raise ValueError(f"blur_ksize must be a positive odd integer, got {blur_ksize!r}")
    return float(blur), blur_ksize


def check_map_args(kernel_size, stride, padding, method, histogram: bool = True) -> int:
    """Validate the sliding-window arguments and return the resolved stride.

    ``method`` is checked only for histogram metrics; other metrics have none (``histogram=False``).
    """
    if padding not in PADDINGS:
        raise ValueError(f"padding must be one of {PADDINGS}, got {padding!r}")
    if histogram and method not in MAP_METHODS:
        raise ValueError(f"method must be one of {MAP_METHODS}, got {method!r}")
    return default_stride(kernel_size, stride)
