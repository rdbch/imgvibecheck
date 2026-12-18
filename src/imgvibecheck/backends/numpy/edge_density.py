"""Edge density: fraction of pixels whose Sobel gradient magnitude exceeds a threshold."""

from __future__ import annotations

import math

import numpy as np

from . import convert
from .mean import mean, windowed_mean

UINT8_SCALE = 4 * 255  # |sobel| of a uint8 image in integer units; a full step edge maps to 1


def edge_feature(gray: np.ndarray, threshold) -> np.ndarray:
    """Per-pixel edge indicator (0/1), or the gradient magnitude when ``threshold`` is None."""
    if gray.dtype == np.uint8:
        # exact integer gradients: thresholding is bit-identical on every backend,
        # even for magnitudes that land exactly on the threshold
        gx, gy = convert.sobel(gray.astype(np.int32, copy=False), scale=None)
        m2 = gx * gx + gy * gy
        if threshold is None:
            return np.sqrt(m2.astype(np.float32, copy=False)) / UINT8_SCALE
        return (m2 > math.floor((threshold * UINT8_SCALE) ** 2)).astype(np.float32, copy=False)
    gx, gy = convert.sobel(gray)
    mag = np.sqrt(gx * gx + gy * gy)
    return mag if threshold is None else (mag > threshold).astype(np.float32, copy=False)


def score(gray, *, threshold, normalize):
    value = mean(edge_feature(gray, threshold))
    if normalize:
        return value / (1.0 if threshold is not None else math.sqrt(2))
    return value


def get_map(gray, *, threshold, normalize, kernel_size, stride, geom):
    feature = convert.pad_reflect(edge_feature(gray, threshold), geom.pad)
    value = windowed_mean(feature, kernel_size, stride)
    if normalize:
        return value / (1.0 if threshold is not None else math.sqrt(2))
    return value
