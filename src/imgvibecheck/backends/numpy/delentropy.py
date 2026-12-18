"""Delentropy: half the entropy of the joint histogram of the Sobel gradients."""

from __future__ import annotations

import math

import numpy as np

from . import convert
from .histogram import hist_entropy, windowed_entropy

SOBEL_MAX = 4 * 255  # 3x3 Sobel of a uint8 image: integer gradients in [-1020, 1020]


def bin_index(gray: np.ndarray, bins: int) -> np.ndarray:
    if gray.dtype == np.uint8:
        gx, gy = convert.sobel(gray.astype(np.int32, copy=False), scale=None)
        if bins == 2 * SOBEL_MAX + 1:  # one bin per gradient value: quantization is a shift
            return gx * bins + (gy + SOBEL_MAX * (bins + 1))
        qx = convert.quantize_int(gx, bins, -SOBEL_MAX, SOBEL_MAX)
        qy = convert.quantize_int(gy, bins, -SOBEL_MAX, SOBEL_MAX)
    else:
        gx, gy = convert.sobel(gray)  # scaled to [-1, 1]
        qx = convert.quantize(gx, bins, -1.0, 1.0)
        qy = convert.quantize(gy, bins, -1.0, 1.0)
    return qx * bins + qy


def score(gray, *, bins, normalize):
    value = hist_entropy(bin_index(gray, bins), bins**2)
    factor = 0.5 / (0.5 * math.log2(bins**2)) if normalize else 0.5
    return value * factor


def get_map(gray, *, bins, normalize, kernel_size, stride, geom, method):
    idx = convert.pad_reflect(bin_index(gray, bins), geom.pad)
    value = windowed_entropy(idx, bins**2, kernel_size, stride, method)
    factor = 0.5 / (0.5 * math.log2(bins**2)) if normalize else 0.5
    return value * factor
