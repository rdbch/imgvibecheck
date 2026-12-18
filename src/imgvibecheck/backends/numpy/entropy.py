"""Shannon entropy of the grayscale intensity histogram."""

from __future__ import annotations

import math

import numpy as np

from . import convert
from .histogram import hist_entropy, windowed_entropy


def bin_index(gray: np.ndarray, bins: int) -> np.ndarray:
    if gray.dtype == np.uint8:
        # (v * 256) // 255 == v for every uint8 v < 255 -> identity mapping
        return gray if bins == 256 else convert.quantize_int(gray, bins, 0, 255)
    return convert.quantize(gray, bins, 0.0, 1.0)


def score(gray, *, bins, normalize):
    value = hist_entropy(bin_index(gray, bins), bins)
    if normalize:
        return value * (1.0 / math.log2(bins))
    return value


def get_map(gray, *, bins, normalize, kernel_size, stride, geom, method):
    idx = convert.pad_reflect(bin_index(gray, bins), geom.pad)
    value = windowed_entropy(idx, bins, kernel_size, stride, method)
    if normalize:
        return value * (1.0 / math.log2(bins))
    return value
